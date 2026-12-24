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

/// The least pivot of a matrix that has a face to step on, `√ε` of its
/// diagonal. The matrix is known to about `ε`, so a solution's error along
/// the direction such a pivot belongs to is about `ε / √ε`: it holds half
/// its digits, and fewer below.
fn floor() -> f64 {
    f64::EPSILON.sqrt()
}

/// Whether `C + l2 I` tells every feature apart, so that the minimum is at
/// one point and every step is solved: no pivot under [`floor`], and no
/// solution over its inverse, tried in one direction. A pivot over some of
/// the features is at least the one over all of them.
///
/// The pivots alone are not the matrix's: over `k - 1` rows the last one is
/// the rounding divided by the square of the last feature's part in the
/// combination that vanishes, and a small part put it at `3.0e-8` in a
/// stream and `8.5e-9` in the same rows fed afresh. The solution is that
/// rounding's inverse whatever the order. Its direction alternates and
/// grows, so that no sum or difference of features is at a right angle to
/// it (Higham's start for a condition estimate).
///
/// It reads the matrix alone, so it holds nothing of the descents before.
/// Otherwise (fewer rows than features, a feature that repeats another) the
/// minimum may be flat, and where a descent stops on it is where it started
/// from.
pub(super) fn definite(c: &[f64], k: usize, l2: f64) -> bool {
    crate::scratch::lend(&BUFS, |bufs| {
        let Bufs {
            a, rhs, z, solves, ..
        } = bufs;
        rhs.clear();
        rhs.extend((0..k).map(|i| {
            let size = 1.0 + i as f64 / k as f64;
            if i % 2 == 0 { size } else { -size }
        }));
        let apart = if l2 == 0.0 {
            solve_definite_in(solves, c, rhs, k, 1, floor(), z)
        } else {
            a.clear();
            a.extend_from_slice(c);
            for i in 0..k {
                a[i * k + i] += l2;
            }
            solve_definite_in(solves, a, rhs, k, 1, floor(), z)
        };
        if k > KEEP {
            *a = Vec::new();
        }
        let size = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>();
        // Of the squares: `|z| <= |rhs| / floor`.
        apart && size(z) * floor() * floor() <= size(rhs)
    })
}

/// Whether the step at `b` costs less than sweeping on: it costs what `m`
/// sweeps over the `k` features do, two operations an entry of `c` a sweep
/// against the factor's `n³ / 3` and `3 n²` to lay the system out and solve
/// it twice by a triangle, and the descent, whose last two sweeps' largest
/// moves were `before` and `delta`, would at that rate still not be under
/// `limit` after `m` more. After a step, two sweeps measure the rate again.
pub(super) fn due(
    since: Option<u32>,
    k: usize,
    b: &[f64],
    (before, delta): (f64, f64),
    limit: f64,
) -> bool {
    let n = b.iter().filter(|v| **v != 0.0).count();
    let (n, k) = (n as f64, k as f64);
    let m = (n * n * (n / 3.0 + 3.0) / (2.0 * k * k)).ceil();
    if since.is_some_and(|s| s < 2) {
        return false;
    }
    // By products, not `powi`, whose last bits are the platform's: this
    // decides which way the descent goes.
    let rate = delta / before;
    (0..m as u32).fold(delta, |move_, _| move_ * rate) >= limit
}

/// Move `b` to the minimiser over its nonzero coefficients. Where one of
/// them would cross 0 on the way it stops there, at exactly 0, and goes on
/// over the rest, so it ends on a minimiser that keeps every sign. Nothing
/// moves where a pivot is under [`floor`]: [`definite`] has said there is
/// none, but for its rounding.
#[cold]
#[inline(never)]
pub(super) fn step(
    c: &[f64],
    k: usize,
    d: &[f64],
    (l1, l2): (f64, f64),
    positive: bool,
    b: &mut [f64],
) {
    crate::scratch::lend(&BUFS, |bufs| {
        let Bufs {
            at,
            a,
            rhs,
            z,
            solves,
        } = bufs;
        loop {
            at.clear();
            at.extend((0..k).filter(|&i| b[i] != 0.0));
            let n = at.len();
            if n == 0 {
                break;
            }
            a.clear();
            rhs.clear();
            for (p, &i) in at.iter().enumerate() {
                a.extend(at.iter().map(|&j| c[i * k + j]));
                a[p * n + p] += l2;
                rhs.push(d[i] - l1.copysign(b[i]));
            }
            let crossed = solve_definite_in(solves, a, rhs, n, 1, floor(), z)
                && z.iter().all(|v| v.is_finite())
                && towards(at, z, l1 > 0.0 || positive, b);
            if n > KEEP {
                *a = Vec::new();
            }
            if !crossed {
                break;
            }
        }
    });
}

/// `b` at `at` moved to `z`, or, where `kinked` (the objective changes form
/// at 0), to the first point on the way where a coefficient reaches 0;
/// whether one did.
fn towards(at: &[usize], z: &[f64], kinked: bool, b: &mut [f64]) -> bool {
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
    share < 1.0
}

#[cfg(test)]
#[path = "face_tests.rs"]
mod tests;
