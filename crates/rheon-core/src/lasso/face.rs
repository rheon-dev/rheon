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
//! to `z`, a parabola whose slope steps up by `2 l1 |z_i - b_i|` where a
//! coefficient crosses 0, and the step goes to its least point on that line
//! ([`along`]): `z` where no sign changes, and otherwise short of it, past
//! some crossings, or on one, which leaves that coefficient at exactly 0. A
//! sweep lowers the objective too, so sweeps and steps in any order are
//! still a descent. The step decides nothing: the sweep after it moves each
//! coefficient by what is left of its own optimality condition, zero or not,
//! and that is the stopping rule as before.
//!
//! **How many systems a step.** Short of `z` there is a system over the
//! coefficients left to go on to. Going on to the last one takes one
//! coefficient off a factorization: 300 features under an elastic net on
//! fewer rows took 50 a descent, where the sweeps move every sign at once.
//! Going back to the sweeps after each takes a fifth of that, but left 6
//! descents in 1,950 out of sweeps on barely more rows than features, and a
//! descent cut short keeps something of its start. So a step solves one
//! system while the descent is in the first quarter of its sweeps, and from
//! there each step twice as many as the one before: none of the 1,950 ran
//! out, for no more systems. One step solves no more than there are
//! features, so that rounding cannot turn one sign back and forth in it.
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
    crossings: Vec<(f64, usize)>,
    solves: Solves,
}

thread_local! {
    static BUFS: std::cell::Cell<Option<Box<Bufs>>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    pub(super) static DEFINITE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
    #[cfg(test)]
    DEFINITE_CALLS.with(|n| n.set(n.get() + 1));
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

/// Move `b` to the least point of the objective on the line to the
/// minimiser over its nonzero coefficients, their signs held, and where that
/// is short of the minimiser on from there likewise, over `most` systems at
/// most. Nothing moves where a pivot is under [`floor`]: [`definite`] has
/// said there is none, but for its rounding.
#[cold]
#[inline(never)]
pub(super) fn step(
    c: &[f64],
    k: usize,
    d: &[f64],
    (l1, l2): (f64, f64),
    positive: bool,
    b: &mut [f64],
    most: u32,
) {
    // What a crossing adds to the slope of the objective, over the
    // coefficient's way: under `positive`, the ray stops at the first crossing.
    let kink = 2.0 * l1;
    crate::scratch::lend(&BUFS, |bufs| {
        let Bufs {
            at,
            a,
            rhs,
            z,
            crossings,
            solves,
        } = bufs;
        for _ in 0..most {
            at.clear();
            at.extend((0..k).filter(|&i| b[i] != 0.0));
            let n = at.len();
            a.clear();
            rhs.clear();
            for (p, &i) in at.iter().enumerate() {
                a.extend(at.iter().map(|&j| c[i * k + j]));
                a[p * n + p] += l2;
                rhs.push(d[i] - l1.copysign(b[i]));
            }
            let short = n > 0
                && solve_definite_in(solves, a, rhs, n, 1, floor(), z)
                && z.iter().all(|v| v.is_finite())
                && along(at, a, rhs, z, kink, positive, crossings, b);
            if n > KEEP {
                *a = Vec::new();
            }
            if !short {
                break;
            }
        }
    });
}

/// `b` at `at` moved towards `z`, the solution of `a z = rhs`, to the least
/// point on the way. At a share `t` of the way the objective's slope is
/// `g (t - 1)`, `g = (z - b)ᵀ a (z - b)`, and `kink |z_i - b_i|` more for
/// each coefficient that has crossed 0 by then. Whether it stopped short of
/// `z`.
#[allow(clippy::too_many_arguments)]
fn along(
    at: &[usize],
    a: &[f64],
    rhs: &[f64],
    z: &[f64],
    kink: f64,
    positive: bool,
    crossings: &mut Vec<(f64, usize)>,
    b: &mut [f64],
) -> bool {
    let n = at.len();
    crossings.clear();
    if positive || kink > 0.0 {
        crossings.extend(
            at.iter()
                .zip(z)
                .enumerate()
                .filter(|&(_, (&i, &z))| z * b[i].signum() < 0.0)
                .map(|(p, (&i, &z))| (b[i] / (b[i] - z), p)),
        );
    }
    if crossings.is_empty() {
        for (&i, &z) in at.iter().zip(z) {
            b[i] = z;
        }
        return false;
    }
    crossings.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
    let g: f64 = (0..n)
        .map(|p| {
            let row = &a[p * n..][..n];
            let ab: f64 = row.iter().zip(at).map(|(a, &j)| a * b[j]).sum();
            (z[p] - b[at[p]]) * (rhs[p] - ab)
        })
        .sum();
    if g.is_nan() || g <= 0.0 {
        // On the minimiser, to rounding.
        return false;
    }
    if positive {
        let share = crossings[0].0;
        for (&i, &z) in at.iter().zip(z) {
            b[i] = (b[i] + share * (z - b[i])).max(0.0);
        }
        for &(t, p) in crossings.iter() {
            if t > share {
                break;
            }
            b[at[p]] = 0.0;
        }
        return true;
    }
    let (mut share, mut added, mut zero) = (1.0, 0.0, None);
    for &(t, p) in crossings.iter() {
        if g * (t - 1.0) + added >= 0.0 {
            break;
        }
        added += kink * (z[p] - b[at[p]]).abs();
        if g * (t - 1.0) + added >= 0.0 {
            (share, zero) = (t, Some(p));
            break;
        }
    }
    if zero.is_none() {
        share = 1.0 - added / g;
    }
    for (p, (&i, &z)) in at.iter().zip(z).enumerate() {
        b[i] = if zero == Some(p) {
            0.0
        } else {
            b[i] + share * (z - b[i])
        };
    }
    true
}

#[cfg(test)]
#[path = "face_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "face_more_tests.rs"]
mod more_tests;
