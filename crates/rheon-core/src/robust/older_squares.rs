//! `Σ v²` over a quantile target's rows, `v = λᵃ ω` their decayed weights, for
//! a state saved before the sum was kept: what Kish's size `(Σ v)²/Σ v²` of
//! the rows needs, and the band and the gate read (PLAN 889).
//!
//! Such a state holds `Σ v`, `Σ λᵃ` and `Σ λᵃ ω²`, the squares aged once and
//! not twice. Read as `Σ v²`, those give half of Kish's size to a fit in a
//! steady state, and a fit with a prediction to serve was withheld until the
//! rows after the load had made up the rest.
//!
//! **The rows held for the refit have it** while they are every row, **and so
//! has the Gram** where every row is in it, as the least-squares rows are: it
//! keeps its own `Σ v²`. Either one's weight is then all of `Σ v`, which is
//! how it is told. A band leaves rows out of the Gram, whose sum is then the
//! least the rows' can be.
//!
//! **Past that the state does not say**, and the sum is what rows of one
//! weight `ω` and one step apart have. Over `n` of them
//!
//! ```text
//! Σ λᵃ = (1 − λⁿ)/(1 − λ),    Σ λ²ᵃ = (1 − λ²ⁿ)/(1 − λ²)
//! Σ v² = Σ λᵃ ω² · (1 + λⁿ)/(1 + λ),    λⁿ = 1 − (1 − λ) Σ λᵃ
//! ```
//!
//! exactly. At uneven weights the ratio of the two sums depends on how old the
//! heavy rows are: it is that one on average where age and weight have nothing
//! to do with each other, and off it either way where one row holds much of
//! the weight.
//!
//! **The step** `λ` was taken at is not kept either: only the half-life. It is
//! read as one unit of the clock, a row's own on a clock of rows, and as the
//! nearest the counts allow where that is none: `n` is no less than the rows
//! the Gram has taken, and no more than without end, and either one gives the
//! `λ` that adds `n` rows up to `Σ λᵃ`.

use crate::huber_refit::pow_n;

/// How far from `Σ v` the Gram's weight may be and hold every row: a rounding
/// a row, and what is left out below it no part of a sum of squares.
const ALL: f64 = 1e-9;

/// What a state holds of a target's rows.
pub(super) struct Held {
    /// `Σ v`.
    pub(super) weight: f64,
    /// `Σ λᵃ`.
    pub(super) rows: f64,
    /// `Σ λᵃ ω²`.
    pub(super) squares: f64,
    /// `λ` over one unit of the clock.
    pub(super) lam: f64,
    /// `Σ v` and `Σ v²` of the rows held for the refit, 0 with none.
    pub(super) refit: (f64, f64),
    /// The Gram's, and the rows it has ever taken.
    pub(super) gram: (f64, f64, u64),
}

/// `Σ v²` of the rows, 0 where there are none.
pub(super) fn sum_of_squares(held: &Held) -> f64 {
    let (w, rows) = (held.weight, held.rows);
    if !(w > 0.0 && rows > 0.0) {
        return 0.0;
    }
    let (of_gram, least, taken) = held.gram;
    for (of, squares) in [held.refit, (of_gram, least)] {
        if squares > 0.0 && (of - w).abs() <= ALL * w {
            return squares;
        }
    }
    let lam = step(rows, held.lam, taken);
    let end = (1.0 - (1.0 - lam) * rows).max(0.0);
    // No more than one row of all the weight has.
    (held.squares * ((1.0 + end) / (1.0 + lam)))
        .max(least)
        .min(w * w)
}

#[cfg(test)]
thread_local! {
    /// The passes this thread's searches for the step took.
    static PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The decay from one row to the next, `lam` where a count of rows no less
/// than `taken` adds up to `rows` at it, and the nearest that has one.
fn step(rows: f64, lam: f64, taken: u64) -> f64 {
    let without_end = (1.0 - 1.0 / rows).max(0.0);
    let lam = lam.max(without_end);
    // `taken` rows add up to less than `rows` at any decay.
    let adds_up_to = |lam: f64| {
        if lam < 1.0 {
            (1.0 - pow_n(lam, taken)) / (1.0 - lam)
        } else {
            taken as f64
        }
    };
    if adds_up_to(lam) <= rows {
        return lam;
    }
    let (mut lo, mut hi) = (without_end, lam);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        #[cfg(test)]
        PASSES.with(|c| c.set(c.get() + 1));
        if adds_up_to(mid) <= rows {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[cfg(test)]
#[path = "older_squares_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "older_squares_edge_tests.rs"]
mod edge_tests;
