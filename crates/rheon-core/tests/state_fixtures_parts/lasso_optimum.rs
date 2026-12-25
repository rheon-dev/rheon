//! Kept `lasso` states whose solves reach the optimum from other starts since
//! PLAN 908 (rule 5's hundred-and-sixth exception, the user's, 2026-12-24).
//!
//! Where the features' correlation matrix tells every feature apart, each
//! penalty starts from its own saved coefficients, where all but the first
//! started from their neighbour's, and a solve may step straight to the
//! minimum over its nonzero slopes. The optimum is one point, so a solve ends
//! within what `tol` leaves of the frozen one (1e-10 of the target's spread at
//! the cases' `tol`), not on its last bits.
//!
//! What is held: the state loads and re-saves bytes that load back the same;
//! it goes on within [`BOUND`] of `1 + |pred|` of its frozen continuation,
//! every null the frozen one's and `weight_sum` to the bit. A state of schema
//! 72 or later is the current fixture's field for field but for `beta` and
//! the selection's error sums (`sel_err`, a window's snapshots' too), within
//! the same bound. One of 71 or earlier parts from the current fixture's by
//! [`KISH_FLOOR`]'s rule too, and is held to loading back the same.
//!
//! Measured on macOS arm64, 2026-12-24: the continuations by 2.6e-11
//! (`lasso_first_period`), 4.5e-11 (`lasso_floor`) and 1.0e-10
//! (`lasso_window_flat`), the states by 6.1e-11 (`beta`) and 3.0e-11
//! (`sel_err`). `lasso` and `lasso_window` have this bound from an earlier
//! exception ([`MOVED`]), and `lasso_positive` goes on to the bit.

use super::*;
use crate::cases::Run;

const CASES: &[&str] = &["lasso_first_period", "lasso_floor", "lasso_window_flat"];

/// Ten times the cases' `tol`.
const BOUND: f64 = 1e-9;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 75 && CASES.contains(&name)
}

/// The bound at the state's field `path`, as [`same_but_floats`] names it.
fn bound_at(path: &str) -> f64 {
    let last = path.rsplit('.').next().unwrap_or(path);
    let key = last.split('[').next().unwrap_or(last).trim_matches('"');
    if matches!(key, "beta" | "sel_err") {
        BOUND
    } else {
        0.0
    }
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    schema: u32,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    if schema >= 72 && f.writer == current.writer {
        let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
        same_but_floats(&decode(&saved), &decode(&current.bytes()), &bound_at, what);
    }
    let weight = if f.writer == writer() { 0.0 } else { TOL };
    for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        let slots = want.pred.len();
        same_out_by(
            &format!("{what}, row {i} after the save"),
            &got,
            &want,
            |n| if n == slots { weight } else { BOUND },
        );
    }
}
