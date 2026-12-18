//! Kept `v72/gmm_tied_pair`, 2.1.0's own file of a tied mixture of two
//! components (PLAN 797; rule 5's eighty-fourth exception, the user's,
//! 2026-12-18).
//!
//! From schema 73 (PLAN 641) a tied mixture keeps its shared covariance as
//! the components' covariances summed at their weights (`pooled`), each row
//! adding each component's step, where 2.1.0 read it as every row's moments
//! (`total`) less the components' spread. The quantity is the same, the
//! within-component scatter; only the arithmetic changed (tier (b)). A 72
//! state loads with `pooled` formed once from its `total` in 72's arithmetic
//! (`pool_total`), so its first read, before a learned row's step, is
//! 2.1.0's to the bit; from the first step its numbers part from the frozen
//! continuation by the two arithmetics' rounding. One component is untouched
//! (`gmm_tied` converts exactly), and a state 2.2.0 wrote already holds
//! `pooled` (`v75/` continues to the bit), so the rule is schema 72's alone.
//!
//! What is held: the state re-saves bytes that load back the same (tier
//! (a)); converted, it is the current fixture's field for field with every
//! float within [`STATE`] of `1 + |x|` (2.4e-16 measured); row 0 of the
//! continuation, read before the first step, and `weight_sum` on every row
//! are the frozen ones to the bit; every other number within
//! [`CONTINUATION`] of `1 + |frozen|` (4.6e-15 measured, macOS arm64,
//! 2026-12-18; the bound is the one 641's CHANGELOG entry states).

use super::*;
use crate::cases::Run;

/// How far a converted state's floats may part from the current fixture's.
const STATE: f64 = 1e-14;

/// How far a continued number may part from the frozen continuation's.
const CONTINUATION: f64 = 1e-13;

/// The rows read before the first learned row's step: the loaded state's
/// read in 72's arithmetic, which the loader's doc holds to the bit. The
/// case's first row after the save weighs 2.5, so the second read is after
/// a step.
const BEFORE_A_STEP: usize = 1;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "gmm_tied_pair"
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    if same_writer {
        let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
        same_but_floats(&decode(&saved), &decode(&current.bytes()), &|_| STATE, what);
    }
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    let n_pred = |o: &Out| o.pred.len();
    let mut largest = 0.0f64;
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        let what = format!("{what}, row {i} after the save");
        if i < BEFORE_A_STEP {
            same_out(&what, &got, &frozen, tol);
            continue;
        }
        let np = n_pred(&got);
        same_out_by(&what, &got, &frozen, |n| {
            if n == np { tol } else { tol.max(CONTINUATION) }
        });
        for (g, w) in got
            .pred
            .iter()
            .chain(&got.extra)
            .zip(frozen.pred.iter().chain(&frozen.extra))
        {
            if g.is_finite() && w.is_finite() {
                largest = largest.max((g - w).abs() / (1.0 + w.abs()));
            }
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: moved from its frozen continuation by at most {largest:e}");
    }
}
