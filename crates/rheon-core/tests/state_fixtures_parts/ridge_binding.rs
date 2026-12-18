//! Kept `v72/expectile_ridge_no_intercept`, 2.1.0's own file of the form
//! without an intercept at a ridge of 0.3 (PLAN 797; rule 5's fiftieth
//! exception, widened by the user, 2026-12-18).
//!
//! The fiftieth exception's definition (PLAN 678): from schema 73 each
//! slope's penalty reads its feature's spread at the rows' raw weights
//! (`raw_moments`), where 2.1.0 read it at the sides' weights its sums hold.
//! A 72 state loads with the moments seeded from its sums (here each
//! feature's mean square, the form without an intercept), so its fit at the
//! load is 2.1.0's; the rows it learns after come in at their raw weights.
//! The other kept cases sit at a ridge of 1e-6 and move by under 1e-5
//! ([`MOMENTS_SEEDED_BOUND`]); this one's ridge of 0.3 binds, and it moves
//! by 0.134 of `1 + |pred|` (row 11, its second target; macOS arm64,
//! 2026-12-18), toward the new definition: on every slot it lies no farther
//! from the current fixture's continuation (the new definition from the
//! first row) than the frozen one does.
//!
//! What is held: the moments seeded from the sums and every other field the
//! kept state's ([`moments_seeded_rule`]); the state re-saves bytes that
//! load back the same (tier (a)) and is not the current fixture's; rows 0
//! and 1, read from the saved fit before an update reaches a prediction, and
//! `weight_sum` on every row are the frozen continuation's to the bit; every
//! prediction within [`BOUND`] of `1 + |frozen|` of the frozen one, and no
//! farther from the current fixture's than the frozen one is.

use super::*;
use crate::cases::Run;

/// How far a prediction may part from the frozen continuation's: 1.12 times
/// the 0.134 measured.
const BOUND: f64 = 0.15;

/// The rows read from the saved fit, before an update reaches a prediction.
const FROM_THE_SAVED_FIT: usize = 2;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "expectile_ridge_no_intercept"
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, current: &Fixture, what: &str) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    moments_seeded_rule(&decode(&f.bytes()), &decode(&saved), what);
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    let ctol = if current.writer == writer() { 0.0 } else { TOL };
    let mut largest = 0.0f64;
    let rows = f.rows();
    for (i, ((row, frozen), now)) in rows.iter().zip(f.outs()).zip(current.outs()).enumerate() {
        let got = m.step(row);
        let what = format!("{what}, row {i} after the save");
        if i < FROM_THE_SAVED_FIT {
            same_out(&what, &got, &frozen, tol);
            continue;
        }
        assert!(agree(got.n_eff, frozen.n_eff, tol), "{what}: weight_sum");
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}");
        for (j, ((g, w), c)) in got.pred.iter().zip(&frozen.pred).zip(&now.pred).enumerate() {
            assert_eq!(g.is_nan(), w.is_nan(), "{what}, slot {j}: {g} against {w}");
            if g.is_nan() {
                continue;
            }
            let gap = (g - w).abs() / (1.0 + w.abs());
            assert!(
                gap <= BOUND.max(tol),
                "{what}, slot {j}: {g:e} against the frozen {w:e}"
            );
            largest = largest.max(gap);
            // Toward the new definition: no farther from the current
            // fixture's continuation than the frozen one is (within the
            // writers' tolerance where they differ).
            let slack = (tol + ctol) * (1.0 + c.abs());
            assert!(
                (g - c).abs() <= (w - c).abs() + slack,
                "{what}, slot {j}: {g:e} is farther from the current fixture's {c:e} than the \
                 frozen {w:e}"
            );
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: moved from its frozen continuation by at most {largest:e}");
    }
}
