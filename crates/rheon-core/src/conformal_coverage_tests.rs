//! What [`Conformal::update_against_emitted`] counts as covered.
//!
//! The caller is shown `lo = pred - eq_lo` and `hi = pred + eq_hi`, so a row
//! is covered when its residual `y - pred` lies in `[-eq_lo, eq_hi]`, the
//! ends included. Where the two offsets cross (`-eq_lo > eq_hi`, a negative
//! offset on one side) the interval is un-crossed, `[min, max]` of the two.
//! An offset that is not finite leaves no interval to have covered, so the
//! row is no evidence either way.

use super::*;

/// The coverage one row leaves in a tracker that has started and scored
/// nothing yet: 1 for a covered row, 0 for a missed one, none for a row that
/// is no evidence.
fn scored(eq_lo: f64, eq_hi: f64, resid: f64) -> Option<f64> {
    let mut c = Conformal::new(0.9, 0.05).unwrap();
    // The row that starts the tracker is not scored.
    c.update_against(0.1, 1.0, 1.0, 1.0, None, 0);
    assert_eq!(c.coverage(), None);
    c.update_against_emitted(resid, 1.0, 1.0, 1.0, None, Some((eq_lo, eq_hi)), 0);
    c.coverage()
}

#[test]
fn the_emitted_interval_covers_its_ends_and_between_them_and_nothing_else() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (eq_lo, eq_hi, resid, covered) in [
        // [-2, 3]: between, at each end, past each end.
        (2.0, 3.0, 0.0, Some(true)),
        (2.0, 3.0, -2.0, Some(true)),
        (2.0, 3.0, 3.0, Some(true)),
        (2.0, 3.0, -2.5, Some(false)),
        (2.0, 3.0, 3.5, Some(false)),
        // [-3, 1]: each side has its own width.
        (3.0, 1.0, 2.0, Some(false)),
        (3.0, 1.0, -2.0, Some(true)),
        (3.0, 1.0, 0.0, Some(true)),
        // Crossed offsets: [3, 1] is read as [1, 3], and [-3, -1] as it is.
        (-3.0, 1.0, 2.0, Some(true)),
        (-3.0, 1.0, 0.0, Some(false)),
        (-3.0, 1.0, 4.0, Some(false)),
        (3.0, -1.0, -2.0, Some(true)),
        (3.0, -1.0, 0.0, Some(false)),
        // A side that is not finite leaves no interval: no evidence.
        (nan, 1.0, 1.0, None),
        (1.0, nan, -1.0, None),
        (inf, 1.0, 0.0, None),
        (1.0, inf, 0.0, None),
    ] {
        assert_eq!(
            scored(eq_lo, eq_hi, resid),
            covered.map(|hit| f64::from(u8::from(hit))),
            "offsets ({eq_lo}, {eq_hi}), residual {resid}"
        );
    }
}
