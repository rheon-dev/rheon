//! What [`SignedConformal`] counts as covered, and which of the offsets a
//! score-time row carries each level of a [`ConformalSlot`] steps against.

use super::*;

/// The coverage one row leaves in a signed tracker that has started and
/// scored nothing yet: 1 for a covered row, 0 for a missed one, none for a
/// row that is no evidence.
fn scored(eq_lo: f64, eq_hi: f64, resid: f64) -> Option<f64> {
    let mut c = SignedConformal::new(0.9, 0.05).unwrap();
    // The row that starts the tracker is not scored.
    c.update(0.1, 1.0, 1.0, 1.0);
    assert_eq!(c.coverage(), None);
    c.update_against(resid, 1.0, 1.0, 1.0, None, Some((eq_lo, eq_hi)), 0);
    c.coverage()
}

/// The emitted interval is `[pred - eq_lo, pred + eq_hi]`, so a row is
/// covered when its residual lies in `[-eq_lo, eq_hi]`, ends included;
/// crossed offsets are un-crossed to `[min, max]`; an offset that is not
/// finite leaves no interval, and the row is no evidence.
#[test]
fn the_signed_emitted_interval_covers_its_ends_and_between_them_and_nothing_else() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (eq_lo, eq_hi, resid, covered) in [
        (2.0, 3.0, 0.0, Some(true)),
        (2.0, 3.0, -2.0, Some(true)),
        (2.0, 3.0, 3.0, Some(true)),
        (2.0, 3.0, -2.5, Some(false)),
        (2.0, 3.0, 3.5, Some(false)),
        (3.0, 1.0, 2.0, Some(false)),
        (3.0, 1.0, -2.0, Some(true)),
        (-3.0, 1.0, 2.0, Some(true)),
        (-3.0, 1.0, 0.0, Some(false)),
        (-3.0, 1.0, 4.0, Some(false)),
        (3.0, -1.0, -2.0, Some(true)),
        (3.0, -1.0, 0.0, Some(false)),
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

const LEVELS: [f64; 2] = [0.8, 0.95];
const RATE: f64 = 0.05;

/// A two-level slot whose trackers have started, and its offsets
/// `(q_lo, q_hi)` per level at `sigma = 1`, which are then the multipliers.
fn started(symmetric: bool) -> (ConformalSlot, Vec<f64>, Vec<f64>) {
    let mut slot = ConformalSlot::new(&LEVELS, RATE, symmetric).unwrap();
    slot.update_against_hits(0.0, 1.0, 1.0, 1.0, None, &[None, None], 0);
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    slot.raw_offsets(1.0, &mut lo, &mut hi);
    (slot, lo, hi)
}

/// `shown` holds `[q_lo_0, q_hi_0, q_lo_1, q_hi_1]`. Each symmetric level
/// scores `|resid|` against its own `q_lo` and steps its multiplier up by
/// `rate · (1 - α)` on a miss, down by `rate · α` otherwise.
#[test]
fn each_symmetric_level_steps_against_its_own_shown_radius() {
    for missed in 0..2 {
        let (mut slot, before, _) = started(true);
        // The other level's radius and both unread upper entries are on the
        // other side of the residual.
        let shown: [f64; 4] = if missed == 0 {
            [0.5, 2.0, 2.0, 0.5]
        } else {
            [2.0, 0.5, 0.5, 2.0]
        };
        slot.update_against_hits(1.0, 1.0, 1.0, 1.0, Some(&shown), &[None, None], 0);
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        slot.raw_offsets(1.0, &mut lo, &mut hi);
        for li in 0..2 {
            let miss = f64::from(u8::from(li == missed));
            let want = before[li] + RATE * (miss - (1.0 - LEVELS[li]));
            assert!(
                (lo[li] - want).abs() < 1e-12,
                "level {li}, level {missed} missed: {} against {want}",
                lo[li]
            );
        }
    }
}

/// An asymmetric level scores each side on its own: below `pred - q_lo` or
/// above `pred + q_hi` is a miss of that side only, and each side's
/// multiplier steps by `rate · (miss - α/2)` against its own entry of
/// `shown`. A residual of 0 misses exactly the side whose offset is below 0.
#[test]
fn each_asymmetric_level_and_side_steps_against_its_own_shown_offset() {
    for missed in 0..4 {
        let (mut slot, before_lo, before_hi) = started(false);
        let mut shown = [1.0; 4];
        shown[missed] = -1.0;
        slot.update_against_hits(0.0, 1.0, 1.0, 1.0, Some(&shown), &[None, None], 0);
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        slot.raw_offsets(1.0, &mut lo, &mut hi);
        for li in 0..2 {
            let half_alpha = 0.5 * (1.0 - LEVELS[li]);
            for (side, (after, before)) in [(&lo, &before_lo), (&hi, &before_hi)]
                .into_iter()
                .enumerate()
            {
                let miss = f64::from(u8::from(2 * li + side == missed));
                let want = before[li] + RATE * (miss - half_alpha);
                assert!(
                    (after[li] - want).abs() < 1e-12,
                    "level {li} side {side}, shown[{missed}] missed: {} against {want}",
                    after[li]
                );
            }
        }
    }
}
