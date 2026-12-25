//! [`Acc::snapshot_bytes`]: what a window's snapshot of the accumulators can
//! come to, held to the footprint of the snapshot they form, and to the one
//! they form once their Grams have parted and their low parts are kept.

use super::*;
use crate::window::Footprint;

/// Three targets sharing one Gram, on rows all of them carry.
fn shared() -> Acc {
    let rows: [([f64; 3], [f64; 3], f64); 3] = [
        ([1.0, 2.0, -1.0], [1.0, 4.0, 2.0], 1.0),
        ([1.0, -1.0, 3.0], [-2.0, 0.5, 1.0], 2.0),
        ([1.0, 0.5, 0.5], [3.0, 1.0, -1.0], 1.0),
    ];
    let mut acc = Acc::new(3, 3, 0, false);
    for (z, y, w) in rows {
        acc.learn(&z, &y.map(Some), 1.0, w, TargetGaps::OwnRows);
    }
    acc
}

/// Two rows with different targets missing, which leave each target a Gram.
fn part(acc: &mut Acc) {
    for y in [[Some(1.0), None, Some(2.0)], [None, Some(1.0), Some(2.0)]] {
        acc.learn(&[1.0, 1.0, 1.0], &y, 1.0, 1.0, TargetGaps::OwnRows);
    }
    assert_eq!(acc.grams.grams.len(), 3);
}

fn footprint(acc: &Acc) -> usize {
    acc.snapshot(1.0).footprint()
}

/// With neither asked, the bytes are the snapshot's as they stand.
#[test]
fn the_bytes_as_they_stand_are_the_snapshots() {
    let acc = shared();
    assert_eq!(acc.grams.grams.len(), 1);
    assert_eq!(acc.snapshot_bytes(false, false), footprint(&acc));
}

/// With `lows`, they are the snapshot's once the low parts are kept; and
/// once they are kept, asking adds nothing.
#[test]
fn the_low_parts_are_counted_once() {
    let mut acc = shared();
    let with = acc.snapshot_bytes(false, true);
    acc.keep_square_lo();
    assert_eq!(with, footprint(&acc));
    assert_eq!(acc.snapshot_bytes(false, true), footprint(&acc));
    assert_eq!(acc.snapshot_bytes(false, false), footprint(&acc));
}

/// With `parts`, they are the snapshot's once every target has a Gram of its
/// own, with the low parts too where both are asked.
#[test]
fn the_grams_a_row_may_part_are_counted() {
    for lows in [false, true] {
        let mut acc = shared();
        let most = acc.snapshot_bytes(true, lows);
        if lows {
            acc.keep_square_lo();
        }
        part(&mut acc);
        assert_eq!(most, footprint(&acc), "lows {lows}");
        // Every Gram parted: no more to come.
        assert_eq!(acc.snapshot_bytes(true, lows), footprint(&acc));
    }
}
