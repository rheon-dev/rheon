//! [`sums_bytes`]: what an entry of a window comes to by the partition alone,
//! held to the footprint of the sums it is of, before their Grams have parted
//! and after, and of a row alone, counted as the sums it becomes.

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

/// The bytes of a partition are those of the sums and of a row beside them.
#[test]
fn an_entrys_bytes_are_its_partitions() {
    let mut acc = shared();
    for n in [1, 3] {
        assert_eq!(acc.grams.grams.len(), n);
        let sums = AccSnap::held(&acc, 1.0);
        let row = AccRow {
            of: &acc.grams.of,
            z: &[1.0, 2.0, 0.5],
            y: &[Some(1.0), None, Some(0.0)],
            w: 1.0,
            gaps: TargetGaps::OwnRows,
        };
        let said = sums_bytes(n, 3, 3);
        assert_eq!(sums.footprint(), said, "{n}");
        assert_eq!(row.owned().footprint(), said, "{n}");
        if n == 1 {
            part(&mut acc);
        }
    }
}
