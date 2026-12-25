//! A row learned late, behind newer ones, in the warm-up's sums: `λ^a` of a
//! row among the weighted rows, and its own weight in Kish's count.

use super::*;

/// A late row's age has decayed it to a quarter here, and its weight with it:
/// 0.75 handed for a weight of 3.
const AGE: f64 = 0.25;
const WEIGHT: f64 = 0.75;

/// Before the switch a late row is `λ^a` of one weighted row, and joins
/// Kish's count at its own weight, so that a lone one reads as that weight.
#[test]
fn a_late_row_is_a_part_of_a_row_at_its_own_weight() {
    let mut sc = EwDiag::new(2);
    let mut w = Warmup::default();
    w.learn_row(&mut sc, &[1.0, 2.0], 1, 1.0, (WEIGHT, Some(AGE)), 0.0);
    assert_eq!(w.rows, AGE);
    assert_eq!((w.w, w.w2), (3.0, 9.0));
    assert_eq!(w.row_weight(sc.n_eff()), 3.0);
}

/// After the switch it is the same part of a weighted row.
#[test]
fn a_switched_warm_up_counts_a_late_row_by_its_age() {
    let mut w = Warmup {
        w: 3.0,
        w2: 5.0,
        switched: true,
        rows: 3.0,
        ..Warmup::default()
    };
    w.count_row(0.5, WEIGHT, Some(AGE));
    assert_eq!(w.rows, 1.5 + AGE);
}
