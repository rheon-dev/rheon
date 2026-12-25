//! When a prior held in a factor hides the rows folded beside it, on both
//! sides of each threshold.

use super::*;

/// A pivot is noise while what it keeps is within `4u · rows · was`, `u =
/// ε/2` (four roundings of `u` a rotation), and not one double above it.
#[test]
fn a_pivot_is_unresolved_up_to_the_rounding_of_its_folds() {
    // 4u · 7 rows · a pivot of 5 = 70 ε.
    let line = 70.0 * f64::EPSILON;
    assert!(unresolved(0.0, 5.0, 7.0));
    assert!(unresolved(line, 5.0, 7.0));
    assert!(!unresolved(line.next_up(), 5.0, 7.0));
}

/// The rows are hidden where the prior at their own size, `held / rows`, is
/// within the rounding the folds left at the old size, `4u · rows · sized`,
/// *and* every pivot weighs no more than twice the prior. Each half decides
/// on its own line, and neither alone.
#[test]
fn rows_are_hidden_where_both_their_size_and_every_pivot_say_so() {
    let (rows, sized, prior) = (8.0, 3.0, 8.0);
    // 4u · 8 rows · 3 = 48 ε, of the rows' mean weight `held / 8`.
    let held = 384.0 * f64::EPSILON;
    // Pivots of 4 square to 16 = 2 · prior, on the line.
    let is = |held: f64, pivots: &[f64]| hidden(held, rows, sized, prior, pivots.iter().copied());
    assert!(is(held, &[0.0, 4.0]));
    assert!(is(held, &[]));
    // Rows that weigh more than the rounding covers are not hidden, however
    // small their pivots.
    assert!(!is(held.next_up(), &[0.0, 4.0]));
    // A pivot past twice the prior shows the rows moved the fit, even the
    // last one.
    assert!(!is(held, &[4.0_f64.next_up()]));
    assert!(!is(held, &[1.0, 4.0_f64.next_up()]));
    assert!(!is(held, &[4.5, 1.0]));
}

/// The rows that weigh `held` are the fit's own count from 1 up, and below
/// 1, which no rows make, as many as of the newest row's weight.
#[test]
fn a_count_under_one_is_read_from_the_newest_rows_weight() {
    assert_eq!(rows_of(1.0, 6.0, 2.0), 1.0);
    assert_eq!(rows_of(2.5, 6.0, 2.0), 2.5);
    assert_eq!(rows_of(0.5, 6.0, 2.0), 3.0);
    assert_eq!(rows_of(0.0, 6.0, 2.0), 3.0);
}
