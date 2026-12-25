//! Where the two-sample statistic of a split has nothing to compare.

use super::*;

/// A side of `n` weight, at `mean`, with `s` of squared deviations.
fn side(n: f64, mean: f64, s: f64) -> TargetVar {
    TargetVar { n, mean, s }
}

/// A side's Kish count is `n² / Σw²`: with no squared weight, or one that
/// overflowed, there is no count, and the sides cannot be compared.
#[test]
fn a_side_without_a_count_cannot_be_compared() {
    let (l, r) = (side(8.0, 1.0, 2.0), side(8.0, 3.0, 2.0));
    assert!(kish_t2(&l, 8.0, &r, 8.0).is_some());
    for (lw2, rw2) in [
        (0.0, 8.0),
        (8.0, 0.0),
        (f64::INFINITY, 8.0),
        (8.0, f64::INFINITY),
    ] {
        assert_eq!(kish_t2(&l, lw2, &r, rw2), None, "{lw2} {rw2}");
    }
}

/// The statistic has `n_l + n_r - 2` degrees of freedom and needs one: two
/// rows, one a side, are not enough, and three are.
#[test]
fn two_rows_have_no_degree_of_freedom_left() {
    let one = side(1.0, 1.0, 0.0);
    assert_eq!(kish_t2(&one, 1.0, &side(1.0, 3.0, 0.0), 1.0), None);
    // Two rows on the right, at 2 and 4: 3 rows, df 1.
    let two = side(2.0, 3.0, 2.0);
    let (t2, df) = kish_t2(&one, 1.0, &two, 2.0).expect("three rows");
    assert_eq!(df, 1.0);
    // Student's pooled two-sample statistic: `n_l n_r / n · d² / s²`.
    assert!((t2 - (2.0 / 3.0) * 4.0 / 2.0).abs() < 1e-15, "{t2}");
}

/// Sides without spread differ where their means do, and not where they do
/// not.
#[test]
fn sides_without_spread_differ_where_their_means_do() {
    let l = side(4.0, 1.0, 0.0);
    assert_eq!(
        kish_t2(&l, 4.0, &side(4.0, 1.0, 0.0), 4.0),
        Some((0.0, 6.0))
    );
    assert_eq!(
        kish_t2(&l, 4.0, &side(4.0, 2.0, 0.0), 4.0),
        Some((f64::INFINITY, 6.0))
    );
}

/// The sides differ where `p · tried` is below `delta`, and equal means give
/// `p = 1`: at `delta = 1` they do not differ.
#[test]
fn a_p_value_at_delta_is_not_below_it() {
    let l = side(8.0, 1.0, 2.0);
    let r = side(8.0, 1.0, 3.0);
    assert!(!means_differ(&l, 8.0, &r, 8.0, 1.0, 1));
    assert!(means_differ(&l, 8.0, &r, 8.0, 1.5, 1));
}
