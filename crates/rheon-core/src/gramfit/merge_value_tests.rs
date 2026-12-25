//! The merged Kish size where a part cannot say its own.

use super::*;
use crate::gramfit::merge_tests::{gram_of, rows};

/// A part with weight and no Kish size (not a positive finite number) leaves
/// the merged size unknown, rather than counting its weight and none of its
/// rows.
#[test]
fn a_part_that_cannot_count_its_rows_leaves_the_merged_size_unknown() {
    let (a, b) = (gram_of(&rows(1, 40, 3, 0.0)), gram_of(&rows(2, 30, 3, 0.0)));
    let cols = [0, 1, 2];
    let merged = |first: &OwnedGram| merge(&[first.arrays(), b.arrays()], &cols, None);
    assert!(merged(&a).target_n_kish[0].is_finite());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut part = a.clone();
        part.target_n_kish[0] = bad;
        assert!(merged(&part).target_n_kish[0].is_nan(), "{bad}");
        let within = merge_within(&[part.arrays(), b.arrays()], &cols, None);
        assert!(within.target_n_kish[0].is_nan(), "within {bad}");
    }
}

fn close_to(got: f64, want: f64) {
    assert!((got - want).abs() <= 1e-15 * want.abs(), "{got} vs {want}");
}

/// `w w_b / W²`, the plain form to the bit where it is a number (`(w/W)(w_b/W)`
/// rounds differently at 1 and 11), and read in shares where the product or
/// the square leaves the doubles either way.
#[test]
fn the_spread_weight_is_the_plain_quotient_and_holds_outside_the_doubles() {
    let (w, wb) = (1.0, 11.0);
    let t: f64 = w + wb;
    assert_ne!(w * wb / (t * t), (w / t) * (wb / t));
    assert_eq!(spread_weight(w, wb, t), w * wb / (t * t));
    // Past the doubles: the product and square overflow.
    close_to(spread_weight(1e200, 1e200, 2e200), 0.25);
    // Below them: both underflow.
    close_to(spread_weight(1e-200, 1e-200, 2e-200), 0.25);
    // Only the product underflows, though the quotient is a plain number.
    close_to(spread_weight(1e-200, 1e-200, 1e-100), 1e-200);
    // A weight of 0 is 0, whatever the other.
    assert_eq!(spread_weight(0.0, 1e200, 1e200), 0.0);
    assert_eq!(spread_weight(1e200, 0.0, 1e200), 0.0);
}

/// `(w a + w_b b) / W`, to the bit where that is a number (the shares round
/// differently at 1, 5, 1 and 2.1), read in shares where a product
/// overflows, and a side alone where the other weighs nothing.
#[test]
fn a_blend_is_the_plain_quotient_and_holds_where_a_product_overflows() {
    let (w, wb, a, b) = (1.0, 5.0, 1.0, 2.1);
    let t = w + wb;
    assert_ne!((w * a + wb * b) / t, (w / t) * a + (wb / t) * b);
    assert_eq!(blend(w, a, wb, b, t), (w * a + wb * b) / t);
    // `w a` overflows though the blend does not.
    close_to(blend(2.0, 1.5e308, 6.0, 1e308, 8.0), 1.125e308);
    close_to(blend(6.0, -1e308, 2.0, -1.5e308, 8.0), -1.125e308);
    // A side of no weight adds nothing, even where its moment is NaN.
    assert_eq!(blend(3.0, 2.0, 0.0, f64::NAN, 3.0), 2.0);
    assert_eq!(blend(0.0, f64::NAN, 3.0, 2.0, 3.0), 2.0);
    // A moment already past the doubles stays so: read in shares, a weight
    // small beside the total would multiply it by 0.
    assert_eq!(
        blend(1e-300, f64::INFINITY, 1e300, 1.0, 1e300),
        f64::INFINITY
    );
}

/// A part of no weight adds nothing to the means or the co-moments, even where its means
/// are NaN.
#[test]
fn a_part_of_no_weight_with_no_means_leaves_the_comoments() {
    let a = gram_of(&rows(1, 40, 3, 0.0));
    let mut b = gram_of(&rows(2, 30, 3, 0.0));
    b.weight_sum = 0.0;
    b.means.iter_mut().for_each(|m| *m = f64::NAN);
    b.target_weights.iter_mut().for_each(|w| *w = 0.0);
    let cols: Vec<usize> = (0..a.k).collect();
    let g = merge(&[a.arrays(), b.arrays()], &cols, None);
    assert_eq!(g.comoments, a.comoments);
    assert_eq!(g.means, a.means);
    let g = merge(&[b.arrays(), a.arrays()], &cols, None);
    assert_eq!(g.comoments, a.comoments);
}

/// A cross-moment whose weighted sum overflows is read in shares:
/// `(2·1.5e308 + 6·1e308) / 8 = 1.125e308`.
#[test]
fn a_cross_moment_whose_weighted_sum_overflows_is_read_in_shares() {
    let mut a = gram_of(&rows(1, 40, 3, 0.0));
    let mut b = gram_of(&rows(2, 30, 3, 0.0));
    a.target_weights[0] = 2.0;
    b.target_weights[0] = 6.0;
    for v in &mut a.cross_moments[..a.k] {
        *v = 1.5e308;
    }
    for v in &mut b.cross_moments[..b.k] {
        *v = 1e308;
    }
    let cols: Vec<usize> = (0..a.k).collect();
    let g = merge(&[a.arrays(), b.arrays()], &cols, None);
    for &v in &g.cross_moments[..g.k] {
        close_to(v, 1.125e308);
    }
}

/// Pooled within, a first part with no weight for a target takes the next
/// part's variance as it is, even where its own is NaN.
#[test]
fn a_weightless_first_part_within_takes_the_next_variance() {
    let mut a = gram_of(&rows(1, 40, 3, 0.0));
    let b = gram_of(&rows(2, 30, 3, 0.0));
    a.target_weights[0] = 0.0;
    a.target_vars[0] = f64::NAN;
    let cols: Vec<usize> = (0..a.k).collect();
    let g = merge_within(&[a.arrays(), b.arrays()], &cols, None);
    assert_eq!(g.target_vars[0], b.target_vars[0]);
}
