//! The variance [`spread_metric`] inverts is each value's distance from the
//! mean of the rows of weight, wherever the first of them lies.

use super::*;

/// The first row of weight is `2^53` from the rest and weighs next to
/// nothing, so the variance is that of the other four, `2, 4, 6, 8` at weight
/// 1: 5.
#[test]
fn the_variance_is_about_the_mean_however_far_the_first_row_is() {
    let far = 9_007_199_254_740_992.0; // 2^53
    let x: Vec<Vec<f64>> = [far, 2.0, 4.0, 6.0, 8.0].map(|v| vec![v]).to_vec();
    let w = [1e-60, 1.0, 1.0, 1.0, 1.0];
    assert_eq!(spread_metric(&x, &w, 1)[0], 1.0 / 5.0);
}

/// A first row that is not 0: `3, 1, 5` at weight 1 have mean 3 and variance
/// `8/3`.
#[test]
fn the_variance_is_about_the_mean_of_a_first_row_that_is_not_zero() {
    let x: Vec<Vec<f64>> = [3.0, 1.0, 5.0].map(|v| vec![v]).to_vec();
    assert_eq!(spread_metric(&x, &[1.0; 3], 1)[0], 1.0 / (8.0 / 3.0));
}
