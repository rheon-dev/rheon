//! STL's tests for what a changed operator could slip past, read against the
//! module's equations and statsmodels' rules.

use super::*;

/// A span of 3 is the smallest taken, for every smoother; 1 is refused.
#[test]
fn a_span_of_three_is_the_smallest_taken() {
    let base = StlCfg::new(2, 3);
    assert!(Stl::new(&base).is_ok());
    let with_trend = StlCfg {
        trend: Some(3),
        low_pass: Some(3),
        ..base.clone()
    };
    assert!(Stl::new(&with_trend).is_ok());
    for seasonal in [1, 2] {
        let e = Stl::new(&StlCfg::new(2, seasonal)).unwrap_err();
        assert!(e.contains("odd integer of at least 3"), "{e}");
    }
}

/// The local line is fitted while the weighted spread of positions is above a
/// thousandth of `n - 1`: two rows with weights 1 and `w` have a spread of
/// `sqrt(w) / (1 + w)`, here 0.0015 against 0.001, so the value at the
/// second row is the line's, that row's own value, not the weighted mean.
#[test]
fn the_line_is_fitted_down_to_a_thousandth_of_the_range() {
    let y = [3.0, 7.0];
    // A span far past the series gives both rows a tricube weight near 1.
    let at_second = |w2: f64| {
        let mut w = vec![0.0; 2];
        est(&y, 2, 101, 1, 2, 1, 2, &mut w, Some(&[1.0, w2]))
    };
    let line = at_second(2.25e-6);
    assert!((line - 7.0).abs() < 1e-6, "{line}");
    // Below the threshold, the weighted mean: nearly the first row's value.
    let mean = at_second(2.5e-7);
    assert!((mean - 3.0).abs() < 1e-5, "{mean}");
}
