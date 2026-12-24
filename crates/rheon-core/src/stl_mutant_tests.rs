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
