//! The start's information, scaled to a unit diagonal, is read only where
//! every parameter's own information is a number above 0.

use super::*;

/// `d`'s standard error is infinite where a parameter's information (here
/// `φ`'s, the second) is 0, negative or infinite: that row says nothing of
/// it, and what the other three give for `d` is not the answer.
#[test]
fn d_is_not_identified_beside_a_parameter_without_information() {
    let mut h = [0.0; 16];
    (0..4).for_each(|i| h[i * 5] = 1.0);
    assert_eq!(figarch_d_se(&h, 1.0), 1.0);
    for bad in [0.0, -1.0, f64::INFINITY] {
        h[5] = bad;
        assert!(
            figarch_d_se(&h, 1.0).is_infinite(),
            "{bad}: {}",
            figarch_d_se(&h, 1.0)
        );
    }
}
