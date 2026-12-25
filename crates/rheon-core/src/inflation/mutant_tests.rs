//! The two forms of the inflation statistic, by their formulas.

use super::*;

#[test]
fn each_form_is_its_formula() {
    let (s, b) = (InflationForm::InSample, InflationForm::Bound);
    assert!(b.is_bound() && !s.is_bound());
    assert!(is_in_sample(&s) && !is_in_sample(&b));
    // `sqrt(1 + 3 / 12)` and `sqrt(1 + 3 / 8)`.
    assert_eq!(s.ratio(3.0, 12.0), Some(1.25_f64.sqrt()));
    assert_eq!(b.ratio(3.0, 12.0), Some(1.375_f64.sqrt()));
    assert_eq!(bound_ratio(3.0, 12.0), 1.375_f64.sqrt());
    for form in [s, b] {
        for (p, n) in [(3.0, 0.0), (3.0, -1.0), (3.0, f64::NAN), (f64::NAN, 12.0)] {
            assert_eq!(form.ratio(p, n), None, "{p} {n}");
        }
        assert_eq!(form.ratio(f64::INFINITY, 12.0), None);
    }
    assert_eq!(s.ratio(0.0, 1.0), Some(1.0));
    assert!(bound_ratio(3.0, 4.0).is_infinite());
    assert!(bound_ratio(3.0, 3.0).is_infinite());
    assert_eq!(KISH_ROUNDING, 16.0 * f64::EPSILON);
}

/// Kish's size within its rounding of `p + 1` is `p + 1`: the margin is
/// `(p + 1)` of 16 units of `ε`, itself inside it.
#[test]
fn the_rounding_margin_is_p_plus_1_units_inclusive() {
    let eps = f64::EPSILON;
    assert!(bound_ratio(0.0, 1.0 + 16.0 * eps).is_infinite());
    assert_eq!(bound_ratio(0.0, 1.0 + 17.0 * eps), 1.0);
    // 72 units past 5, inside the margin of 80.
    assert!(bound_ratio(4.0, 5.0 + 72.0 * eps).is_infinite());
    assert!(bound_ratio(4.0, 5.0 + 88.0 * eps).is_finite());
}
