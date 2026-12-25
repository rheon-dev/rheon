//! What a restored fixed form's per-target weights must be.

use super::uneven_tests::fixed;
use super::*;

/// The level's weight is above 0 or not yet set (NaN), and the trend's is
/// never 0; anything else is not a state this form reaches.
#[test]
fn a_restored_weight_is_positive_or_unset_and_the_trends_is_not_zero() {
    for cfg in fixed(10.0) {
        let mut m = Holt::new(cfg).unwrap();
        for i in 0..20 {
            m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
        }
        assert!(m.fixed_shape_ok());
        for (w, ok) in [
            ([f64::NAN, 1.0], true),
            ([2.0, -1.0], true),
            ([0.0, 1.0], false),
            ([-1.0, 1.0], false),
            ([2.0, 0.0], false),
            ([f64::NAN, 0.0], false),
        ] {
            let mut t = m.clone();
            t.gain_w[0] = w;
            assert_eq!(t.fixed_shape_ok(), ok, "{w:?}");
        }
    }
}
