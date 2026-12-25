//! [`EwCov::q_parts`] holds `Σw²` as `q · 4^s`, where it is in the doubles and
//! below them.

use super::*;

/// Rows of weights 1, 2 and 3 with no decay sum to 14; a decay of `1e-170`
/// takes the sum to `14e-340`, below the doubles, which the parts still hold.
#[test]
fn the_parts_are_the_sum_of_squared_weights() {
    let mut m = EwCov::new(2);
    for (i, w) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        m.update(&[f64::from(u8::try_from(i).unwrap()), 1.0], 1.0, w);
    }
    let (q, s) = m.q_parts().unwrap();
    assert_eq!(crate::sqsum::value(q, s), 14.0);
    m.update(&[0.0, 0.0], 1e-170, 0.0);
    let (q, s) = m.q_parts().unwrap();
    let got = q.log2() + 2.0 * f64::from(s);
    let want = 14f64.log2() - 340.0 * 10f64.log2();
    assert!((got - want).abs() < 1e-9, "{got} {want}");
}
