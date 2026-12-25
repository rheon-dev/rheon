//! numpy's `sign`: `+0` at either zero.

use super::sign;

#[test]
fn the_sign_of_zero_is_zero() {
    for v in [0.0, -0.0] {
        assert_eq!(sign(v).to_bits(), 0.0f64.to_bits());
    }
    assert_eq!(sign(3.0), 1.0);
    assert_eq!(sign(-3.0), -1.0);
}
