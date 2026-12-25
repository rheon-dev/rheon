//! A row taken by a mean whose history keeps no share.

use super::from_row;

/// At `a = 0` the pair is `(x, 0)`, the first row's to the bit: the sign of
/// a zero with it.
#[test]
fn a_mean_with_no_history_takes_the_row_to_the_bit() {
    for x in [-0.0, 0.0, 1.0, -3.5e40] {
        let (mut hi, mut lo) = (7.0, 1e-17);
        from_row(&mut hi, &mut lo, x, x - 7.0, 0.0);
        assert_eq!(hi.to_bits(), x.to_bits(), "{x}");
        assert_eq!(lo.to_bits(), 0.0f64.to_bits(), "{x}");
    }
}
