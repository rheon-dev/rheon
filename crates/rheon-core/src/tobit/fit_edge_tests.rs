//! `tobit`'s row arithmetic where it changes form, and past what a double
//! holds.

use super::*;

/// `ln Φ(a)` alone is the number the reading with derivatives gives, to the
/// bit, at each switch of its form and beside it.
#[test]
fn ln_cdf_alone_is_the_readings_to_the_bit() {
    for a in [-5.0, 0.0, -0.0] {
        for a in [f64::next_down(a), a, f64::next_up(a)] {
            assert_eq!(ln_cdf(a).to_bits(), ln_cdf_at(a).ln.to_bits(), "{a:e}");
        }
    }
}

/// A row whose log-likelihood passes the largest double is no reading, though
/// its score and information are numbers.
#[test]
fn a_row_whose_likelihood_is_not_a_number_is_not_read() {
    assert!(read_row(0.0, 1.0, 1e200, EXACT).is_none());
    let far = read_row(0.0, 1.0, 1e150, EXACT).unwrap();
    assert_eq!((far.g, far.c), (1e150, 1.0));
}
