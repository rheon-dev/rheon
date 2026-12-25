//! The probit's log distribution function past its switch to the series.

use super::*;

/// Just past `u = −30`, where the asymptotic series takes over, `Φ` is still a
/// normal double, so `ln Φ` from `norm_cdf` (the `libm` crate's `erfc`) holds
/// its digits and the series must agree with it. The bound is above what the
/// rounding of `u/√2` leaves there (about `1e-13`), and under what any one
/// term of the series moves it by.
#[test]
fn the_probit_series_is_the_distributions_log_past_its_switch() {
    for u in [-30.01_f64, -30.5, -31.0, -33.0, -35.0] {
        let got = ln_norm_cdf(u);
        let want = crate::special::norm_cdf(u).ln();
        assert!((got - want).abs() < 6e-13, "{u}: {got:e} {want:e}");
    }
}
