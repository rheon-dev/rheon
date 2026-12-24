//! `tobit`'s row arithmetic and batch solver against closed forms and the
//! definitions.

use super::*;

/// At 0, `Φ = 1/2`, so `ln Φ = −ln 2`, `λ = φ(0)/Φ(0) = √(2/π)` and the
/// curvature `λ(0 + λ) = 2/π`.
#[test]
fn ln_cdf_at_zero_has_its_closed_form() {
    let r = ln_cdf_at(0.0);
    let pi = std::f64::consts::PI;
    for (got, want) in [
        (r.ln, -std::f64::consts::LN_2),
        (r.lam, (2.0 / pi).sqrt()),
        (r.curv, 2.0 / pi),
        (ln_cdf(0.0), -std::f64::consts::LN_2),
    ] {
        assert!((got - want).abs() <= 1e-15, "{got} {want}");
    }
}
