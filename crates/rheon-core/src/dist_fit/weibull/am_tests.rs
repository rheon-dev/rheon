//! The evaluators' refusals at the edges of the doubles.

use super::*;

/// A continuous row whose log density and score are finite while its observed
/// information `c²u` is not is refused: at `c = e⁴⁶⁰` and `x = λ`, `u = 1`.
#[test]
fn a_row_whose_information_overflows_is_refused() {
    let ln_c = 460.0;
    let c = libm::exp(ln_c);
    assert!(c.is_finite() && (c * c).is_infinite());
    assert_eq!(eval_cont(1.0, &[0.0, ln_c]), None);
}

/// A shape that underflows to 0 has no cell.
#[test]
fn a_cell_at_a_shape_of_zero_is_refused() {
    assert_eq!(libm::exp(-800.0), 0.0);
    assert_eq!(eval_interval(1.0, 2.0, &[0.0, -800.0]), None);
}

/// A cell too narrow for `u_b − u_a` to move in a double still has its mass,
/// the density over its width.
#[test]
fn a_cell_below_the_resolution_of_u_has_its_mass() {
    let (ln_s, ln_c): (f64, f64) = (0.0, libm::log(1e-3));
    let (a, b) = (1.0, 1.0 + f64::EPSILON);
    let (ll, _) = eval_interval(a, b, &[ln_s, ln_c]).expect("a cell of one ulp");
    let want = log_density(a, ln_s, ln_c) + libm::log(b - a);
    assert!((ll - want).abs() < 1e-9, "{ll} {want}");
}
