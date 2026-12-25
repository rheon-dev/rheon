//! What [`QuadWork`] keeps between calls: the last form's solution, which a
//! quantile nudge reads as `A⁻¹u` (`Robust::left_of_residual`; docs/PLAN.md
//! task 1017).

use super::*;

/// `QuadWork::solution` is empty before any form, and after `quad_form(d)` it
/// is `A⁻¹d`, held to faer's partial-pivot LU, which shares no arithmetic with
/// the Cholesky the factor solves by. A later form of another order leaves
/// its own solution, of its own length.
#[test]
fn the_kept_column_holds_the_last_forms_solution() {
    let mut work = QuadWork::default();
    assert!(work.solution().is_empty(), "before any form");
    let three = [4.0, 1.0, 0.5, 1.0, 3.0, -0.25, 0.5, -0.25, 2.0];
    let two = [2.0, -0.75, -0.75, 5.0];
    for (a, d) in [
        (&three[..], &[1.0, -2.0, 0.5][..]),
        (&three[..], &[-3.0, 0.25, 4.0][..]),
        (&two[..], &[7.0, -1.5][..]),
    ] {
        let factor = SpdFactor::of(a, d.len()).expect("positive definite");
        let form = factor.quad_form(d, &mut work);
        let want = crate::oracle::solve(a, d);
        assert_eq!(work.solution().len(), d.len());
        for (got, want) in work.solution().iter().zip(&want) {
            assert!((got - want).abs() < 1e-12, "{got} for {want}");
        }
        let dot: f64 = d.iter().zip(&want).map(|(d, x)| d * x).sum();
        assert!((form - dot).abs() < 1e-12, "{form} for {dot}");
    }
}
