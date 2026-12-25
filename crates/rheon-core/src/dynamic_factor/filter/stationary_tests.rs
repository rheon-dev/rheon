//! The stationary covariance of one factor's AR(2) against its closed form,
//! `γ0 = (1 − a2) / ((1 + a2) ((1 − a2)² − a1²))` for unit innovations, a lag
//! of 0 among the coefficients included.

use super::*;

#[test]
fn an_ar_2_has_the_variance_of_its_closed_form() {
    let s = Shape::new(2, 1, 2, true);
    for (a1, a2) in [
        (0.0, 0.5),
        (0.0, -0.9),
        (1e-12, 0.5),
        (0.5, 0.0),
        (0.3, 0.4),
        (1.2, -0.5),
        (0.0, 0.0),
    ] {
        let g0: f64 = (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) * (1.0 - a2) - a1 * a1));
        let g1 = a1 * g0 / (1.0 - a2);
        let g2 = a1 * g1 + a2 * g0;
        // The covariance of `[f_t, f_{t−1}, f_{t−2}]`.
        let want = [g0, g1, g2, g1, g0, g1, g2, g1, g0];
        let got = stationary(&s, &[a1, a2]).expect("stationary");
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-12 * g0,
                "a1 {a1} a2 {a2} entry {i}: {got} {want}"
            );
        }
    }
}
