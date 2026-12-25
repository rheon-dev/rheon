//! The line fit's gains where their parts run below the normal doubles.

use super::*;

/// Every weight scaled by one power of two changes no fit, so no prediction:
/// the gains read only the weights' ratios. At `2^−535` the line fit's
/// `S0 · w · ā²` is a subnormal of a handful of bits, though `S0 · w · ā²/S0'`
/// is a normal double of all of them.
#[test]
fn a_spread_term_formed_from_a_subnormal_product_moves_no_prediction() {
    for scale in [2f64.powi(-535), 2f64.powi(-532)] {
        let run = |w: f64| {
            let mut m = Holt::new(HoltCfg::default()).unwrap();
            (0..40)
                .map(|i| {
                    let y = 2.0 * f64::from(i) + 0.7 * f64::from((i * 37) % 11);
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    let weight = w * (1.0 + 0.3 * f64::from((i * 13) % 7));
                    m.step(&[], &[Some(y)], d, weight).pred[0]
                })
                .collect::<Vec<_>>()
        };
        let (got, want) = (run(scale), run(1.0));
        for (i, (g, w)) in got.iter().zip(&want).enumerate().skip(1) {
            assert!(
                (g - w).abs() <= 1e-9 * w.abs().max(1.0),
                "{scale:e}: row {i}, {g} against {w}"
            );
        }
    }
}
