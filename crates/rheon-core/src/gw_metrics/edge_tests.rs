//! What the whole-sample statistic keeps and refuses at the edges: no sums
//! over the ends of the sample without lags, and none of a statistic where
//! two instruments are one to rounding.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// The first scores are summed for the centred products at positive lags, one
/// word an instrument, and not at all at none.
#[test]
fn a_state_with_no_lags_keeps_no_edge_sums() {
    assert_eq!(GwState::new(3, 0, 1, 1, 1.0).unwrap().heads.len(), 0);
    assert_eq!(GwState::new(3, 2, 1, 1, 1.0).unwrap().heads.len(), 3);
}

/// An instrument that is a multiple of another, to rounding, leaves the
/// centred `Ω` singular: the whole-sample statistic is withheld, however the
/// rounding falls, not read from a pivot of rounding noise.
#[test]
fn collinear_instruments_have_no_whole_sample_statistic() {
    for seed in 0..40u64 {
        for c in [0.3, 3.0, 7.0] {
            let mut s = 101 + seed;
            let mut runner = GwRunner::new(2, 3, 0, 1, 1.0).unwrap();
            for _ in 0..200 {
                let d = 0.25 + lcg(&mut s);
                let x = lcg(&mut s);
                runner.step_group(0, d, &[x, c * x]);
            }
            let got = runner.summary(5)[0].2;
            assert_eq!(got, None, "seed {seed}, c {c}");
        }
    }
}
