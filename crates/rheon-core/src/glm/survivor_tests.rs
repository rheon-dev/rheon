//! Tests for mutants of `glm/risk.rs`, `glm/refit.rs` and `glm/adaptive.rs`
//! that the module's other tests did not tell from the code.

use super::prox_tests::lcg;
use super::risk_tests::{Rule, spec, stream};
use super::tests::cfg_of;
use super::*;

/// A spec writes `se_gate` only where it is not the default, log-odds, and
/// reads it back as written.
#[test]
fn only_the_probability_gate_is_written_in_a_spec() {
    let spec = |se_gate| GlmCfg {
        se_gate,
        ..cfg_of(GlmFamily::Binomial, 1, 0)
    };
    for gate in [GlmSeGate::LogOdds, GlmSeGate::Probability] {
        let bytes = rmp_serde::to_vec_named(&spec(gate)).unwrap();
        let key = b"se_gate";
        let written = bytes.windows(key.len()).any(|w| w == key);
        assert_eq!(written, gate == GlmSeGate::Probability, "{gate:?}");
        let back: GlmCfg = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.se_gate, gate);
    }
}

/// Under an offset the probability gate judges the row at the log-odds it is
/// served at, `x̃'β + o`: every row's serving is [`Rule`]'s with that `eta`.
#[test]
fn the_probability_gate_reads_the_log_odds_with_the_offset() {
    let mut m = Glm::new(GlmCfg {
        offset: true,
        adaptive_refit: false,
        max_step: 1.0,
        ..spec(GlmSeGate::Probability)
    })
    .unwrap();
    let mut rules = [Rule::default(), Rule::default()];
    let mut seed = 31;
    let (mut added, mut held) = (0, 0);
    for (i, (mut x, y)) in stream(400, 5).into_iter().enumerate() {
        let o = 6.0 * lcg(&mut seed) - 3.0;
        let read: Vec<(Option<f64>, f64)> = (0..2)
            .map(|j| {
                (
                    m.reading_at_ref(j, &x, o),
                    dot_aug(&m.beta[j], &x, true) + o,
                )
            })
            .collect();
        let floor: Vec<bool> = (0..2).map(|j| m.w_target[j] >= 3.0).collect();
        x.push(o);
        let out = m.step(&x, &y, 1.0, 1.0);
        let lam = Decay::Halflife(20.0).factor(1.0);
        for j in 0..2 {
            let (r, eta) = read[j];
            let s = r.map(f64::sqrt);
            let want = floor[j] && s.is_some_and(|s| rules[j].serves(eta, s, 1.0));
            assert_eq!(out.pred[j].is_finite(), want, "row {i}, target {j}");
            added += usize::from(want && s > Some(1.0));
            held += usize::from(!want && s > Some(1.0));
            let add = s.filter(|s| s.is_finite() && *s > 0.0);
            rules[j].learn(lam, add.map(|s| (1.0, eta, s)));
        }
    }
    assert!(added >= 20 && held >= 20, "{added} added, {held} held");
}

/// An infinite reading places the row nowhere, and no limit serves it: not
/// even one so large that the error it allows rounds to `ln 2`, the error of
/// that row's own expected divergence.
#[test]
fn an_infinite_reading_is_served_under_no_limit() {
    let mut m = Glm::new(GlmCfg {
        max_se: 1e17,
        ..spec(GlmSeGate::Probability)
    })
    .unwrap();
    m.risk_sums[..3].copy_from_slice(&[1.0, 0.0, 0.0]);
    let x = [0.0; 3];
    assert!(m.passes(0, &x, 0.0, 1.0));
    assert!(!m.passes(0, &x, 0.0, f64::INFINITY));
}
