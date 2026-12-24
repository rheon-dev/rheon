//! Tests for mutants of `glm/risk.rs`, `glm/refit.rs` and `glm/adaptive.rs`
//! that the module's other tests did not tell from the code.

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
