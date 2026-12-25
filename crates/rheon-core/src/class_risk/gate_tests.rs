//! Which gate a saved state leaves unwritten.

use super::*;

/// The log-odds gate is the default, and the one a state leaves out; the
/// probability gate is written, or a restored model would read the other.
#[test]
fn only_the_log_odds_gate_is_the_default() {
    assert!(ClassSeGate::LogOdds.is_default());
    assert!(!ClassSeGate::Probability.is_default());
    assert_eq!(ClassSeGate::default(), ClassSeGate::LogOdds);
}
