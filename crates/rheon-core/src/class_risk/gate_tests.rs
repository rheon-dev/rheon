//! Which gate a saved state leaves unwritten.

use super::*;

/// The link gate is the default, and the one a state leaves out; the
/// probability gate is written, or a restored model would read the other.
#[test]
fn only_the_link_gate_is_the_default() {
    assert!(ClassSeGate::Link.is_default());
    assert!(!ClassSeGate::Probability.is_default());
    assert_eq!(ClassSeGate::default(), ClassSeGate::Link);
}
