//! What a refused cap says.

use super::*;

/// The refusal names the kind, the cap given and the least bytes the state
/// needs.
#[test]
fn a_refused_cap_is_named_with_the_bytes_it_needs() {
    let words = cap_refusal("forest", 12, 345);
    assert!(
        words.starts_with("forest: max_state_bytes of 12 is below the 345 bytes"),
        "{words}"
    );
    assert!(words.contains("at least 345"), "{words}");
}
