//! The bytes of a state with no instrument lags.

use super::*;

/// The differentials' ring is kept for the instrument's lags alone: with
/// none, the horizon adds no bytes, and with one it adds a word a step.
#[test]
fn a_state_with_no_instrument_lags_holds_no_differential_ring() {
    let at = |instrument_lags, horizon| {
        gw_checked_state_bytes(2, 1, instrument_lags, horizon).unwrap()
    };
    assert_eq!(at(0, 7), at(0, 1));
    assert_eq!(at(1, 7), at(1, 1) + 6 * 8);
}
