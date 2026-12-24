//! The Giacomini-White kernel against its definition: the bytes its state is
//! said to hold, its refusals, and what a runner reports.

use super::*;

/// The state is `(lags + 1) q² + q lags + q + ring + 3` words of 8 bytes, the
/// ring `instrument_lags + horizon − 1` differentials, none without
/// instrument lags; the default cap is 256 KiB.
#[test]
fn the_state_bytes_are_the_words_the_state_holds() {
    for (q, lags, il, horizon) in [
        (1, 0, 0, 1),
        (1, 0, 0, 5),
        (2, 3, 1, 1),
        (4, 2, 2, 3),
        (7, 10, 4, 2),
    ] {
        let ring = if il > 0 { il + horizon - 1 } else { 0 };
        let words = (lags + 1) * q * q + q * lags + q + ring + 3;
        assert_eq!(
            gw_checked_state_bytes(q, lags, il, horizon),
            Some(8 * words as u64),
            "{q} {lags} {il} {horizon}"
        );
        assert_eq!(gw_state_bytes(q, lags, il, horizon), 8 * words);
    }
    assert_eq!(gw_checked_state_bytes(usize::MAX, 1, 0, 1), None);
    assert_eq!(gw_state_bytes(usize::MAX, 1, 0, 1), usize::MAX);
    assert_eq!(GW_CAP_BYTES, 262_144);
}
