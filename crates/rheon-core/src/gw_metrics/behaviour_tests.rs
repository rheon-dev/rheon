//! The Giacomini-White kernel against its definition: the bytes its state is
//! said to hold, its refusals, and what a runner reports.

use super::*;

/// The state is `(lags + 1) q² + q lags + q + ring + 3` words of 8 bytes, and
/// `q` more where `lags > 0`, for the first scores summed by their weights. The
/// ring is `instrument_lags + horizon − 1` differentials, none without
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
        let heads = if lags > 0 { q } else { 0 };
        let words = (lags + 1) * q * q + q * lags + q + heads + ring + 3;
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

/// Without instrument lags no differential is held back: every row is counted
/// from the first, whatever the horizon.
#[test]
fn without_instrument_lags_every_row_counts() {
    for horizon in [1, 3] {
        let mut runner = GwRunner::new(0, 2, 0, horizon, 1.0).unwrap();
        for t in 0..5 {
            runner.step_group(0, f64::from(t) + 0.5, &[]);
        }
        assert_eq!(runner.summary(1), [(0, 5, None)], "horizon {horizon}");
    }
    // With one instrument lag at horizon 3 the first three rows wait.
    let mut runner = GwRunner::new(0, 2, 1, 3, 1.0).unwrap();
    for t in 0..5 {
        runner.step_group(0, f64::from(t) + 0.5, &[]);
    }
    assert_eq!(runner.summary(1), [(0, 2, None)]);
}

/// The statistic of a long decayed stream is finite: every sum decays, so none
/// grows past the doubles.
#[test]
fn a_long_decayed_stream_keeps_a_finite_statistic() {
    let mut runner = GwRunner::new(0, 0, 0, 1, 0.9).unwrap();
    let mut last = None;
    for t in 0..20_000u32 {
        let d = f64::from(t % 7) - 2.0;
        last = runner.step_and_stat(0, d, &[], 1);
    }
    let stat = last.expect("live");
    assert!(stat.is_finite() && stat >= 0.0, "{stat}");
}

/// A statistic past the doubles is withheld, never reported as infinite. No
/// stream of ordinary rows reaches it, so the sums are set by hand: a mean of
/// 1e9 against a second moment of 1e-301.
#[test]
fn a_statistic_past_the_doubles_is_withheld() {
    let mut state = GwState::new(1, 0, 0, 1, 1.0).unwrap();
    let mut work = GwWork::new(1, 0, 1.0);
    state.w = 10.0;
    state.q_sum = 10.0;
    state.q4_sum = 10.0;

    state.zs[0] = 10.0;
    state.gam[0] = 100.0;
    let stat = state
        .stat_with(1, &mut work)
        .expect("a finite one is given");
    assert!((stat - 1.0).abs() < 1e-12, "{stat}");

    state.zs[0] = 1e10;
    state.gam[0] = 1e-300;
    assert_eq!(state.stat_with(1, &mut work), None);
}

/// The instrument vector has `1 + instrument_lags + n_exog` entries.
#[test]
fn a_runner_gives_the_length_of_its_instrument_vector() {
    for (n_exog, il) in [(0, 0), (2, 0), (0, 2), (3, 3)] {
        let runner = GwRunner::new(n_exog, 0, il, 1, 1.0).unwrap();
        assert_eq!(runner.q(), 1 + il + n_exog, "{n_exog} {il}");
    }
}
