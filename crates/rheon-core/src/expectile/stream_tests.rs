//! A stream's rows one by one: two targets over one window, a target a row
//! lacks, the stamps a caller hands over rows that teach nothing, when a
//! cadence solves and how often a window is fitted.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::{OnlineModel, Stamp};

/// Two targets over one window of rows are two models of one target each.
#[test]
fn a_windows_two_targets_are_two_models_of_one() {
    let windowed = |m: usize| ExpectileCfg {
        n_targets: m,
        window_rows: Some(30),
        ..cfg_of(2, 0.7)
    };
    let mut both = Expectile::new(windowed(2)).unwrap();
    let mut one = [0, 1].map(|_| Expectile::new(windowed(1)).unwrap());
    let other = stream_of(2, 100, 9);
    for (i, ((x, y), (_, z))) in stream_of(2, 100, 4).iter().zip(&other).enumerate() {
        // Each target is missing now and then, at rows of its own.
        let ys = [(i % 4 != 1).then_some(*y), (i % 3 != 2).then_some(*z)];
        let got = both.step(x, &ys, 1.0, 1.0).pred;
        for (j, (m, t)) in one.iter_mut().zip(ys).enumerate() {
            let want = m.step(x, &[t], 1.0, 1.0).pred[0];
            assert_eq!(got[j].to_bits(), want.to_bits(), "row {i}, target {j}");
        }
    }
}

/// A target a row lacks ages with the clock as one whose model never saw the
/// row, its clock stepping over it: the penalty is the same share of the
/// same weight.
#[test]
fn a_target_a_row_lacks_is_aged_as_if_the_clock_passed_it() {
    let c = |m: usize| ExpectileCfg {
        n_targets: m,
        ridge: 0.5,
        decay: Decay::Halflife(20.0),
        ..cfg_of(2, 0.7)
    };
    let mut both = Expectile::new(c(2)).unwrap();
    let mut alone = Expectile::new(c(1)).unwrap();
    let mut gap = 0.0;
    let mut read = 0;
    for (i, (x, y)) in stream_of(2, 120, 6).iter().enumerate() {
        let present = i % 3 != 1;
        let got = both
            .step(x, &[Some(*y), present.then_some(*y)], 1.0, 1.0)
            .pred;
        gap += 1.0;
        if present {
            let want = alone.step(x, &[Some(*y)], gap, 1.0).pred[0];
            gap = 0.0;
            if i > 20 {
                assert!((got[1] - want).abs() < 1e-9, "row {i}: {} {want}", got[1]);
                read += 1;
            }
        }
    }
    assert!(read > 50);
}

/// A row after rows of weight 0 decays by the span of the stamps the caller
/// hands, from the last row that counted, not by the steps summed.
#[test]
fn a_row_after_rows_that_teach_nothing_decays_by_the_stamps_span() {
    let c = ExpectileCfg {
        decay: Decay::Halflife(10.0),
        ..cfg_of(1, 0.7)
    };
    let mut m = Expectile::new(c).unwrap();
    // The steps are capped at 2; the stamps are 0, 5 and 10.
    for (stamp, d_clock, weight) in [(0.0, 0.0, 1.0), (5.0, 2.0, 0.0), (10.0, 2.0, 1.0)] {
        m.stamp_next(Stamp::from(stamp));
        m.step(&[1.0], &[Some(1.0)], d_clock, weight);
    }
    assert!((m.n_eff() - 1.5).abs() < 1e-12, "{}", m.n_eff());
}

/// A window of rows is fitted once a row.
#[test]
fn a_window_of_rows_is_fitted_once_a_row() {
    for c in [
        ExpectileCfg {
            window_rows: Some(20),
            ..cfg_of(1, 0.7)
        },
        ExpectileCfg {
            window_clock: Some(20.0),
            ..cfg_of(1, 0.7)
        },
    ] {
        let clocked = c.window_clock.is_some();
        let mut m = Expectile::new(c).unwrap();
        for (i, (x, y)) in stream_of(1, 15, 2).iter().enumerate() {
            if clocked {
                m.stamp_next(Stamp::from(i as f64));
            }
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert_eq!(m.work.window_refits, 15, "clocked {clocked}");
    }
}

/// The first period of a cadence solves once the weight learned since the
/// last solve is [`crate::DEFAULT_SOLVE_SHARE`] of the weight held.
#[test]
fn a_cadences_first_period_solves_at_a_share_of_the_weight_held() {
    let c = ExpectileCfg {
        window_rows: Some(1000),
        solve_every: Some(1e6),
        ..cfg_of(1, 0.7)
    };
    let mut m = Expectile::new(c).unwrap();
    m.set_first_period_by_share(true);
    let (mut since, mut want) = (0u32, 0u64);
    for (i, (x, y)) in stream_of(1, 400, 2).iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        since += 1;
        if f64::from(since) >= crate::DEFAULT_SOLVE_SHARE * (i + 1) as f64 {
            since = 0;
            want += 1;
        }
    }
    assert!(want < 300, "{want}");
    assert_eq!(m.work.window_refits, want);
}

/// Features in other units give the same window fit under a standardized
/// ridge.
#[test]
fn a_windows_standardized_ridge_does_not_depend_on_the_features_units() {
    let c = ExpectileCfg {
        window_rows: Some(40),
        ridge: 0.5,
        ..cfg_of(2, 0.7)
    };
    let mut a = Expectile::new(c.clone()).unwrap();
    let mut b = Expectile::new(c).unwrap();
    for (i, (x, y)) in stream_of(2, 80, 8).iter().enumerate() {
        let scaled = [x[0] * 1000.0, x[1] / 1000.0];
        let pa = a.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let pb = b.step(&scaled, &[Some(*y)], 1.0, 1.0).pred[0];
        if i > 10 {
            assert!((pa - pb).abs() < 1e-9, "row {i}: {pa} {pb}");
        }
    }
}

/// A state stopped at the cap is taken from a model whose buffers a span or a
/// clock window holds.
#[test]
fn a_state_stopped_at_the_cap_loads_under_a_span_or_a_clock_window() {
    for c in [
        ExpectileCfg {
            refit_clock: Some(50.0),
            ..cfg_of(1, 0.7)
        },
        ExpectileCfg {
            window_clock: Some(50.0),
            ..cfg_of(1, 0.7)
        },
    ] {
        let mut m = Expectile::new(c).unwrap();
        for (i, (x, y)) in stream_of(1, 5, 12).iter().enumerate() {
            m.stamp_next(Stamp::from(i as f64));
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        m.over = Some(1);
        assert!(Expectile::restore(&m.state()).is_ok(), "{:?}", m.cfg);
    }
}
