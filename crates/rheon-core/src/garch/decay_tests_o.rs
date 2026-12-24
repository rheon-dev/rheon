//! The decayed start's state rules (the survivors of a mutation sweep,
//! 2026-12-24).

use super::super::fit::OMEGA_FLOOR_FRAC;
use super::super::series::Series;
use super::super::*;
use super::{FORWARD_CEILING, tri};

fn cfg(vol: GarchVol) -> GarchCfg {
    GarchCfg {
        n_targets: 1,
        vol,
        dist: GarchDist::Normal,
        truncation: None,
        variance_targeting: false,
        warm_rows: 500,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: Decay::Halflife(100.0),
    }
}

/// Before the start, a forward scale other than 1 belongs to a buffer that
/// holds rows, lies from 1/2 to under the ceiling, and no decayed sum runs.
#[test]
fn a_forward_scale_is_that_of_a_buffer_holding_rows() {
    let c = cfg(GarchVol::Garch);
    let shaped = |rows: usize, forward: f64, w2_sum: f64| {
        let mut s = Series::new(&c);
        s.buffer = vec![[0.1, 1.0]; rows];
        s.forward = forward;
        s.w2_sum = w2_sum;
        s.decay_shape(&c)
    };
    assert!(shaped(0, 1.0, 0.0) && shaped(2, 0.75, 0.0) && shaped(2, 0.5, 0.0));
    assert!(!shaped(0, 0.75, 0.0), "no rows, no scale");
    assert!(!shaped(2, 1.0, 1.0), "a decayed sum before the start");
    assert!(!shaped(2, 0.25, 0.0), "under the scale a scaling leaves");
    assert!(!shaped(2, FORWARD_CEILING, 0.0), "at the ceiling");
}

/// A decay that takes the forward scale to its ceiling scales the buffer
/// back, and the replay's sums are taken back by the scale.
#[test]
fn the_forward_scale_is_taken_back_at_the_ceiling_and_after_the_replay() {
    let c = cfg(GarchVol::Egarch);
    let mut s = Series::new(&c);
    s.buffer = vec![[0.3, FORWARD_CEILING]];
    s.forward = FORWARD_CEILING / 2.0;
    s.decay_by(&c, 0.5);
    assert_eq!((s.forward, s.buffer[0][1]), (1.0, 1.0));
    s.forward = 4.0;
    s.w_sum = 8.0;
    s.w2_sum = 16.0;
    s.zbins[0] = 3.0;
    s.unscale_forward();
    assert_eq!(
        (s.w_sum, s.w2_sum, s.zbins[0], s.forward),
        (2.0, 1.0, 0.75, 1.0)
    );
}

/// The return to the start reads the free parameters' rows at the row's own
/// weight.
#[test]
fn a_series_restarts_under_n_free_rows_of_the_rows_weight() {
    let c = cfg(GarchVol::Garch);
    let mut s = Series::new(&c);
    s.started = true;
    s.w_sum = 7.0;
    assert!(s.restarts(&c, 0.5, 2.0));
}

/// An information that is not finite localizes nothing, though every other
/// parameter's standard error is small.
#[test]
fn an_information_that_is_not_finite_is_not_localized() {
    let c = cfg(GarchVol::Garch);
    let mut s = Series::new(&c);
    s.started = true;
    s.theta = vec![0.1, 0.1, 0.8];
    // the long-run constant at its floor, so its own error is not read
    s.mean_e2 = 1e12;
    s.mean_z4 = 3.0;
    s.w_sum = 1e6;
    s.w2_sum = 1e6;
    for i in 0..3 {
        s.h[tri(i, i)] = 1e6;
    }
    assert!(s.localized(&c));
    s.h[tri(0, 0)] = f64::INFINITY;
    assert!(!s.localized(&c));
}

/// A started series whose errors are all small, as above, at the information
/// `h` on each coordinate.
fn localizing(c: &GarchCfg, theta: [f64; 3], h: f64) -> Series {
    let mut s = Series::new(c);
    s.started = true;
    s.theta = theta.to_vec();
    s.mean_e2 = 1e12;
    s.mean_z4 = 3.0;
    s.w_sum = 1e6;
    s.w2_sum = 1e6;
    for i in 0..3 {
        s.h[tri(i, i)] = h;
    }
    s
}

/// A heavier tail of the standardized residuals widens every standard error.
#[test]
fn a_heavy_tail_widens_the_standard_errors() {
    let c = cfg(GarchVol::Garch);
    // each error is 0.1 at a normal tail and twice that at `E[z⁴] = 9`
    let mut s = localizing(&c, [0.1, 0.3, 0.3], 1e-4);
    assert!(s.localized(&c));
    s.mean_z4 = 9.0;
    assert!(!s.localized(&c));
}

/// A fit on the mean reversion's margin is localized without the error of its
/// mean reversion.
#[test]
fn a_fit_on_the_margin_reads_no_error_of_its_mean_reversion() {
    let c = cfg(GarchVol::Garch);
    assert!(localizing(&c, [0.1, 0.1, 0.8999], 10.0).localized(&c));
    assert!(!localizing(&c, [0.1, 0.1, 0.89985], 10.0).localized(&c));
}

/// A standard error that underflows to 0 is no evidence.
#[test]
fn a_standard_error_that_underflows_is_not_localized() {
    let c = cfg(GarchVol::Garch);
    let mut s = localizing(&c, [0.1, 0.1, 0.8], 1e308);
    s.w_sum = 1e300;
    s.w2_sum = 1e300;
    assert!(!s.localized(&c));
}

/// A started series of process `vol` whose parameters have the standard
/// errors `se`, at 10⁶ rows of weight and a normal tail.
fn with_errors(c: &GarchCfg, theta: [f64; 4], se: &[f64]) -> Series {
    let mut s = Series::new(c);
    s.started = true;
    s.theta = theta[..c.vol.k()].to_vec();
    s.mean_e2 = 1.0;
    s.mean_z4 = 3.0;
    s.w_sum = 1e6;
    s.w2_sum = 1e6;
    for (i, e) in se.iter().enumerate() {
        s.h[tri(i, i)] = 1.0 / (e * e * 1e6);
    }
    s
}

/// Each process's dynamics are localized when their own errors are under the
/// cut, and read nothing of the long-run constant where the process has no
/// floor for it.
#[test]
fn each_process_reads_its_own_dynamics_errors() {
    let small = [1e-3; 4];
    for (vol, theta) in [
        (GarchVol::Gjr, [0.1, 0.1, 0.1, 0.6]),
        (GarchVol::Egarch, [-0.1, 0.1, 0.05, 0.6]),
        (GarchVol::Figarch, [0.1, 0.2, 0.4, 0.3]),
    ] {
        let c = cfg(vol);
        assert!(with_errors(&c, theta, &small).localized(&c), "{vol:?}");
    }
    // EGARCH's asymmetry is held to twice the cut, as half its error
    let c = cfg(GarchVol::Egarch);
    let theta = [-0.1, 0.1, 0.05, 0.6];
    assert!(with_errors(&c, theta, &[1e-3, 1e-3, 0.2, 1e-3]).localized(&c));
    for se in [
        [1e-3, 0.2, 1e-3, 1e-3],
        [1e-3, 1e-3, 0.4, 1e-3],
        [1e-3, 1e-3, 1e-3, 0.2],
    ] {
        assert!(!with_errors(&c, theta, &se).localized(&c), "{se:?}");
    }
    // GARCH's `α` and `β`, each
    let c = cfg(GarchVol::Garch);
    // the other cuts met, so the dynamics' own is what refuses
    for (theta, se) in [
        ([0.1, 0.5, 0.2, 0.0], [1e-3, 0.2, 1e-3]),
        ([0.1, 0.1, 0.4, 0.0], [1e-3, 1e-3, 0.2]),
    ] {
        assert!(!with_errors(&c, theta, &se).localized(&c), "{se:?}");
    }
    // a GJR asymmetry below 0 leaves a feedback above it
    let c = cfg(GarchVol::Gjr);
    assert!(with_errors(&c, [0.1, 0.2, -0.1, 0.6], &small).localized(&c));
    // no shock feedback: EGARCH's `α` at 0 is not localized, but a model
    // with inputs, whose variance moves without one, is
    let c = cfg(GarchVol::Egarch);
    assert!(!with_errors(&c, [-0.1, 0.0, 0.05, 0.6], &small).localized(&c));
    let c = GarchCfg {
        n_inputs: 1,
        ..cfg(GarchVol::Garch)
    };
    let mut s = Series::new(&c);
    s.started = true;
    s.theta = vec![0.1, 0.0, 0.8, 0.1];
    (s.mean_z4, s.w_sum, s.w2_sum) = (3.0, 1e6, 1e6);
    for i in 0..4 {
        s.h[tri(i, i)] = 1.0;
    }
    assert!(s.localized(&c));
    let c = cfg(GarchVol::Figarch);
    let se = [1e-3, 1e-3, 0.2, 1e-3];
    assert!(!with_errors(&c, [0.1, 0.2, 0.4, 0.3], &se).localized(&c));
}

/// The long-run constant is localized at its floor, `10⁻⁶` of the residuals'
/// mean square, whatever its error, and above it only by its error; at 0 it
/// is not.
#[test]
fn the_long_run_constant_is_read_from_its_floor_up() {
    let c = cfg(GarchVol::Garch);
    let se = [1.0, 1e-3, 1e-3];
    let at = |om: f64, mean_e2: f64| {
        let mut s = with_errors(&c, [om, 0.1, 0.8, 0.0], &se);
        s.mean_e2 = mean_e2;
        s.localized(&c)
    };
    let floor = OMEGA_FLOOR_FRAC * 1e5;
    let near = [0.5, 1e-3, 1e-3];
    let s = with_errors(&c, [0.1, 0.1, 0.8, 0.0], &near);
    assert!(
        !s.localized(&c),
        "an error of 0.5 against a constant of 0.1"
    );
    assert!(at(floor, 1e5), "on the floor");
    assert!(!at(0.1, 1.0), "above the floor, its error too wide");
    assert!(!at(0.0, 1e5), "no constant");
}

/// Under variance targeting the information is that of `α` and `β` alone:
/// each is held to its cut, `α` to the feedback's too, and the mean
/// reversion `1 − α − β` to its own unless it is on the margin.
#[test]
fn a_targeted_fit_is_held_to_each_of_its_cuts() {
    let c = GarchCfg {
        variance_targeting: true,
        ..cfg(GarchVol::Garch)
    };
    let at = |a: f64, b: f64, se_a: f64, se_b: f64| {
        with_errors(&c, [0.1, a, b, 0.0], &[se_a, se_b]).localized(&c)
    };
    assert!(at(0.3, 0.6, 0.05, 0.05));
    assert!(!at(0.3, 0.6, 0.07, 0.07), "the sum's error, 0.099");
    assert!(!at(0.6, 0.1, 0.16, 0.01), "α's error past its cut");
    assert!(!at(0.3, 0.2, 0.01, 0.2), "β's error past its cut");
    assert!(
        !at(0.1, 0.2, 0.05, 0.01),
        "α's error past the feedback's cut"
    );
    assert!(!at(0.0, 0.5, 1e-3, 1e-3), "no shock feedback");
    assert!(!at(0.5, 0.5, 1e-3, 1e-3), "no mean reversion");
    assert!(at(0.3, 0.6999, 0.05, 0.05), "on the margin");
}

/// A t's `ν` is held to the cut as its tail index `2/ν`'s error,
/// `2(ν − 2)/ν²` times the error of `ln(ν − 2)`, and a skewed t's `λ` to
/// twice the cut.
#[test]
fn the_shape_is_held_to_its_cuts() {
    // at `ν = 6` the factor is 2/9: the cut falls at an error of 0.68
    for (dist, errors, localized) in [
        (GarchDist::T, &[0.5][..], true),
        (GarchDist::T, &[0.8], false),
        (GarchDist::Skewt, &[0.5, 0.2], true),
        (GarchDist::Skewt, &[0.8, 0.2], false),
        (GarchDist::Skewt, &[1e-3, 0.5], false),
    ] {
        let c = GarchCfg {
            dist,
            ..cfg(GarchVol::Garch)
        };
        let mut s = Series::new(&c);
        s.started = true;
        s.theta = vec![0.1, 0.1, 0.8, 6.0, 0.1][..c.n_params()].to_vec();
        (s.mean_e2, s.mean_z4, s.w_sum, s.w2_sum) = (1.0, 3.0, 1e6, 1e6);
        let se = [1e-3, 1e-3, 1e-3].iter().chain(errors);
        for (i, e) in se.enumerate() {
            s.h[tri(i, i)] = 1.0 / (e * e * 1e6);
        }
        assert_eq!(s.localized(&c), localized, "{dist:?} {errors:?}");
    }
}

/// GJR's feedback is `α + γ/2` and its mean reversion `1 − α − γ/2 − β`: each
/// sets the cut of its own error.
#[test]
fn a_gjr_fit_reads_its_feedback_and_its_mean_reversion() {
    let c = cfg(GarchVol::Gjr);
    // the feedback's error, 0.1, past 0.43 of its 0.15
    let s = with_errors(&c, [0.1, 0.1, 0.1, 0.6], &[1e-3, 0.1, 1e-3, 1e-3]);
    assert!(!s.localized(&c));
    // the mean reversion's error past twice its 0.001
    let s = with_errors(&c, [0.1, 0.1, 0.1, 0.849], &[1e-3, 1e-2, 1e-2, 1e-2]);
    assert!(!s.localized(&c));
}

/// A fit with no mean reversion is not localized, though it is on the margin's
/// side of the cut.
#[test]
fn a_fit_without_mean_reversion_is_not_localized() {
    let c = cfg(GarchVol::Garch);
    let s = with_errors(&c, [0.1, 0.5, 0.5, 0.0], &[1e-3; 3]);
    assert!(!s.localized(&c));
}
