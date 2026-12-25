//! What a restored fixed form's per-target weights must be.

use super::uneven_tests::fixed;
use super::*;

/// The level's weight is above 0 or not yet set (NaN), and the trend's is
/// never 0; anything else is not a state this form reaches.
#[test]
fn a_restored_weight_is_positive_or_unset_and_the_trends_is_not_zero() {
    for cfg in fixed(10.0) {
        let mut m = Holt::new(cfg).unwrap();
        for i in 0..20 {
            m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
        }
        assert!(m.fixed_shape_ok());
        for (w, ok) in [
            ([f64::NAN, 1.0], true),
            ([2.0, -1.0], true),
            ([0.0, 1.0], false),
            ([-1.0, 1.0], false),
            ([2.0, 0.0], false),
            ([f64::NAN, 0.0], false),
        ] {
            let mut t = m.clone();
            t.gain_w[0] = w;
            assert_eq!(t.fixed_shape_ok(), ok, "{w:?}");
        }
    }
}

fn two_warm(trend_half_life: f64) -> Holt {
    Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life,
        n_targets: 2,
        ..Default::default()
    })
    .unwrap()
}

/// Marking a warm state's weights as counted by rows negates each one above
/// 0 and leaves a 0 as it is, sign and all.
#[test]
fn marking_slopes_by_rows_leaves_a_weight_of_0_alone() {
    let mut m = two_warm(8.0);
    m.w_trend = vec![0.0, 3.0];
    m.mark_slopes_by_rows();
    assert!(m.w_trend[0] == 0.0 && m.w_trend[0].is_sign_positive());
    assert_eq!(m.w_trend[1], -3.0);
}

/// The clock put behind a loaded slope, from a line fit of mean age 10: 20
/// units of steps of 1, each counted decayed by its age, or all 20 where the
/// trend never forgets.
#[test]
fn a_loaded_slopes_clock_is_the_steps_the_fit_covered() {
    let mut m = two_warm(8.0);
    m.fit_age = vec![10.0, 10.0];
    m.w_trend = vec![-5.0, -5.0];
    m.put_slopes_on_the_clock(0, 1.0);
    let want: f64 = (0..20).map(|i| 0.5_f64.powf(f64::from(i) / 8.0)).sum();
    assert!((m.w_trend[0] - want).abs() < 1e-12, "{}", m.w_trend[0]);
    // With no line fit, a trend that forgets still counts the whole series of
    // steps: `1 / (1 - λ)` of them.
    let mut m = two_warm(8.0);
    m.fit_age.clear();
    m.w_trend = vec![-5.0, -5.0];
    m.put_slopes_on_the_clock(0, 1.0);
    let want = 1.0 / (1.0 - 0.5_f64.powf(1.0 / 8.0));
    assert!(
        (m.w_trend[0] / want - 1.0).abs() < 1e-12,
        "{}",
        m.w_trend[0]
    );
    let mut m = two_warm(f64::INFINITY);
    m.fit_age = vec![10.0, 10.0];
    m.put_slopes_on_the_clock(1, 1.0);
    assert_eq!(m.w_trend[1], 20.0);
}

/// Where `λ_b·V·b` is past the floats, the trend is still the mean of the
/// carried trend, weighing `λ_b·V`, and the level's move over the clock `s`
/// it was measured over.
#[test]
fn a_trend_past_the_floats_is_still_the_weighted_mean() {
    let mut m = Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life: 8.0,
        ..Default::default()
    })
    .unwrap();
    for i in 0..5 {
        m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
    }
    m.fit_weight.clear();
    m.fit_age.clear();
    m.fit_spread.clear();
    let (b, v, s) = (5e307, 10.0, 2.0);
    (m.trend[0], m.w_trend[0]) = (b, v);
    let before = m.level[0];
    m.step(&[], &[Some(0.0)], s, 1.0);
    let held = 0.5_f64.powf(s / 8.0) * v;
    let moved = m.level[0] - before;
    // Everything scaled by 2^-100, where nothing overflows.
    let small = libm::ldexp(1.0, -100);
    let want = (held * (b * small) + moved * small) / (held + s) / small;
    assert!((m.trend[0] / want - 1.0).abs() < 1e-12, "{}", m.trend[0]);
    assert!((m.w_trend[0] - (held + s)).abs() < 1e-12);
}

/// A known start of one target, its level half-life 10 and trend's 8.
fn known() -> Holt {
    Holt::new(HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![0.0],
        initial_trend: vec![0.0],
        level_half_life: 10.0,
        trend_half_life: 8.0,
        ..Default::default()
    })
    .unwrap()
}

/// An older state's level weight is cut to what its rows can fill of a
/// settled span over the clock since the start, `1 - λ^T`, only past
/// rounding.
#[test]
fn an_older_level_weight_is_cut_past_rounding_only() {
    let read = |rows: f64, held: f64| {
        let mut m = known();
        (m.clock, m.since[0]) = (100.0, 3.0);
        (m.w_level[0], m.gain_w[0]) = (rows, [held, 1.0]);
        m.read_level_weights();
        (m.gain_w[0][0], m.w_trend[0])
    };
    // `T` is the first step, 1, and the clock from it to the last row.
    let filled = 1.0 - 0.5_f64.powf(98.0 / 10.0);
    let (w, u) = read(5.0, 1e6);
    assert!((w - 5.0 / filled).abs() < 1e-12 && (u - filled).abs() < 1e-12);
    // A weight within rounding of the settled one keeps its bits.
    let held = f64::from_bits((5.0 / filled).to_bits() + 1);
    assert_eq!(read(5.0, held).0.to_bits(), held.to_bits());
    // No rows fill no share, and leave the weight unset.
    let (w, u) = read(0.0, f64::NAN);
    assert!(w.is_nan() && u == 0.0);
    // A weight so small the share overflows is read as no share.
    let (w, u) = read(10.0, 1e-320);
    assert_eq!((w, u), (1e-320, 0.0));
}

/// Under a heuristic start, a state of no rows keeps its weight.
#[test]
fn an_older_heuristic_weight_of_no_rows_is_kept() {
    let mut m = Holt::new(HoltCfg {
        start: HoltStart::Heuristic,
        initial_level: vec![],
        initial_trend: vec![],
        ..known().cfg.clone()
    })
    .unwrap();
    m.seen = vec![true];
    m.held.clear();
    (m.w_level[0], m.gain_w[0]) = (0.0, [2.0, 1.0]);
    m.read_level_weights();
    assert_eq!((m.gain_w[0][0], m.w_trend[0]), (2.0, 0.0));
}

/// A loaded known start's slope is the rows' share `n / V` of a settled
/// clock, and they cover the clock `t` from the first of them, `λ^t = λ^T
/// (V - n) / (V - n - λ^T)`, `T` the clock since the start.
#[test]
fn a_loaded_known_slopes_cover_is_read_from_what_is_left_of_the_start() {
    let mut m = known();
    (m.clock, m.since[0]) = (24.0, 4.0);
    (m.w_trend[0], m.gain_w[0][1]) = (3.0, 3.3);
    m.read_known_slope(0);
    assert!((m.gain_w[0][1] + 3.0 / 3.3).abs() < 1e-12);
    let left: f64 = 3.3 - 3.0;
    let since_start = 0.5_f64.powf(21.0 / 8.0);
    let from_first = since_start * left / (left - since_start);
    let want = 1.0 - from_first;
    assert!((m.w_trend[0] - want).abs() < 1e-12, "{}", m.w_trend[0]);
}

/// A row a step too short for `φ_s` to be a normal double, at a damping
/// half-life of 1e20, still moves the trend by the move of the level over
/// the clock already gathered: `units` is its limit there.
#[test]
fn a_damped_trend_moves_at_a_step_below_the_doubles() {
    let mut m = Holt::new(HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![0.0],
        initial_trend: vec![0.0],
        damping_half_life: 1e20,
        level_half_life: 10.0,
        trend_half_life: 8.0,
        ..Default::default()
    })
    .unwrap();
    for i in 0..10 {
        m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
    }
    // A step of 1e-200 is as good as none too, and takes the ordinary branch.
    let mut ordinary = m.clone();
    ordinary.step(&[], &[Some(100.0)], 1e-200, 1.0);
    let before = m.trend[0];
    m.step(&[], &[Some(100.0)], 1e-310, 1.0);
    assert!(m.trend[0] > before + 0.1, "{} {before}", m.trend[0]);
    let ratio = m.trend[0] / ordinary.trend[0];
    assert!((ratio - 1.0).abs() < 1e-12, "{ratio}");
}
