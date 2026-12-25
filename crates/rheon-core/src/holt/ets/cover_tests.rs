//! What an older state's weights say of the clock its rows covered, and what
//! a young heuristic start is read as.

use super::*;

fn holt(level: f64, trend: f64) -> Holt {
    Holt::new(HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![0.0],
        initial_trend: vec![0.0],
        level_half_life: level,
        trend_half_life: trend,
        ..Default::default()
    })
    .unwrap()
}

/// `h (1 - λ^t)`: what `t` units of rows weigh at half-life `h`, over the
/// weight a clock unit settles at.
fn weighed(t: f64, h: f64) -> f64 {
    h * (1.0 - 0.5_f64.powf(t / h))
}

/// A state whose rows, at the level's half-life, weigh those of the last
/// `stream` units of the stream's, and whose weight over their count at the
/// trend's is that of rows `young` units old.
fn covered(level: f64, trend: f64, stream: f64, young: f64, most: f64) -> f64 {
    let mut m = holt(level, trend);
    m.since[0] = 3.0;
    m.w_level[0] = 7.0;
    let own = 7.0 * 0.5_f64.powf(3.0 / level);
    m.w_sum = own / (1.0 - 0.5_f64.powf(stream / level));
    let ratio = weighed(young, level) / weighed(young, trend);
    m.covered_by_weights(0, 7.0 / ratio, most)
}

/// The rows cover the longer of the two readings, and no more than the
/// stream's clock.
#[test]
fn the_rows_cover_the_longer_of_the_two_readings() {
    let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-9, "{a} {b}");
    for (level, trend) in [(10.0, 40.0), (40.0, 10.0)] {
        // Their own weights say 25 units, the stream's share 12: and the
        // other way round.
        close(covered(level, trend, 12.0, 25.0, 100.0), 25.0);
        close(covered(level, trend, 30.0, 25.0, 100.0), 30.0);
        // Neither past the clock there is.
        assert_eq!(covered(level, trend, 30.0, 25.0, 20.0), 20.0);
        assert_eq!(covered(level, trend, 12.0, 25.0, 20.0), 20.0);
    }
}

/// With a half-life that never forgets, both alike, or rows that missed
/// nothing of the stream, the weights say nothing and the clock is the
/// stream's.
#[test]
fn weights_that_say_nothing_leave_the_streams_clock() {
    let inf = f64::INFINITY;
    for (level, trend) in [(inf, 8.0), (8.0, inf), (8.0, 8.0)] {
        let mut m = holt(level, trend);
        (m.since[0], m.w_level[0], m.w_sum) = (0.0, 5.0, 9.0);
        assert_eq!(m.covered_by_weights(0, 6.0, 50.0), 50.0, "{level} {trend}");
    }
    let mut m = holt(10.0, 40.0);
    (m.since[0], m.w_level[0], m.w_sum) = (0.0, 5.0, 5.0);
    assert_eq!(m.covered_by_weights(0, 6.0, 50.0), 50.0);
}

/// A heuristic start whose level still holds `left` of its starting weight,
/// at a level half-life of 1.
fn young(rows: f64, gain: f64, trend_weight: f64, trend_half_life: f64) -> (bool, [f64; 2]) {
    let mut m = Holt::new(HoltCfg {
        start: HoltStart::Heuristic,
        level_half_life: 1.0,
        trend_half_life,
        ..Default::default()
    })
    .unwrap();
    m.seen = vec![true];
    m.held.clear();
    m.w_level[0] = rows;
    m.gain_w[0] = [gain, trend_weight];
    let read = m.read_young_start(0);
    (read, m.gain_w[0])
}

/// The part of the level's weight that is not its rows', times `1 - λ` of the
/// first step, is what is left of the start: read where it is above rounding
/// and below the whole, and only of rows.
#[test]
fn a_young_start_is_read_only_while_some_of_it_is_left() {
    let kept = |r: (bool, [f64; 2])| !r.0 && r.1[1] == -1.0;
    // What is left is 1, the whole: not young. Just under it, read.
    assert!(kept(young(1.0, 3.0, -1.0, 8.0)));
    assert!(young(1.0, 2.9, -1.0, 8.0).0);
    // What is left is 1e-9 exactly: rounding. Above it, read.
    assert!(kept(young(2e-9, 4e-9, -1.0, 8.0)));
    assert!(young(2e-9, 5e-9, -1.0, 8.0).0);
    // No rows: nothing to weigh.
    assert!(kept(young(0.0, 1.0, -1.0, 8.0)));
}

/// A young start's slope is weighed only where it is marked as counted by
/// rows and the trend forgets.
#[test]
fn a_young_starts_slope_is_read_only_where_marked() {
    let (read, w) = young(1.0, 2.0, -1.0, 8.0);
    // Half is left, so the start stood 1 unit ago and the rows cover none.
    assert!(read && w[0] == 1.0 && w[1] == -f64::MIN_POSITIVE);
    assert!(young(1.0, 2.0, f64::NAN, 8.0).1[1].is_nan());
    assert_eq!(young(1.0, 2.0, -1.0, f64::INFINITY).1[1], -1.0);
}

/// A level no row taught stays unset when the fitted start is weighed.
#[test]
fn a_level_no_row_taught_stays_unset_when_the_start_is_weighed() {
    let mut m = holt(10.0, 8.0);
    (m.w_level[0], m.w_trend[0], m.gain_w[0]) = (0.0, 0.0, [f64::NAN, f64::NAN]);
    m.weigh_start(0, 10.0, &[]);
    assert!(m.gain_w[0][0].is_nan() && m.w_trend[0] == 0.0);
    (m.w_level[0], m.gain_w[0]) = (3.0, [f64::NAN, 50.0]);
    m.weigh_start(0, 10.0, &[]);
    assert_eq!((m.gain_w[0], m.w_trend[0]), ([3.0, 10.0], 1.0));
}
