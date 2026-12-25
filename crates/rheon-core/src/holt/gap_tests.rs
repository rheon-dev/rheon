//! A slope read over a long step: it tells most of the slope now at a length
//! the model gives, at most `√3` settled clocks, `√3·half-life/ln 2`, and
//! counts for no more than that however long the step is.

use super::uneven_tests::{Draw, fixed, warm};
use super::*;

const HALF_LIFE: f64 = 20.0;

/// The longest clock one slope counts, at the trend half-life `h`.
fn most(h: f64) -> f64 {
    3f64.sqrt() * h / std::f64::consts::LN_2
}

/// Every start a trend is learned under, by name.
fn starts() -> [(&'static str, HoltCfg); 4] {
    let [damped, heuristic, known] = fixed(HALF_LIFE);
    [
        ("warm", warm(HALF_LIFE)),
        ("known", known),
        ("damped", damped),
        ("heuristic", heuristic),
    ]
}

/// The clock the trend has gathered, whichever start keeps it.
fn gathered(m: &Holt) -> f64 {
    if m.cfg.fixed() {
        m.gain_w[0][1]
    } else {
        m.w_trend[0]
    }
}

/// `n` rows a clock unit apart, then one `step` after them: the model before
/// that row and after it.
fn across(cfg: &HoltCfg, n: usize, step: f64) -> [Holt; 2] {
    let mut r = Draw(3);
    let mut m = Holt::new(cfg.clone()).unwrap();
    for i in 0..n {
        let y = Some(0.1 * i as f64 + r.normal());
        m.step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let before = m.clone();
    m.step(&[], &[Some(7.0)], step, 1.0);
    [before, m]
}

/// The step's slope is a weighted mean's member at the clock `c`, the step or
/// the most one tells: `V' = λV + c` and
/// `b' = (λV·φ^s·b + c·slope)/V'`, on both sides of the cap and under every
/// start, the slope damped where the trend is.
#[test]
fn a_slope_counts_at_most_the_clock_it_tells_most_at() {
    for (what, cfg) in starts() {
        let h = cfg.trend_half_life;
        for by in [0.01, 0.5, 1.0 - 1e-9, 1.0 + 1e-9, 1.5, 4.0, 400.0] {
            let step = by * most(h);
            let [before, after] = across(&cfg, 400, step);
            let c = step.min(most(h));
            let held = 0.5f64.powf(step / h) * gathered(&before);
            assert!(
                (gathered(&after) / (held + c) - 1.0).abs() < 1e-12,
                "{what}, {by}: {} against {}",
                gathered(&after),
                held + c
            );
            let moved = after.level[0] - before.level[0];
            let (kept, slope) = if cfg.damping_half_life.is_finite() {
                let phi = 0.5f64.powf(1.0 / cfg.damping_half_life);
                let kept = phi.powf(step);
                let steps = phi * (1.0 - kept) / (1.0 - phi);
                (kept, moved * kept / steps)
            } else {
                (1.0, moved / step)
            };
            let want = (held * kept * before.trend[0] + c * slope) / (held + c);
            let got = after.trend[0];
            assert!(
                (got - want).abs() < 1e-12 * want.abs().max(1e-3),
                "{what}, {by}: {got} against {want}"
            );
        }
    }
}

/// Rows evenly apart read the constant gain however far apart they are, above
/// the cap as below it: their clocks are capped alike.
#[test]
fn even_steps_past_the_cap_take_the_constant_gain() {
    let cfg = fixed(HALF_LIFE)[2].clone();
    let h = cfg.trend_half_life;
    for by in [0.5, 0.99, 1.01, 3.0] {
        let step = by * most(h);
        let mut m = Holt::new(HoltCfg {
            initial_trend: vec![0.3],
            ..cfg.clone()
        })
        .unwrap();
        // The first is learned over the unit before it too.
        let mut r = Draw(8);
        for i in 0..40 {
            let before = m.clone();
            let d = if i == 0 { step - 1.0 } else { step };
            m.step(&[], &[Some(5.0 * r.normal())], d, 1.0);
            let slope = (m.level[0] - before.level[0]) / step;
            let gain = 1.0 - 0.5f64.powf(step / h);
            let want = before.trend[0] + gain * (slope - before.trend[0]);
            assert!(
                (m.trend[0] - want).abs() < 1e-12 * slope.abs().max(want.abs()),
                "{by}, row {i}: {} against {want}",
                m.trend[0]
            );
        }
    }
}

/// A slope over a stretch `s` differs from the slope at its end by the slope's
/// own walk, `q_b·s/3`, and the level's over the stretch, `q_l/s`: summed here
/// step by step for a walk of each, against that formula. It is least at
/// `√(3·q_l/q_b)`, which is under the cap for the walks that make any level and
/// trend half-lives the steady state, and near it where the trend's is much the
/// longer.
#[test]
fn the_cap_is_the_length_a_slope_tells_most_at() {
    // The variance of `(l_n − l_0)/n − b_n` over `n` unit steps, exactly: the
    // slope's k-th increment is in the mean of `k` of the n steps' slopes.
    let miss = |ql: f64, qb: f64, n: usize| {
        let nf = n as f64;
        (1..=n).map(|k| qb * (k as f64 / nf).powi(2)).sum::<f64>() + ql / nf
    };
    let mut nearest: f64 = 0.0;
    for (level, trend) in [(2.0, 40.0), (5.0, 50.0), (20.0, 80.0), (1.0, 100.0)] {
        let a = 1.0 - 0.5f64.powf(1.0 / level);
        let b = 1.0 - 0.5f64.powf(1.0 / trend);
        // The variances the gains `a` and `a·b` are the steady state of, the
        // innovation's being 1.
        let (ql, qb) = (a * a * (1.0 + b) - 2.0 * a * b, (a * b).powi(2));
        let best = (1..2000)
            .min_by(|&m, &n| miss(ql, qb, m).total_cmp(&miss(ql, qb, n)))
            .unwrap() as f64;
        assert!(
            (best - (3.0 * ql / qb).sqrt()).abs() < 2.0,
            "{level}, {trend}"
        );
        let share = best / most(trend);
        assert!(share < 1.01, "{level}, {trend}: {share} of the cap");
        nearest = nearest.max(share);
    }
    assert!(nearest > 0.97, "{nearest}");
}

/// After one step of hundreds of half-lives the trend is learned again: on a
/// series whose trend drifts on through the gap, the error late after it is
/// near what it was before it. At the step's whole clock the gap's mean slope
/// held for as many half-lives as the gap has doublings, seven times the error.
#[test]
fn a_very_long_gap_is_forgotten() {
    let cfg = warm(HALF_LIFE);
    let h = cfg.trend_half_life;
    let a = 1.0 - 0.5f64.powf(1.0 / HALF_LIFE);
    let b = 1.0 - 0.5f64.powf(1.0 / h);
    let (ql, qb) = (a * a * (1.0 + b) - 2.0 * a * b, (a * b).powi(2));
    for gap in [30.0 * h, 1000.0 * h] {
        let (mut early, mut late) = (0.0, 0.0);
        for seed in 0..60 {
            let mut r = Draw(4 + 991 * seed);
            let mut m = Holt::new(cfg.clone()).unwrap();
            let (mut l, mut slope) = (0.0, 0.0);
            for i in 0..1000 {
                let s = if i == 400 { gap } else { 1.0 };
                // The level and its slope over the step, jointly.
                let (z1, z2, z3) = (r.normal(), r.normal(), r.normal());
                let db = (qb * s).sqrt() * z1;
                l += slope * s + s * db / 2.0 + (qb * s.powi(3) / 12.0).sqrt() * z2;
                l += (ql * s).sqrt() * z3;
                slope += db;
                let y = Some(l + (1.0 - a).sqrt() * r.normal());
                let d = if i == 0 { 0.0 } else { s };
                let miss = (m.step(&[], &[y], d, 1.0).pred[0] - l).powi(2);
                match i {
                    300..400 => early += miss / 100.0,
                    700..1000 => late += miss / 300.0,
                    _ => {}
                }
            }
        }
        let ratio = (late / early).sqrt();
        assert!(ratio < 1.6, "a gap of {gap}: {ratio} times");
    }
}

/// A state counted by rows whose next row comes over a long step is put on the
/// clock as rows that far apart would have gathered it: at the cap a slope.
#[test]
fn a_loaded_state_reads_a_long_step_at_the_cap() {
    let step = 5.0 * most(4.0 * HALF_LIFE);
    for (what, cfg) in starts() {
        let h = cfg.trend_half_life;
        let [mut m, _] = across(&cfg, 900, 1.0);
        if cfg.fixed() {
            m.gain_w[0][1] = -1.0;
            if cfg.start == HoltStart::Known {
                m.w_trend[0] = 1.0;
            }
        } else {
            m.w_trend[0] = -100.0;
        }
        m.step(&[], &[Some(1.0)], step, 1.0);
        let lam = 0.5f64.powf(step / h);
        // The warm start's holds the clock its fit has seen, 899 units.
        let seen = if cfg.fixed() {
            1.0
        } else {
            1.0 - 0.5f64.powf(899.0 / h)
        };
        let want = seen * most(h) / (1.0 - lam) * lam + most(h);
        assert!((gathered(&m) / want - 1.0).abs() < 1e-9, "{what}");
    }
}

/// A step at the cap or under it runs the arithmetic of a slope counted at its
/// whole step, to the bit, under the warm start once the textbook's gains are
/// the larger and under a known one; a step the next double over it does not
/// count that double.
#[test]
fn a_step_at_the_cap_or_under_it_keeps_every_bit() {
    for (what, cfg) in [starts()[0].clone(), starts()[1].clone()] {
        let h = cfg.trend_half_life;
        let cap = slope_clock(f64::INFINITY, h);
        for step in [
            0.0,
            1e-9,
            1.0,
            1.7,
            80.0,
            cap.next_down(),
            cap,
            cap.next_up(),
        ] {
            let [before, after] = across(&cfg, 400, step);
            let held = decay_over(step, h) * gathered(&before);
            let v = held + step.min(cap);
            assert_eq!(gathered(&after).to_bits(), v.to_bits(), "{what}, {step}");
            let moved = after.level[0] - before.level[0];
            let b = before.trend[0];
            let whole = if cfg.fixed() {
                1.0 / v * (moved * 1.0) + (1.0 - step / v) * b
            } else {
                (held * b + moved) * (1.0 / v)
            };
            // At a step of 1 the known start keeps its constant gain.
            if step <= cap && !(cfg.fixed() && step == 1.0) {
                assert_eq!(after.trend[0].to_bits(), whole.to_bits(), "{what}, {step}");
            }
        }
    }
}
