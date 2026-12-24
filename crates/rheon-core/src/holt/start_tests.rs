//! The level's weight under a known or heuristic start: `A / u`, the decayed
//! weight of the rows learned since the start over the share of a settled
//! span they have filled, so that the start claims rows like the ones to come
//! and neither the clock's unit nor the weights' is read into it.

use super::uneven_tests::{Draw, arrivals, fixed, warm};
use super::*;

/// The three fixed starts by name.
fn starts(half_life: f64) -> [(&'static str, HoltCfg); 3] {
    let [damped, heuristic, known] = fixed(half_life);
    [
        ("known", known),
        ("damped", damped),
        ("heuristic", heuristic),
    ]
}

/// Every weight times a constant changes no forecast, under every start: the
/// start's own weight is the rows', not one of its own. Begun at one row of
/// weight 1, a start was given up at the first of rows of weight 1,000 and
/// frozen under rows of a thousandth.
#[test]
fn the_weights_times_a_constant_move_no_forecast() {
    for (what, cfg) in starts(10.0) {
        for by in [2.0, 1e6, 1e-3] {
            let mut one = Holt::new(cfg.clone()).unwrap();
            let mut scaled = Holt::new(cfg.clone()).unwrap();
            for (i, (y, d, w)) in arrivals(17).into_iter().enumerate() {
                let a = one.step(&[], &[Some(y)], d, w).pred[0];
                let b = scaled.step(&[], &[Some(y)], d, by * w).pred[0];
                assert!(
                    a.is_nan() && b.is_nan() || (a - b).abs() < 1e-11 * a.abs().max(1.0),
                    "{what}, times {by}, row {i}: {a} against {b}"
                );
            }
        }
    }
}

/// A fit's level and trend handed to a known start go on as the fit does: at
/// one weight on even steps, whatever the clock's unit and the weight, the
/// start finds the weight the fit had. The first row is learned over the one
/// clock unit the start stands before it, so the handover is exact where that
/// is the rows' step, and elsewhere the two forecasts close as rows come:
/// within a tenth of the noise's sd from the tenth row on, on hourly rows
/// under a clock in seconds too, where a start begun at a row a second was
/// off by the noise's sd for hundreds.
#[test]
fn a_fit_handed_over_as_a_known_start_goes_on() {
    for (unit, w, near) in [
        (1.0, 1.0, 1e-9),
        (1.0, 250.0, 1e-9),
        (3600.0, 1.0, 0.1),
        (3600.0, 0.02, 0.1),
        (0.5, 3.0, 0.1),
    ] {
        let mut worst: f64 = 0.0;
        for seed in 0..20 {
            let mut r = Draw(7 + 31 * seed);
            let cfg = warm(20.0 * unit);
            let mut fit = Holt::new(cfg.clone()).unwrap();
            let mut row = |i: usize| {
                (
                    0.05 * i as f64 + r.normal(),
                    if i == 0 { 0.0 } else { unit },
                )
            };
            for i in 0..4000 {
                let (y, d) = row(i);
                fit.step(&[], &[Some(y)], d, w);
            }
            // A start stands one clock unit before its first row: carry the
            // fit's level to there.
            let ahead = fit.trend()[0] * (unit - 1.0);
            let mut start = Holt::new(HoltCfg {
                start: HoltStart::Known,
                initial_level: vec![fit.level()[0] + ahead],
                initial_trend: vec![fit.trend()[0]],
                ..cfg
            })
            .unwrap();
            for i in 4000..4300 {
                let (y, d) = row(i);
                let a = fit.step(&[], &[Some(y)], d, w).pred[0];
                let b = start
                    .step(&[], &[Some(y)], if i == 4000 { 0.0 } else { d }, w)
                    .pred[0];
                if i >= 4010 {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        assert!(worst < near, "unit {unit}, weight {w}: {worst}");
    }
}

/// The level written out from the definition, on Poisson arrivals at uneven
/// weights: each learned row's gain is `w / W` with `W = A / u`, `A` the
/// weights of the rows since the start decayed to now and `u = 1 − λ^T`, `T`
/// the clock from where the start stands, both summed afresh a row.
#[test]
fn the_levels_weight_is_the_rows_over_the_share_they_fill() {
    let h = 7.0;
    let [_, _, known] = fixed(h);
    let mut m = Holt::new(HoltCfg {
        trend: false,
        initial_trend: Vec::new(),
        initial_level: vec![2.0],
        ..known
    })
    .unwrap();
    let mut rows: Vec<(f64, f64)> = Vec::new();
    // The start stands one clock unit before the first row.
    let (mut t, mut level) = (1.0, 2.0);
    for (i, (y, d, w)) in arrivals(23).into_iter().enumerate() {
        t += d;
        m.step(&[], &[Some(y)], d, w);
        rows.push((t, w));
        let a = crate::oracle::sum(rows.iter().map(|&(at, w)| w * 0.5f64.powf((t - at) / h)));
        let u = 1.0 - 0.5f64.powf(t / h);
        level += w * u / a * (y - level);
        assert!(
            (m.level()[0] - level).abs() < 1e-11,
            "row {i}: {:?} {level}",
            m.level()
        );
        assert!((m.w_trend[0] - u).abs() < 1e-13, "row {i}: the share");
        assert!(
            (m.gain_w[0][0] * u / a - 1.0).abs() < 1e-11,
            "row {i}: the weight"
        );
    }
}

/// A step the decay rounds to 1 over fills no share of the span: the level is
/// held and its weight stays unset, as under no half-life at all. The next
/// step of a clock fills some, and the row is learned.
#[test]
fn a_share_of_nothing_holds_the_level() {
    let [_, _, known] = fixed(1e18);
    for h in [1e18, f64::INFINITY] {
        let mut m = Holt::new(HoltCfg {
            level_half_life: h,
            trend_half_life: 4.0 * h,
            ..known.clone()
        })
        .unwrap();
        for w in [1.0, 5.0] {
            m.step(&[], &[Some(9.0)], 1.0, w);
            assert_eq!((m.level()[0], m.w_trend[0]), (0.0, 0.0), "{h:e}");
            assert!(m.gain_w[0][0].is_nan(), "{h:e}");
        }
        m.step(&[], &[Some(9.0)], 1e17, 1.0);
        assert_eq!(m.level()[0] > 0.0, h.is_finite(), "{h:e}");
        assert_eq!(m.w_trend[0] > 0.0, h.is_finite(), "{h:e}");
    }
}

/// A share outside `[0, 1]` in a state of this schema is a damaged one, or a
/// development build's count of rows, and is refused; on its edges it loads.
#[test]
fn a_share_outside_its_range_is_refused() {
    let [_, _, known] = fixed(5.0);
    let mut m = Holt::new(known).unwrap();
    for (y, d, w) in arrivals(4) {
        m.step(&[], &[Some(y)], d, w);
    }
    for (u, ok) in [
        (0.0, true),
        (1.0, true),
        (1.0 + f64::EPSILON, false),
        (-f64::MIN_POSITIVE, false),
        (f64::NAN, false),
    ] {
        let mut m = m.clone();
        m.w_trend[0] = u;
        assert_eq!(Holt::restore(&m.state()).is_ok(), ok, "{u:e}");
    }
}

/// What release 2.2.0 would have saved of a known start after `rows` at a
/// step `s` and weight `w`: its level's weight began at one row of weight 1 a
/// first step (one clock unit) and is `λ^T/(1 − λ) + A`.
fn saved_by_2_2_0(cfg: &HoltCfg, m: &Holt, t: f64) -> State {
    let h = cfg.level_half_life;
    let mut old = m.clone();
    old.gain_w[0][0] = 0.5f64.powf(t / h) / (1.0 - 0.5f64.powf(1.0 / h)) + m.w_level[0];
    // Schema 75 kept a count of rows here, which nothing read.
    old.w_trend[0] = 77.0;
    let mut state = old.state();
    state.schema_version = 75;
    state
}

/// A state of schema 75 goes on from the weight it was saved with: where its
/// rows were of weight 1 a clock unit apart that is the settled one, kept to
/// the bit, and the model goes on as if it had never stopped. A known start's
/// weight above what its rows and the clock since the start allow -- hourly
/// rows on a clock in seconds, light rows -- is cut to that at the load, and
/// one below it is kept. The forecast at the load moves in no case.
#[test]
fn a_known_start_saved_by_2_2_0_is_read_at_the_weight_it_can_hold() {
    let [_, _, known] = fixed(1.0);
    for (unit, w, cut) in [
        (1.0, 1.0, false),
        (3600.0, 1.0, true),
        (1.0, 0.001, true),
        (1.0, 1000.0, false),
    ] {
        let h = 20.0 * unit;
        let cfg = HoltCfg {
            level_half_life: h,
            trend_half_life: 4.0 * h,
            ..known.clone()
        };
        let mut r = Draw(3);
        let mut m = Holt::new(cfg.clone()).unwrap();
        for i in 0..60 {
            m.step(&[], &[Some(r.normal())], if i == 0 { 0.0 } else { unit }, w);
        }
        let t = 1.0 + 59.0 * unit;
        let state = saved_by_2_2_0(&cfg, &m, t);
        let ModelState::Holt(saved) = &state.model else {
            unreachable!()
        };
        let loaded = Holt::restore(&state).unwrap();
        let (a, before) = (saved.w_level[0], saved.gain_w[0][0]);
        let (u, held) = (loaded.w_trend[0], loaded.gain_w[0][0]);
        let share = 1.0 - 0.5f64.powf(t / h);
        assert_eq!(loaded.level(), m.level());
        assert!((held * u / a - 1.0).abs() < 1e-12, "{unit}, {w}: W = A/u");
        if cut {
            assert!(before > 1.5 * held, "{unit}, {w}: {before} to {held}");
            assert!((u / share - 1.0).abs() < 1e-12, "{unit}, {w}: {u} {share}");
        } else {
            assert_eq!(held.to_bits(), before.to_bits(), "{unit}, {w}: kept");
            assert!(u >= share * (1.0 - 1e-9), "{unit}, {w}: {u} {share}");
        }
    }
}

/// A heuristic start's state keeps the weight it was saved with, however
/// heavy: the clock its start stands at is not in the state. One that has
/// learned nothing has filled no share.
#[test]
fn a_heuristic_start_saved_by_2_2_0_keeps_its_weight() {
    let [_, heuristic, _] = fixed(20.0);
    let mut m = Holt::new(heuristic.clone()).unwrap();
    for i in 0..40 {
        if i == 5 {
            let mut state = m.state();
            state.schema_version = 75;
            assert_eq!(Holt::restore(&state).unwrap().w_trend[0], 0.0, "holding");
        }
        let y = Some(f64::from(i * 3 % 7));
        m.step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, 0.01);
    }
    let state = saved_by_2_2_0(&heuristic, &m, 40.0);
    let ModelState::Holt(saved) = &state.model else {
        unreachable!()
    };
    let loaded = Holt::restore(&state).unwrap();
    assert_eq!(loaded.gain_w[0][0].to_bits(), saved.gain_w[0][0].to_bits());
    let want = saved.w_level[0] / saved.gain_w[0][0];
    assert_eq!(loaded.w_trend[0].to_bits(), want.to_bits());
    assert!(want < 0.1, "{want}: far heavier than its rows");
}
