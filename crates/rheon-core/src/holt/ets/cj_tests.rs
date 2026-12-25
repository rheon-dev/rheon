//! The fixed forms' edges: several targets and their forecasts at horizons,
//! seasons read from temporal and integer clocks, the phase anchor, the
//! refusals of a config, and the shape a saved state must have.

use super::*;
use crate::{ClockValue, OnlineModel};

/// A known start of the plain level and trend, one target.
fn cfg() -> HoltCfg {
    HoltCfg {
        n_targets: 1,
        level_half_life: 3.0,
        trend_half_life: 7.0,
        min_weight: 0.0,
        trend: true,
        season: HoltSeason::None,
        season_periods: 0,
        period: 0.0,
        seasonal_half_life: f64::INFINITY,
        damping_half_life: f64::INFINITY,
        start: HoltStart::Known,
        initial_level: vec![10.0],
        initial_trend: vec![0.3],
        initial_seasonal: Vec::new(),
        max_state_bytes: None,
        horizons: Vec::new(),
    }
}

/// A known start with an additive season of `m` over `period` clock units.
fn seasonal(m: usize, period: f64) -> HoltCfg {
    HoltCfg {
        season: HoltSeason::Add,
        season_periods: m,
        period,
        seasonal_half_life: 20.0,
        initial_seasonal: vec![(0..m).map(|p| p as f64).collect()],
        ..cfg()
    }
}

/// The heuristic start: nothing given.
fn heuristic_of(season: HoltSeason, m: usize) -> HoltCfg {
    HoltCfg {
        season,
        season_periods: m,
        seasonal_half_life: if m == 0 { f64::INFINITY } else { 20.0 },
        start: HoltStart::Heuristic,
        initial_level: Vec::new(),
        initial_trend: Vec::new(),
        ..cfg()
    }
}

fn warm() -> HoltCfg {
    HoltCfg {
        start: HoltStart::Warm,
        initial_level: Vec::new(),
        initial_trend: Vec::new(),
        ..cfg()
    }
}

fn refused(cfg: HoltCfg, why: &str) {
    let err = Holt::new(cfg.clone()).expect_err(why);
    assert!(err.contains(why), "{cfg:?}: {err}");
}

/// A visit's gain is `w / (λ·W + w)`. A state whose weight is no positive
/// number takes the row whole, and one infinitely heavy holds what it has.
#[test]
fn a_seasonal_gain_is_guarded_where_the_weight_is_no_number() {
    assert_eq!(mean_gain(0.5, 2.0, 3.0, 1.0), (2.0 / 3.5, 3.5));
    let (gain, held) = mean_gain(0.0, 1.0, f64::INFINITY, 1.0);
    assert!(gain == 1.0 && held.is_nan(), "{gain} {held}");
    assert_eq!(mean_gain(1.0, 1.0, -2.0, 1.0), (1.0, -1.0));
    assert_eq!(
        mean_gain(1.0, 2.0, f64::INFINITY, 1.0),
        (0.0, f64::INFINITY)
    );
}

/// A season spans `period` clock units, or `seasonal_periods` of them where
/// no period is given.
#[test]
fn a_season_spans_its_period_or_one_unit_a_value() {
    assert_eq!(seasonal(4, 0.0).span(), 4.0);
    assert_eq!(seasonal(4, 8.0).span(), 8.0);
    assert_eq!(seasonal(4, 0.5).span(), 0.5);
}

/// Each bad parameter of a form is refused by name.
#[test]
fn a_bad_parameter_of_a_form_is_refused_by_name() {
    assert!(Holt::new(seasonal(4, 8.0)).is_ok());
    refused(
        HoltCfg {
            season: HoltSeason::Add,
            season_periods: 4,
            seasonal_half_life: 20.0,
            ..warm()
        },
        "has no warm start",
    );
    refused(
        HoltCfg {
            damping_half_life: 9.0,
            ..warm()
        },
        "has no warm start",
    );
    for period in [-1.0, f64::INFINITY, f64::NAN] {
        refused(seasonal(4, period), "period must be a positive number");
    }
    for h in [0.0, -1.0, f64::NAN] {
        refused(
            HoltCfg {
                seasonal_half_life: h,
                ..seasonal(4, 8.0)
            },
            "seasonal_half_life must be above 0",
        );
    }
    refused(
        HoltCfg {
            season_periods: 4,
            ..cfg()
        },
        "size a season",
    );
    refused(
        HoltCfg {
            period: 8.0,
            ..cfg()
        },
        "size a season",
    );
    refused(
        HoltCfg {
            seasonal_half_life: f64::NEG_INFINITY,
            ..cfg()
        },
        "seasonal_half_life sets how fast",
    );
    for h in [0.0, -1.0, f64::NAN] {
        refused(
            HoltCfg {
                damping_half_life: h,
                ..cfg()
            },
            "damping_half_life must be above 0",
        );
    }
}

/// Any one initial state given to a start that reads none is refused, and a
/// known start's seasonal values are refused for what is wrong with them.
#[test]
fn an_initial_state_out_of_place_is_refused() {
    let why = "are the known start's states";
    assert!(Holt::new(warm()).is_ok());
    refused(
        HoltCfg {
            initial_level: vec![1.0],
            ..warm()
        },
        why,
    );
    refused(
        HoltCfg {
            initial_trend: vec![1.0],
            ..warm()
        },
        why,
    );
    refused(
        HoltCfg {
            initial_seasonal: vec![vec![1.0, 2.0]],
            ..warm()
        },
        why,
    );
    refused(
        HoltCfg {
            initial_seasonal: vec![vec![1.0, 2.0]],
            ..cfg()
        },
        "seasonal is not set",
    );
    refused(
        HoltCfg {
            initial_seasonal: vec![vec![1.0, 2.0, 3.0]],
            ..seasonal(4, 8.0)
        },
        "needs initial_seasonal for each",
    );
}

/// A warm start's state carries none of the fixed forms' vectors.
#[test]
fn a_warm_state_holding_any_fixed_vector_is_damaged() {
    let m = Holt::new(warm()).unwrap();
    assert!(m.fixed_shape_ok());
    let mut damaged: Vec<Holt> = (0..5).map(|_| m.clone()).collect();
    damaged[0].season = vec![vec![1.0]];
    damaged[1].season_at = vec![vec![1.0]];
    damaged[2].season_w = vec![vec![1.0]];
    damaged[3].gain_w = vec![[1.0, 1.0]];
    damaged[4].held = vec![Held::default()];
    for (i, d) in damaged.iter().enumerate() {
        assert!(!d.fixed_shape_ok(), "vector {i}");
    }
}

/// A heuristic start holds fewer rows than it reads, each at a phase the
/// season has.
#[test]
fn a_hold_is_short_of_the_start_and_its_phases_are_the_seasons() {
    for (season, m) in [(HoltSeason::None, 0), (HoltSeason::Add, 4)] {
        let mut model = Holt::new(heuristic_of(season, m)).unwrap();
        for i in 0..3 {
            model.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
        }
        assert!(model.fixed_shape_ok());
        let full = model.cfg.start_rows();
        let filled = |rows: usize, phase: u32| {
            let mut t = model.clone();
            let h = &mut t.held[0];
            h.y = vec![1.0; rows];
            h.w = vec![1.0; rows];
            h.step = vec![1.0; rows];
            h.at = vec![1.0; rows];
            h.phase = vec![phase; rows];
            t.fixed_shape_ok()
        };
        let last = m.max(1) as u32 - 1;
        assert!(filled(full - 1, last), "{season:?}");
        assert!(!filled(full, last), "{season:?}");
        assert!(!filled(1, last + 1), "{season:?}");
    }
}

/// A loaded hold is sized for the rows the start reads, so it never grows
/// past them by doubling.
#[test]
fn a_loaded_hold_is_sized_for_the_starts_rows() {
    let mut model = Holt::new(heuristic_of(HoltSeason::None, 0)).unwrap();
    for i in 0..3 {
        model.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
    }
    let loaded = Holt::restore(&model.state()).unwrap();
    let rows = loaded.cfg.start_rows();
    let h = &loaded.held[0];
    for capacity in [
        h.y.capacity(),
        h.w.capacity(),
        h.step.capacity(),
        h.at.capacity(),
        h.phase.capacity(),
    ] {
        assert!(capacity >= rows, "{capacity} for {rows}");
    }
}

/// Only the heuristic start is the heuristic one.
#[test]
fn the_heuristic_start_says_it_is_one() {
    assert!(
        Holt::new(heuristic_of(HoltSeason::None, 0))
            .unwrap()
            .heuristic_start()
    );
    assert!(!Holt::new(cfg()).unwrap().heuristic_start());
    assert!(!Holt::new(warm()).unwrap().heuristic_start());
}

/// The phase of `c` from an origin `o` under a season of `m` over `period`.
fn phase_of(m: usize, period: f64, o: ClockValue, c: ClockValue) -> usize {
    let mut model = Holt::new(seasonal(m, period)).unwrap();
    model.origin = Some(o);
    model.phase(c)
}

/// `⌊m·(c − c₀)/P⌋ mod m` in integers, on an integer clock of a whole
/// period, exact where a double of the span is not.
#[test]
fn an_integer_clocks_phase_is_counted_in_integers() {
    use ClockValue::I64;
    assert_eq!(phase_of(4, 4.0, I64(3), I64(10)), 3);
    let far = (1i64 << 60) + 3;
    assert_eq!(phase_of(4, 4.0, I64(0), I64(far)), 3);
    // Below the origin, too: ⌊-7⌋ mod 4.
    assert_eq!(phase_of(4, 4.0, I64(10), I64(3)), 1);
    // A period that is no whole number is read in doubles: 3·4/2.5 = 4.8.
    assert_eq!(phase_of(4, 2.5, I64(3), I64(6)), 0);
}

/// On a temporal clock the period is in seconds and the clock in
/// nanoseconds: in integers where the period is a whole number of them, in
/// doubles where it is not.
#[test]
fn a_temporal_clocks_phase_is_counted_from_its_nanoseconds() {
    use ClockValue::Ns;
    // One nanosecond short of 3e9 whole seconds, at one value a second.
    let c = 3_000_000_000_000_000_000 - 1;
    assert_eq!(phase_of(4, 4.0, Ns(0), Ns(c)), 3);
    // A period of 4.0000000005 s: 1.5 s on, the value is 4·1.5/P = 1.4999…
    let period = 4.000_000_000_5;
    assert_eq!(phase_of(4, period, Ns(1_500_000_000), Ns(3_000_000_000)), 1);
}

/// A number clock's phase is counted from its own origin.
#[test]
fn a_number_clocks_phase_is_counted_from_its_origin() {
    use ClockValue::F64;
    assert_eq!(phase_of(4, 4.0, F64(3.0), F64(10.0)), 3);
}

/// Phase 0 sits at the epoch, or on a temporal clock whose season is a whole
/// number of weeks, at Monday 1970-01-05, where weeks start.
#[test]
fn a_season_of_whole_weeks_is_anchored_at_a_monday() {
    use ClockValue::{F64, I64, Ns};
    const WEEK: f64 = 604_800.0;
    let monday = Ns(4 * 86_400 * 1_000_000_000);
    let anchor = |period: f64, c: ClockValue| Holt::new(seasonal(2, period)).unwrap().anchor(c);
    for (period, want) in [
        (WEEK, monday),
        (2.0 * WEEK, monday),
        (86_400.0, Ns(0)),
        (0.5 * WEEK, Ns(0)),
        (1.5 * WEEK, Ns(0)),
    ] {
        assert_eq!(anchor(period, Ns(123)), want, "{period}");
    }
    assert_eq!(anchor(WEEK, I64(123)), I64(0));
    assert_eq!(anchor(WEEK, F64(123.0)), F64(0.0));
}

/// A row of weight 0 sets no origin: without a clock column, the first row
/// of positive weight is phase 0.
#[test]
fn a_row_of_weight_zero_sets_no_origin() {
    let mut m = Holt::new(seasonal(4, 4.0)).unwrap();
    m.step(&[], &[Some(1.0)], 0.0, 0.0);
    assert_eq!(m.origin, None);
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.origin, Some(ClockValue::F64(1.0)));
}

/// Two targets and three horizons under a known start: the prediction is
/// `l + b·s`, `s` the clock since that target's last value, and at a horizon
/// `Δ` the forecast is `l + b·(s + Δ)` and its integral `Δ·(l + b·(s + Δ/2))`.
#[test]
fn every_targets_forecasts_at_every_horizon_are_their_definitions() {
    let horizons = vec![0.0, 2.0, 5.0];
    let c = HoltCfg {
        n_targets: 2,
        initial_level: vec![10.0, 20.0],
        initial_trend: vec![0.3, -0.5],
        horizons: horizons.clone(),
        ..cfg()
    };
    let mut m = Holt::new(c).unwrap();
    let per = 2 * horizons.len();
    let mut since = [1.0, 1.0];
    for i in 0..12u32 {
        let d = if i == 0 { 0.0 } else { 1.0 + f64::from(i % 3) };
        let y = [
            Some(10.0 + f64::from(i)),
            (i % 4 != 1).then(|| 20.0 - f64::from(i)),
        ];
        let mut want = vec![0.0; 2 * (1 + per)];
        for j in 0..2 {
            let (l, b, s) = (m.level()[j], m.trend()[j], since[j] + d);
            want[j] = l + b * s;
            for (k, dt) in horizons.iter().enumerate() {
                want[2 + j * per + 2 * k] = l + b * (s + dt);
                want[2 + j * per + 2 * k + 1] = dt * (l + b * (s + 0.5 * dt));
            }
        }
        let predicted = m.predict(&[], d).pred;
        let stepped = m.step(&[], &y, d, 1.0).pred;
        for (got, from) in [(&predicted, "predict"), (&stepped, "step")] {
            assert_eq!(got.len(), want.len(), "{from} row {i}");
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                    "{from} row {i} slot {k}: {g} against {w}"
                );
            }
        }
        for j in 0..2 {
            since[j] = if y[j].is_some() { 0.0 } else { since[j] + d };
        }
    }
}

/// The weight a row reports is the weight before it, undecayed by its own
/// step: `W' = λ·W + w`.
#[test]
fn a_fixed_forms_weight_is_the_decayed_sum_of_the_rows_before() {
    let mut m = Holt::new(cfg()).unwrap();
    let mut sum = 0.0;
    for (i, w) in [2.0, 3.0, 0.5, 4.0].into_iter().enumerate() {
        let got = m.step(&[], &[Some(i as f64)], 1.0, w).n_eff;
        assert!((got - sum).abs() <= 1e-12 * sum, "row {i}: {got} {sum}");
        sum = sum * 0.5f64.powf(1.0 / 3.0) + w;
    }
}

/// A multiplicative update that would leave the level or the season's factor
/// at 0 is not learned: a later row would divide by it.
#[test]
fn an_update_to_a_level_or_factor_of_zero_is_not_learned() {
    // Half-lives so short that each gain is 1.
    let start = |level: f64, factor: f64| HoltCfg {
        season: HoltSeason::Mul,
        season_periods: 2,
        trend: false,
        level_half_life: 1e-300,
        seasonal_half_life: 1e-300,
        initial_level: vec![level],
        initial_trend: Vec::new(),
        initial_seasonal: vec![vec![factor; 2]],
        ..cfg()
    };
    // The level `y/S` underflows to 0; then the factor `y/L` does.
    for (level, factor) in [(1.0, 1e300), (1e300, 1.0)] {
        let mut m = Holt::new(start(level, factor)).unwrap();
        m.step(&[], &[Some(1e-300)], 1.0, 1.0);
        assert!(m.not_positive(), "level {level} factor {factor}");
        assert_eq!(m.level(), [level]);
        assert_eq!(m.seasonal(0), [factor; 2]);
    }
}

/// A multiplicative heuristic start whose line puts the level at 0 or below
/// is not taken: the start holds on for later rows.
#[test]
fn a_start_with_a_level_below_zero_holds_on() {
    let mut m = Holt::new(heuristic_of(HoltSeason::Mul, 2)).unwrap();
    let rows = m.cfg.start_rows();
    // Doubling values: a line through them starts below 0.
    let y: Vec<f64> = (0..rows).map(|i| 2f64.powi(i as i32)).collect();
    let phase: Vec<u32> = (0..rows).map(|i| i as u32 % 2).collect();
    let at: Vec<f64> = (1..=rows).map(|i| i as f64).collect();
    let (level, ..) = heuristic(&y, &phase, &at, HoltSeason::Mul, 2, 1.0);
    assert!(level <= 0.0, "{level}");
    for v in &y {
        m.step(&[], &[Some(*v)], 1.0, 1.0);
    }
    assert!(m.starting(), "{:?}", m.level());
}

/// A heuristic start whose trend alone overflows is not taken: the slope a
/// value is finite, and past the doubles a clock unit where the season's
/// step is tiny.
#[test]
fn a_start_whose_trend_alone_overflows_holds_on() {
    let c = HoltCfg {
        period: 1e-300,
        ..heuristic_of(HoltSeason::Add, 2)
    };
    let mut m = Holt::new(c).unwrap();
    let rows = m.cfg.start_rows();
    let step = m.cfg.first_step();
    let y: Vec<f64> = (0..rows).map(|i| 1e98 * i as f64).collect();
    let phase: Vec<u32> = (0..rows).map(|i| (i % 2) as u32).collect();
    let at: Vec<f64> = (1..=rows).map(|i| i as f64 * step).collect();
    let (level, trend, season, _) = heuristic(&y, &phase, &at, HoltSeason::Add, 2, step);
    assert!(level.is_finite() && !trend.is_finite(), "{level} {trend}");
    assert!(season.iter().all(|v| v.is_finite()), "{season:?}");
    for v in &y {
        m.step(&[], &[Some(*v)], step, 1.0);
    }
    assert!(m.starting(), "{:?} {:?}", m.level(), m.trend());
}

/// The heuristic start of an even season on curved values is its
/// definition: the centred moving average `(½y₋₂ + y₋₁ + y₀ + y₁ + ½y₂)/4`,
/// each phase's mean departure from it less the mean of those, and the line
/// through the first ten averages, read one step before the first.
#[test]
fn an_even_seasons_start_reads_the_centred_average() {
    let n = 20;
    let y: Vec<f64> = (0..n)
        .map(|i| 100.0 + 0.3 * (i * i) as f64 + [5.0, -2.0, 1.0, -4.0][i % 4])
        .collect();
    let phase: Vec<u32> = (0..n).map(|i| (i % 4) as u32).collect();
    let at: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let average = |i: usize| (0.5 * y[i - 2] + y[i - 1] + y[i] + y[i + 1] + 0.5 * y[i + 2]) / 4.0;
    let mut season = [0.0; 4];
    let mut count = [0.0; 4];
    for i in 2..n - 2 {
        season[i % 4] += y[i] - average(i);
        count[i % 4] += 1.0;
    }
    let mut season: Vec<f64> = (0..4).map(|p| season[p] / count[p]).collect();
    let mean = season.iter().sum::<f64>() / 4.0;
    season.iter_mut().for_each(|v| *v -= mean);
    // The line through (x, average) for x = 1..10.
    let ten: Vec<f64> = (2..12).map(average).collect();
    let ybar = ten.iter().sum::<f64>() / 10.0;
    let slope = ten
        .iter()
        .enumerate()
        .map(|(i, v)| (i as f64 - 4.5) * v)
        .sum::<f64>()
        / 82.5;
    let level = ybar - slope * 5.5;
    let got = heuristic(&y, &phase, &at, HoltSeason::Add, 4, 1.0);
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-10 * (1.0 + b.abs());
    assert!(near(got.0, level), "level {} {level}", got.0);
    assert!(near(got.1, slope), "slope {} {slope}", got.1);
    for (g, w) in got.2.iter().zip(&season) {
        assert!(near(*g, *w), "season {:?} {season:?}", got.2);
    }
}
