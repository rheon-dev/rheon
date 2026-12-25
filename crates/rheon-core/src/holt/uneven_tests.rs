//! `holt`'s trend with noise on a clock of uneven steps: arrivals at random,
//! in bursts, and steps at a clock's resolution. A slope measured over a
//! short step is mostly the noise divided by the step, so what these hold is
//! that such a step does not throw the trend.

use super::*;
use crate::oracle::sum;

/// A uniform in `(0, 1)`, and from it the draws the tests need: seeded, and
/// the same on every platform up to the last bits of `ln` and `cos`.
pub(super) struct Draw(pub(super) u64);

impl Draw {
    pub(super) fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub(super) fn exponential(&mut self) -> f64 {
        -self.uniform().ln()
    }

    pub(super) fn normal(&mut self) -> f64 {
        let r = (2.0 * self.exponential()).sqrt();
        r * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Clock {
    Even,
    /// Arrivals of a Poisson process, one a clock unit.
    Poisson,
    /// The step an exponential draw to the fourth power over its mean: most
    /// rows follow the last closely, and long waits part them.
    Bursty,
    /// Every other row one tick of a clock that counts in millionths.
    Tick,
    /// Five rows a stamp, the stamps 5 apart.
    Five,
}

const UNEVEN: [Clock; 4] = [Clock::Poisson, Clock::Bursty, Clock::Tick, Clock::Five];

fn step_of(clock: Clock, i: usize, r: &mut Draw) -> f64 {
    match clock {
        Clock::Even => 1.0,
        Clock::Poisson => r.exponential(),
        Clock::Bursty => r.exponential().powi(4) / 24.0,
        Clock::Tick if i.is_multiple_of(2) => 1e-6,
        Clock::Tick => 2.0 - 1e-6,
        Clock::Five if i.is_multiple_of(5) => 5.0,
        Clock::Five => 0.0,
    }
}

/// The root mean square of `pred − truth` once the start is forgotten, on a
/// line of slope `slope` observed with noise of sd 1 at mean step 1, the
/// mean over `seeds` streams.
fn error(cfg: &HoltCfg, clock: Clock, slope: f64, rows: usize, seeds: u64) -> f64 {
    let mut squares = 0.0;
    let mut n = 0usize;
    for seed in 0..seeds {
        let mut r = Draw(1 + 977 * seed);
        let mut m = Holt::new(cfg.clone()).unwrap();
        let mut t = 0.0;
        for i in 0..rows {
            let d = if i == 0 {
                0.0
            } else {
                step_of(clock, i, &mut r)
            };
            t += d;
            let p = m.step(&[], &[Some(slope * t + r.normal())], d, 1.0).pred[0];
            if i >= rows / 2 {
                squares += (p - slope * t).powi(2);
                n += 1;
            }
        }
    }
    (squares / n as f64).sqrt()
}

pub(super) fn warm(half_life: f64) -> HoltCfg {
    HoltCfg {
        level_half_life: half_life,
        trend_half_life: 4.0 * half_life,
        ..Default::default()
    }
}

/// The fixed starts a trend is learned under: known, known and damped, and
/// the heuristic.
pub(super) fn fixed(half_life: f64) -> [HoltCfg; 3] {
    let known = HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![0.0],
        initial_trend: vec![0.0],
        ..warm(half_life)
    };
    [
        HoltCfg {
            damping_half_life: 4.0 * half_life,
            ..known.clone()
        },
        HoltCfg {
            start: HoltStart::Heuristic,
            ..warm(half_life)
        },
        known,
    ]
}

/// The forecast of a line observed with noise is about as good on an uneven
/// clock as on an even one of the same mean step: the clock's half-lives
/// weigh as much evidence on each. Under a slope averaged at the row's weight
/// whatever its step, the uneven ones were 4 to 1e300 times worse.
#[test]
fn noise_on_uneven_steps_costs_the_forecast_nothing() {
    for half_life in [20.0, 50.0, 200.0] {
        let rows = 40 * half_life as usize;
        for slope in [0.0, 0.3] {
            let even = error(&warm(half_life), Clock::Even, slope, rows, 8);
            for clock in UNEVEN {
                let got = error(&warm(half_life), clock, slope, rows, 8);
                assert!(
                    got < 1.5 * even,
                    "{clock:?}, half-life {half_life}, slope {slope}: {got} against {even} \
                     on an even clock"
                );
            }
        }
    }
}

/// The same of the known start, a damped trend and the heuristic start, on a
/// level that stands still (which a damped trend forecasts without bias).
/// The heuristic start's slope is a line through its first ten rows, wild
/// where one burst holds them all, and a trend half-life forgets half of it:
/// so the streams run until 20 of those have passed before they are read.
#[test]
fn the_fixed_starts_bear_noise_on_uneven_steps_too() {
    for half_life in [20.0, 50.0] {
        let rows = 160 * half_life as usize;
        for cfg in fixed(half_life) {
            let even = error(&cfg, Clock::Even, 0.0, rows, 8);
            for clock in UNEVEN {
                let got = error(&cfg, clock, 0.0, rows, 8);
                assert!(
                    got < 1.5 * even,
                    "{clock:?}, {cfg:?}: {got} against {even} on an even clock"
                );
            }
        }
    }
}

/// The trend once the line fit's gains have given way is the total move of
/// the level over the total clock, each step's share decayed to now: `Σ
/// λ^age·(l' − l) / Σ λ^age·s`, summed here afresh from the levels the model
/// reported, on Poisson arrivals at uneven weights. A row's weight is in how
/// far it moved the level, and nowhere else.
#[test]
fn the_trend_is_the_levels_move_over_the_clock_it_took() {
    let half_life = 6.0;
    let mut m = Holt::new(warm(half_life)).unwrap();
    let mut r = Draw(5);
    let (mut t, mut moves) = (0.0, Vec::<(f64, f64, f64)>::new());
    let mut before = 0.0;
    let rows = 4000;
    for i in 0..rows {
        let d = if i == 0 { 0.0 } else { r.exponential() };
        let w = 0.25 + r.uniform();
        t += d;
        m.step(&[], &[Some(0.1 * t + r.normal())], d, w);
        let level = m.level()[0];
        if i > 0 {
            moves.push((t, d, level - before));
        }
        before = level;
    }
    let share = |at: f64| 0.5f64.powf((t - at) / (4.0 * half_life));
    let moved = sum(moves.iter().map(|&(at, _, dl)| share(at) * dl));
    let clock = sum(moves.iter().map(|&(at, s, _)| share(at) * s));
    let (got, want) = (m.trend()[0], moved / clock);
    assert!((got - want).abs() < 1e-12, "{got} against {want}");
}

/// A stream of 300 rows at Poisson steps and uneven weights.
pub(super) fn arrivals(seed: u64) -> Vec<(f64, f64, f64)> {
    let mut r = Draw(seed);
    let mut t = 0.0;
    (0..300)
        .map(|i| {
            let d = if i == 0 { 0.0 } else { r.exponential() };
            t += d;
            (0.2 * t + r.normal(), d, 0.25 + r.uniform())
        })
        .collect()
}

fn bits(m: &Holt) -> [u64; 3] {
    [m.level()[0], m.trend()[0], m.w_trend[0]].map(f64::to_bits)
}

/// The trend's weight where its gain reads it: on the clock, whichever start.
fn gathered(m: &Holt) -> f64 {
    if m.cfg.fixed() {
        m.gain_w[0][1]
    } else {
        m.w_trend[0]
    }
}

/// Every start a trend is learned under, by name.
fn starts(half_life: f64) -> [(&'static str, HoltCfg); 4] {
    let [damped, heuristic, known] = fixed(half_life);
    [
        ("warm", warm(half_life)),
        ("known", known),
        ("damped", damped),
        ("heuristic", heuristic),
    ]
}

/// A row at the last row's clock, or a step after it however short, moves the
/// trend by the level's move over the clock gathered, `(l' − l)/V`, under every start: the same at a step of 0, at the shortest double,
/// on each side of `2⁻¹⁰²⁴`, whose reciprocal is the first not to be finite,
/// and at `1e-300`, where the slope over the step alone would be past `1e300`.
/// The clock gathered does not move by more than the step.
#[test]
fn a_row_at_the_last_ones_clock_or_a_moment_after_moves_the_trend_the_same() {
    let edge = f64::MIN_POSITIVE / 4.0;
    assert_eq!(NO_CLOCK.to_bits(), edge.to_bits());
    let above = f64::from_bits(edge.to_bits() + 1);
    for (what, cfg) in starts(4.0) {
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (y, d, w) in arrivals(3) {
            m.step(&[], &[Some(y)], d, w);
        }
        let (level, trend, clock) = (m.level()[0], m.trend()[0], gathered(&m));
        // A damped trend adds `φ_s` of itself over `s`, which over a short
        // step is `s·φ·ln(1/φ)/(1 − φ)`.
        let r = std::f64::consts::LN_2 / cfg.damping_half_life;
        let unit = if r > 0.0 { r.exp_m1() / r } else { 1.0 };
        for s in [0.0, 5e-324, edge, above, 1e-300, 1e-18] {
            for w in [0.5, 3.0] {
                let mut m = m.clone();
                m.step(&[], &[Some(500.0)], s, w);
                let want = unit * (m.level()[0] - level) / clock;
                let got = m.trend()[0] - trend;
                assert!(
                    want > 0.1 && (got - want).abs() < 1e-12 * want,
                    "{what}, step {s:e}, weight {w}: moved {got} against {want}"
                );
                assert!((gathered(&m) - clock).abs() <= 1e-15 * clock, "{what}");
            }
        }
        // At a weight of 0 it teaches nothing there either.
        let before = bits(&m);
        m.step(&[], &[Some(500.0)], 0.0, 0.0);
        assert_eq!(bits(&m), before, "{what}");
        assert_eq!(gathered(&m).to_bits(), clock.to_bits(), "{what}");
    }
}

/// While no clock has been gathered there is no slope to correct, so rows at
/// one clock leave the trend where it is, whatever they read; the first step
/// gives it one, and from the next row on ties move it.
#[test]
fn rows_at_one_clock_teach_a_slope_only_once_some_clock_is_behind_it() {
    let mut m = Holt::new(warm(10.0)).unwrap();
    for y in [3.0, -4.0, 9.0, 1.0] {
        m.step(&[], &[Some(y)], 0.0, 1.0);
        assert_eq!((m.trend()[0], m.w_trend[0]), (0.0, 0.0));
    }
    m.step(&[], &[Some(5.0)], 2.0, 1.0);
    let first = m.trend()[0];
    assert!(first > 0.0 && m.w_trend[0] == 2.0, "{first}");
    m.step(&[], &[Some(50.0)], 0.0, 1.0);
    assert!(m.trend()[0] > first + 1.0, "{:?}", m.trend());
    assert_eq!(m.w_trend[0], 2.0);

    // A fixed start's weight, likewise, is set by its first step of a clock:
    // under no half-life none ever is, and the start's trend stands.
    let [_, _, known] = fixed(10.0);
    let mut m = Holt::new(HoltCfg {
        trend_half_life: f64::INFINITY,
        initial_trend: vec![0.25],
        ..known
    })
    .unwrap();
    for d in [1.0, 0.0, 2.0] {
        m.step(&[], &[Some(50.0)], d, 1.0);
        assert!(m.gain_w[0][1].is_nan() && m.trend()[0] == 0.25);
    }
}

/// A first step of a millionth leaves the trend almost no clock, so that rows
/// at the next stamp move it a million times the level's move. The warm
/// start's line fit does the same of the same rows, and it is the line through
/// them: the mean at the second stamp less the first row, over the step. The
/// first whole step then outweighs that clock a million times, and the
/// forecasts after it are those of the stream whose first rows were one stamp.
/// A fixed start begins with the clock its weight is saturated at, so the
/// same rows move its trend by a share of the level's own move.
#[test]
fn ties_after_a_first_step_of_a_millionth_leave_no_mark() {
    let mut r = Draw(21);
    let ys: Vec<f64> = (0..12).map(|_| r.normal()).collect();
    let feed = |cfg: &HoltCfg, tiny: f64| {
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (i, y) in ys.iter().enumerate() {
            m.step(&[], &[Some(*y)], if i == 1 { tiny } else { 0.0 }, 1.0);
        }
        m
    };
    let mut m = feed(&warm(20.0), 1e-6);
    let line = (sum(ys[1..].iter().copied()) / 11.0 - ys[0]) / 1e-6;
    assert!(
        (m.trend()[0] / line - 1.0).abs() < 1e-6,
        "{:?} against the line's {line}",
        m.trend()
    );
    let mut tied = feed(&warm(20.0), 0.0);
    for i in 0..200 {
        let y = Some(0.1 * f64::from(i) + r.normal());
        let (a, b) = (
            m.step(&[], &[y], 1.0, 1.0).pred[0],
            tied.step(&[], &[y], 1.0, 1.0).pred[0],
        );
        assert!(i == 0 || (a - b).abs() < 1e-4, "row {i}: {a} against {b}");
    }

    let most = ys.iter().fold(0.0f64, |a, y| a.max(y.abs()));
    for (what, cfg) in &starts(20.0)[1..3] {
        let m = feed(cfg, 1e-6);
        // Its weight, `s/(1 − λ)` at its first step, is at least `h/ln 2`.
        let clock = 80.0 / std::f64::consts::LN_2;
        assert!(gathered(&m) >= clock * (1.0 - 1e-9), "{what}");
        assert!(
            m.trend()[0].abs() < 2.0 * most / clock,
            "{what}: {:?}",
            m.trend()
        );
    }
}

/// Whether nothing of a fixed start is left in a forecast, past the doubles,
/// `stamps` in and `t` of clock since the start stood. What is left of its
/// weight is `λ^t` at the level's half-life; what the level's first moves did
/// to the trend is forgotten at the trend's, the longer.
fn start_is_forgotten(cfg: &HoltCfg, stamps: usize, t: f64) -> bool {
    !cfg.fixed() || (stamps + 1) as f64 * 0.5f64.powf(t / cfg.trend_half_life) < 1e-12
}

/// Rows at one stamp are one batch: in another order within their stamps they
/// leave the same level and trend, to rounding, and so forecast every later
/// stamp alike. The warm start holds that from its first stamp. A known start
/// weighs each row by what the rows so far say of their rate, so the rows of
/// a stamp are taken in the order they come until the start is forgotten: there a forecast moves by at most 0.6 of the noise's
/// sd (0.46 at most over 400 other series), and by rounding from there. A
/// damped trend weighs the first row's move of a stamp by the clock before it
/// and the others' by none, which part as the damping over that step does:
/// the order moves its forecasts by under a twentieth of the noise for good.
/// (The heuristic start reads its first rows as values one after another.)
#[test]
fn the_order_of_rows_within_a_stamp_changes_no_later_forecast() {
    for (what, cfg) in &starts(8.0)[..3] {
        let near = if *what == "damped" { 0.05 } else { 1e-11 };
        let mut one = Holt::new(cfg.clone()).unwrap();
        let mut other = Holt::new(cfg.clone()).unwrap();
        let mut r = Draw(33);
        let (mut t, mut held) = (1.0, 0);
        for stamp in 0..400 {
            let d = if stamp == 0 {
                0.0
            } else {
                5.0 * r.exponential()
            };
            let before = start_is_forgotten(cfg, stamp, t);
            t += d;
            let ys: Vec<f64> = (0..5).map(|_| r.normal()).collect();
            let at = |k: usize| if k == 0 { d } else { 0.0 };
            let mut first = (0.0, 0.0);
            for k in 0..5 {
                let a = one.step(&[], &[Some(ys[k])], at(k), 1.0).pred[0];
                let b = other.step(&[], &[Some(ys[4 - k])], at(k), 1.0).pred[0];
                if k == 0 {
                    first = (a, b);
                }
            }
            let bound = if before { near } else { 0.6 };
            held += usize::from(before);
            assert!(
                first.0.is_nan() && first.1.is_nan() || (first.0 - first.1).abs() < bound,
                "{what}, stamp {stamp}: {first:?}"
            );
        }
        assert!(held > 80, "{what}: {held} stamps held to {near:e}");
        assert!((one.trend()[0] - other.trend()[0]).abs() < near, "{what}");
    }
}

/// Rows a billionth of a clock unit apart are forecast from as rows at one
/// stamp are, under every start and from the first stamp: nothing turns on a
/// step being 0.
#[test]
fn rows_a_moment_apart_are_as_rows_at_one_stamp() {
    for (what, cfg) in &starts(8.0)[..3] {
        let mut tied = Holt::new(cfg.clone()).unwrap();
        let mut near = Holt::new(cfg.clone()).unwrap();
        let mut r = Draw(61);
        for i in 0..600 {
            let first = i % 3 == 0;
            let d = if i > 0 && first { 2.0 } else { 0.0 };
            let y = Some(r.normal());
            // The first stamp stays one, since a warm start's first slope is
            // over the first step, however short.
            let moment = if first || i < 3 { d } else { 1e-9 };
            let a = tied.step(&[], &[y], d, 1.0).pred[0];
            let b = near.step(&[], &[y], moment, 1.0).pred[0];
            assert!(
                a.is_nan() && b.is_nan() || (a - b).abs() < 1e-7,
                "{what}, row {i}: {a} against {b}"
            );
        }
    }
}

/// A null target and a weight of 0 leave the trend and its weight alone and
/// lengthen the next step, on uneven steps as on even ones: the stream with
/// them is, to the bit, the stream without, their steps folded into the
/// next. (Steps of whole 1/64ths, so the folding rounds nothing.)
#[test]
fn a_row_not_learned_from_lengthens_the_step_the_next_slope_is_weighed_by() {
    let [damped, _, known] = fixed(6.0);
    for cfg in [warm(6.0), known, damped] {
        let mut full = Holt::new(cfg.clone()).unwrap();
        let mut thin = Holt::new(cfg).unwrap();
        let mut owed = 0.0;
        for (i, (y, d, w)) in arrivals(9).into_iter().enumerate() {
            let d = (d * 64.0).round() / 64.0;
            match i % 7 {
                3 => {
                    full.step(&[], &[None], d, w);
                    owed += d;
                }
                5 => {
                    full.step(&[], &[Some(y)], d, 0.0);
                    owed += d;
                }
                _ => {
                    full.step(&[], &[Some(y)], d, w);
                    thin.step(&[], &[Some(y)], owed + d, w);
                    owed = 0.0;
                    assert_eq!(bits(&full), bits(&thin), "row {i}");
                }
            }
        }
    }
}

/// A clock past the doubles, or a first step whose reciprocal is, leaves the
/// trend a number and the fit able to learn: a step that would take the
/// clock gathered past the largest double is not kept in it, and the first
/// slope over a step below `2⁻¹⁰²⁴` is not taken while one just above is.
#[test]
fn a_clock_out_of_range_leaves_the_trend_finite() {
    let mut m = Holt::new(warm(f64::INFINITY)).unwrap();
    m.fit_weight.clear();
    m.fit_age.clear();
    m.fit_spread.clear();
    let big = 0.6 * f64::MAX;
    m.step(&[], &[Some(0.0)], 0.0, 1.0);
    m.step(&[], &[Some(1.0)], big, 1.0);
    assert_eq!(m.w_trend[0], big);
    m.step(&[], &[Some(2.0)], big, 1.0);
    assert_eq!(m.w_trend[0], big, "no clock past the doubles is kept");
    assert!(m.trend()[0].is_finite() && m.level()[0].is_finite());

    let edge = f64::MIN_POSITIVE / 4.0;
    for (s, taken) in [(edge, false), (f64::from_bits(edge.to_bits() + 1), true)] {
        let mut m = Holt::new(warm(10.0)).unwrap();
        m.fit_weight.clear();
        m.fit_age.clear();
        m.fit_spread.clear();
        m.step(&[], &[Some(0.0)], 0.0, 1.0);
        m.step(&[], &[Some(6.0 * edge)], s, 1.0);
        assert_eq!(m.trend()[0] > 0.0, taken, "{s:e}: {:?}", m.trend());
        assert!(m.trend()[0].is_finite());
        for i in 0..200 {
            m.step(&[], &[Some(3.0 * f64::from(i))], 1.0, 1.0);
        }
        assert!((m.trend()[0] - 3.0).abs() < 0.01, "{:?}", m.trend());
    }

    // A fixed form keeps the clock it held.
    let [_, _, known] = fixed(f64::MAX);
    let mut m = Holt::new(known).unwrap();
    m.gain_w[0][1] = big;
    m.step(&[], &[Some(2.0)], big, 1.0);
    assert_eq!((m.gain_w[0][1], m.trend()[0]), (big, 0.0));
}

/// What release 2.2.0 (schema 75) would have saved of a model on rows at one
/// step `s`: the same numbers, but for the weight the trend's gain reads,
/// which it counted by rows: `w/s` of what is kept now on rows of weight `w`.
fn as_saved_by_rows(m: &Holt, s: f64, w: f64) -> State {
    let mut old = m.clone();
    if old.cfg.fixed() {
        old.gain_w[0][1] *= w / s;
        // Its rows' own share of that, from the clock unit before the first.
        let since = 1.0 + m.clock;
        old.w_trend[0] = old.gain_w[0][1] * (1.0 - 0.5f64.powf(since / m.cfg.trend_half_life));
    } else {
        old.w_trend[0] *= w / s;
    }
    let mut state = old.state();
    state.schema_version = 75;
    state
}

/// On an even clock a state whose trend weight was counted by rows goes on
/// as the model that never stopped, to rounding, whatever the clock's unit,
/// the weight, and how long it had run: in its first rows, under a half-life
/// or none, and under a known start, damped or not (a heuristic one's state is
/// read by its own clock, `heuristic_tests`); and at uneven weights (`w` 0 here)
/// once the clock before its first rows is forgotten, the next row's weight
/// read for nothing. Saved again before it has learned a row, or after one,
/// it loads as itself.
#[test]
fn a_state_that_counted_slopes_by_rows_goes_on_an_even_clock_as_if_never_stopped() {
    let [damped, _, known] = fixed(1.0);
    for (what, base) in [
        ("warm", warm(1.0)),
        ("known", known),
        ("damped", damped),
        ("no decay", warm(f64::INFINITY)),
    ] {
        for (unit, w, rows) in [
            (1.0, 1.0, 2),
            (1.0, 1.0, 300),
            (3600.0, 1.0, 3),
            (3600.0, 2.5, 40),
            (1e-3, 0.5, 700),
            (1.0, 0.0, 5000),
        ] {
            let hl = 20.0 * unit;
            let cfg = HoltCfg {
                level_half_life: hl * base.level_half_life,
                trend_half_life: hl * base.trend_half_life,
                damping_half_life: hl * base.damping_half_life,
                ..base.clone()
            };
            let mut r = Draw(11);
            let mut never = Holt::new(cfg).unwrap();
            let mut row = |i: usize| (0.1 * i as f64 + r.normal(), if i == 0 { 0.0 } else { unit });
            let weight = |i: usize| if w > 0.0 { w } else { [0.01, 3.0, 40.0][i % 3] };
            for i in 0..rows {
                let (y, d) = row(i);
                never.step(&[], &[Some(y)], d, weight(i));
            }
            // A known start stands one clock unit before its first row, so
            // on another unit its weight began at another step.
            if never.cfg.fixed() && unit != 1.0 {
                continue;
            }
            let mut loaded = Holt::restore(&as_saved_by_rows(&never, unit, weight(0))).unwrap();
            let mut again = Holt::restore(&loaded.state()).unwrap();
            assert_eq!(
                format!("{loaded:?}"),
                format!("{again:?}"),
                "{what}: saved before it has learned a row"
            );
            for i in rows..rows + 200 {
                let (y, d) = row(i);
                let want = never.step(&[], &[Some(y)], d, weight(i)).pred[0];
                let got = loaded.step(&[], &[Some(y)], d, weight(i)).pred[0];
                assert_eq!(
                    got.to_bits(),
                    again.step(&[], &[Some(y)], d, weight(i)).pred[0].to_bits()
                );
                assert!(
                    got == want || got.is_nan() && want.is_nan() || (got - want).abs() < 1e-11,
                    "{what}, unit {unit}, {rows} rows, row {i}: {got} against {want}"
                );
                again = Holt::restore(&again.state()).unwrap();
            }
        }
    }
}

/// On Poisson arrivals the same state's weight is read off the clock the fit
/// has seen and not off the steps, so it lands near the one a model of this
/// build has gathered on the same rows, whether the row after the load
/// comes at once or after a long wait.
#[test]
fn a_state_that_counted_slopes_by_rows_is_read_near_its_clock_on_arrivals() {
    for rows in [60, 3000] {
        for (seed, next) in [(1, 1e-9), (2, 1.0), (3, 30.0)] {
            let mut r = Draw(seed);
            let mut m = Holt::new(warm(20.0)).unwrap();
            let mut by_rows = 0.0;
            for i in 0..rows {
                let d = if i == 0 { 0.0 } else { r.exponential() };
                m.step(&[], &[Some(r.normal())], d, 1.0);
                if i > 0 {
                    by_rows = by_rows * 0.5f64.powf(d / 80.0) + 1.0;
                }
            }
            let mut old = m.clone();
            old.w_trend[0] = by_rows;
            let mut state = old.state();
            state.schema_version = 75;
            let mut loaded = Holt::restore(&state).unwrap();
            loaded.step(&[], &[Some(0.5)], next, 1.0);
            m.step(&[], &[Some(0.5)], next, 1.0);
            let ratio = loaded.w_trend[0] / m.w_trend[0];
            assert!(
                (0.75..1.35).contains(&ratio),
                "{rows} rows, {next}: {ratio}"
            );
        }
    }
}

/// The clock a history of even steps gathers, against its slopes summed one
/// by one, and its limit at a step of 0, met from just above and below the
/// smallest normal double the closed form is read at.
#[test]
fn the_clock_gathered_is_the_sum_of_its_steps() {
    let h = 30.0;
    let whole = h / std::f64::consts::LN_2;
    let near = |a: f64, b: f64| (a - b).abs() < 1e-14 * b;
    for (steps, s) in [(1, 2.0), (25, 2.0), (4, 90.0), (3000, 0.7)] {
        let want = sum((0..steps).map(|i| s * 0.5f64.powf(s * f64::from(i) / h)));
        let got = gathered_over(f64::from(steps) * s, s, h);
        assert!(near(got, want), "{steps} of {s}: {got} against {want}");
    }
    for s in [0.0, 5e-324, 1e-307, 1e-306, 1e-20] {
        assert!(near(gathered_over(f64::INFINITY, s, h), whole), "{s:e}");
        assert!(near(gathered_over(h, s, h), whole / 2.0), "{s:e}");
    }
}

/// With no half-life on the trend its clock is the whole history's: the line
/// fit's where the state keeps one, else its rows at the weight the level's
/// gives them, else at weight 1. Each is exact on even steps at one weight,
/// or for the last at weight 1.
#[test]
fn a_trend_that_forgets_nothing_is_put_on_the_whole_historys_clock() {
    for (level, line_fit, w) in [
        (6.0, true, 3.0),
        (6.0, false, 3.0),
        (f64::INFINITY, true, 3.0),
        (f64::INFINITY, false, 1.0),
    ] {
        let mut m = Holt::new(HoltCfg {
            level_half_life: level,
            trend_half_life: f64::INFINITY,
            ..Default::default()
        })
        .unwrap();
        for i in 0..400 {
            m.step(
                &[],
                &[Some(f64::from(i % 5))],
                if i == 0 { 0.0 } else { 2.5 },
                w,
            );
        }
        let clock = m.w_trend[0];
        assert_eq!(clock, 399.0 * 2.5);
        m.w_trend[0] = -399.0 * w;
        if !line_fit {
            m.fit_weight.clear();
            m.fit_age.clear();
            m.fit_spread.clear();
        }
        let mut tied = m.clone();
        m.put_slopes_on_the_clock(0, 2.5);
        let got = m.w_trend[0];
        assert!(
            (got / clock - 1.0).abs() < 1e-12,
            "{level}, {line_fit}: {got}"
        );
        tied.put_slopes_on_the_clock(0, 0.0);
        assert!(
            tied.w_trend[0] > 0.0,
            "a tie reads no step of 0 as no clock"
        );
    }
}

/// A trend weight that is not a number is a damaged state, refused; a
/// negative one is a weight kept by rows, and loads.
#[test]
fn a_trend_weight_that_is_not_a_number_is_refused() {
    let mut m = Holt::new(warm(5.0)).unwrap();
    for (y, d, w) in arrivals(2) {
        m.step(&[], &[Some(y)], d, w);
    }
    for (v, ok) in [(f64::NAN, false), (f64::INFINITY, false), (-3.0, true)] {
        let mut m = m.clone();
        m.w_trend[0] = v;
        assert_eq!(Holt::restore(&m.state()).is_ok(), ok, "{v}");
    }
}

/// How the rows' weights run in [`weighted_error`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Weights {
    /// Lognormal, of mean 1 and log standard deviation 1.
    Uneven,
    /// A stamp's first row a hundredth of the others'.
    LightFirst,
    /// A stamp's first row a hundred times the others'.
    HeavyFirst,
}

/// The root mean square of `pred − truth` once the start is forgotten, of a
/// level that stands still, each row's noise of variance `1/w`, on a clock of
/// two rows a stamp (`paired`) or one.
fn weighted_error(cfg: &HoltCfg, weights: Weights, paired: bool, rows: usize) -> f64 {
    let (mut squares, mut n) = (0.0, 0usize);
    for seed in 0..8 {
        let mut r = Draw(5 + 991 * seed);
        let mut m = Holt::new(cfg.clone()).unwrap();
        for i in 0..rows {
            let first = !paired || i.is_multiple_of(2);
            let d = if i > 0 && first { 1.0 } else { 0.0 };
            let w = match weights {
                Weights::Uneven => (r.normal() - 0.5).exp(),
                Weights::LightFirst => {
                    if first {
                        0.01
                    } else {
                        1.0
                    }
                }
                Weights::HeavyFirst => {
                    if first {
                        1.0
                    } else {
                        0.01
                    }
                }
            };
            let y = r.normal() / w.sqrt();
            let p = m.step(&[], &[Some(y)], d, w).pred[0];
            if i >= rows / 2 {
                squares += p * p;
                n += 1;
            }
        }
    }
    (squares / n as f64).sqrt()
}

/// Weights that say how much each row's noise is cost the forecast nothing
/// either: rows of uneven weight, and stamps shared by a light row and a
/// heavy one in either order, forecast about as well as rows of weight 1.
/// While the trend's clock was counted at the rows' weights, a light row
/// opening a stamp left a hundredth of its clock for the heavy one's move to
/// be divided by, and the forecast ran away.
#[test]
fn uneven_weights_cost_the_forecast_nothing() {
    for (what, cfg) in starts(50.0) {
        let rows = 160 * 50;
        let even = error(&cfg, Clock::Even, 0.0, rows, 8);
        for (weights, paired) in [
            (Weights::Uneven, false),
            (Weights::Uneven, true),
            (Weights::LightFirst, true),
            (Weights::HeavyFirst, true),
        ] {
            let got = weighted_error(&cfg, weights, paired, rows);
            assert!(
                got < 1.5 * even,
                "{what}, {weights:?}, paired {paired}: {got} against {even} at weight 1"
            );
        }
    }
}

/// A row of weight 2 is the row given twice at one stamp, for the trend as
/// for the level, and rows of a stamp are one batch whatever their weights:
/// under the warm start from its first stamp, and under a known one, from a
/// first stamp in common, to rounding once the start is forgotten and within a
/// third of the noise's sd before. (A warm start takes the larger of the line
/// fit's and the textbook's gain a row, so where the two cross between rows of
/// one stamp the batches part: not at this half-life and stream; by 3e-7 of
/// the trend at a half-life of 4.)
#[test]
fn a_heavier_row_is_the_row_given_more_than_once() {
    for (what, cfg) in &starts(8.0)[..2] {
        let mut once = Holt::new(cfg.clone()).unwrap();
        let mut twice = Holt::new(cfg.clone()).unwrap();
        let mut turned = Holt::new(cfg.clone()).unwrap();
        let (mut t, mut held) = (1.0, 0);
        let long = (41..47).flat_map(arrivals);
        for (i, (y, d, w)) in long.enumerate() {
            let light = 0.01 * w;
            t += d;
            if i == 0 {
                for m in [&mut once, &mut twice, &mut turned] {
                    m.step(&[], &[Some(y)], d, w);
                }
                continue;
            }
            once.step(&[], &[Some(y)], d, 2.0 * w);
            once.step(&[], &[Some(-y)], 0.0, light);
            twice.step(&[], &[Some(y)], d, w);
            twice.step(&[], &[Some(y)], 0.0, w);
            twice.step(&[], &[Some(-y)], 0.0, light);
            turned.step(&[], &[Some(-y)], d, light);
            turned.step(&[], &[Some(y)], 0.0, 2.0 * w);
            let forgotten = start_is_forgotten(cfg, i, t);
            held += usize::from(forgotten);
            let near = if forgotten { 1e-11 } else { 0.33 };
            for m in [&twice, &turned] {
                let (b, l) = (
                    (once.trend()[0] - m.trend()[0]).abs(),
                    (once.level()[0] - m.level()[0]).abs(),
                );
                assert!(b < near && l < near, "{what}, stamp {i}: {b}, {l}");
            }
        }
        assert!(held > 100, "{what}: {held} stamps held to rounding");
    }
}
