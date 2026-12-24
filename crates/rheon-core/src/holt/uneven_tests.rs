//! `holt`'s trend with noise on a clock of uneven steps: arrivals at random,
//! in bursts, and steps at a clock's resolution. A slope measured over a
//! short step is mostly the noise divided by the step, so what these hold is
//! that such a step does not throw the trend.

use super::*;
use crate::oracle::sum;

/// A uniform in `(0, 1)`, and from it the draws the tests need: seeded, and
/// the same on every platform up to the last bits of `ln` and `cos`.
struct Draw(u64);

impl Draw {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn exponential(&mut self) -> f64 {
        -self.uniform().ln()
    }

    fn normal(&mut self) -> f64 {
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
}

const UNEVEN: [Clock; 3] = [Clock::Poisson, Clock::Bursty, Clock::Tick];

fn step_of(clock: Clock, i: usize, r: &mut Draw) -> f64 {
    match clock {
        Clock::Even => 1.0,
        Clock::Poisson => r.exponential(),
        Clock::Bursty => r.exponential().powi(4) / 24.0,
        Clock::Tick if i.is_multiple_of(2) => 1e-6,
        Clock::Tick => 2.0 - 1e-6,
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

fn warm(half_life: f64) -> HoltCfg {
    HoltCfg {
        level_half_life: half_life,
        trend_half_life: 4.0 * half_life,
        ..Default::default()
    }
}

/// The fixed starts a trend is learned under: known, known and damped, and
/// the heuristic.
fn fixed(half_life: f64) -> [HoltCfg; 3] {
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
/// the level over the total clock, each step's share decayed to now and
/// weighed by its row: `Σ λ^age·w·(l' − l) / Σ λ^age·w·s`, summed here afresh
/// from the levels the model reported, on Poisson arrivals at uneven weights.
#[test]
fn the_trend_is_the_levels_move_over_the_clock_it_took() {
    let half_life = 6.0;
    let mut m = Holt::new(warm(half_life)).unwrap();
    let mut r = Draw(5);
    let (mut t, mut moves) = (0.0, Vec::<(f64, f64, f64, f64)>::new());
    let mut before = 0.0;
    let rows = 4000;
    for i in 0..rows {
        let d = if i == 0 { 0.0 } else { r.exponential() };
        let w = 0.25 + r.uniform();
        t += d;
        m.step(&[], &[Some(0.1 * t + r.normal())], d, w);
        let level = m.level()[0];
        if i > 0 {
            moves.push((t, w, d, level - before));
        }
        before = level;
    }
    let share = |at: f64| 0.5f64.powf((t - at) / (4.0 * half_life));
    let moved = sum(moves.iter().map(|&(at, w, _, dl)| share(at) * w * dl));
    let clock = sum(moves.iter().map(|&(at, w, s, _)| share(at) * w * s));
    let (got, want) = (m.trend()[0], moved / clock);
    assert!((got - want).abs() < 1e-12, "{got} against {want}");
}

/// A stream of 300 rows at Poisson steps and uneven weights.
fn arrivals(seed: u64) -> Vec<(f64, f64, f64)> {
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

/// A step the double nearest above `2⁻¹⁰²⁴` or longer is a step of the
/// clock, one at it or below is none, under every start. Over none the trend
/// holds where the line fit gives it no more; over one, however short, it
/// moves by at most the level's move at the weight it has gathered, `w·(l' −
/// l)/V`, where the slope over the step alone would be past `1e300`.
#[test]
fn a_step_too_short_to_measure_over_moves_the_trend_by_a_bounded_amount() {
    let edge = f64::MIN_POSITIVE / 4.0;
    assert_eq!(NO_CLOCK.to_bits(), edge.to_bits());
    let [damped, heuristic, known] = fixed(4.0);
    for (what, cfg) in [
        ("warm", warm(4.0)),
        ("known", known),
        ("damped", damped),
        ("heuristic", heuristic),
    ] {
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (y, d, w) in arrivals(3) {
            m.step(&[], &[Some(y)], d, w);
        }
        let before = m.trend()[0];
        let gathered = if cfg.fixed() {
            m.gain_w[0][1]
        } else {
            m.w_trend[0]
        };
        let after = |s: f64| {
            let mut m = m.clone();
            m.step(&[], &[Some(500.0)], s, 1.0);
            (m.trend()[0], m.level()[0])
        };
        // The line fit is 75 half-lives of the level old: its share of the
        // slope is below a thousandth of the textbook's, and moves a tie.
        let held = after(0.0).0;
        assert!(
            (held - before).abs() < if cfg.fixed() { 1e-300 } else { 0.1 },
            "{what}: {held} from {before}"
        );
        assert_eq!(
            after(edge).0.to_bits(),
            held.to_bits(),
            "{what}: at the edge"
        );
        for s in [f64::from_bits(edge.to_bits() + 1), 1e-300, 1e-12] {
            let (b, l) = after(s);
            // A damped trend adds `φ_s` of itself over `s`, which over a
            // short step is `s·φ·ln(1/φ)/(1 − φ)`.
            let r = std::f64::consts::LN_2 / cfg.damping_half_life;
            let unit = if r > 0.0 { r.exp_m1() / r } else { 1.0 };
            let want = unit * (l - m.level()[0]) / gathered;
            assert!(
                want > 1.0 && ((b - before) - want).abs() < 1e-3 * want,
                "{what}, step {s:e}: moved {} against {want}",
                b - before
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

/// The trend's weight past the doubles at either end leaves the trend a
/// number and the fit able to learn: a weight and a step whose product is
/// past the largest, and one below the smallest before any other is
/// gathered, where the slope itself is in range and is taken.
#[test]
fn a_slopes_weight_out_of_range_leaves_the_trend_finite() {
    let mut m = Holt::new(warm(1e250)).unwrap();
    m.step(&[], &[Some(0.0)], 0.0, 1e100);
    m.step(&[], &[Some(1e90)], 1e220, 1e100);
    assert_eq!(m.w_trend[0], 0.0, "no weight past the doubles is kept");
    let slope = m.level()[0] / 1e220;
    assert!(slope > 1e-131, "{slope:e}");
    assert!(
        (m.trend()[0] / slope - 1.0).abs() < 1e-12,
        "{:?}",
        m.trend()
    );

    // The textbook gains alone, whose first slope this is.
    let mut m = Holt::new(warm(10.0)).unwrap();
    m.fit_weight.clear();
    m.fit_age.clear();
    m.fit_spread.clear();
    m.step(&[], &[Some(0.0)], 0.0, 1e-300);
    m.step(&[], &[Some(1e-20)], 1e-20, 1e-300);
    let slope = m.level()[0] / 1e-20;
    assert!(slope > 0.4, "{slope:e}");
    assert!(
        (m.trend()[0] / slope - 1.0).abs() < 1e-12,
        "{:?}",
        m.trend()
    );
    for i in 0..200 {
        m.step(&[], &[Some(3.0 * f64::from(i))], 1.0, 1.0);
    }
    assert!((m.trend()[0] - 3.0).abs() < 0.01, "{:?}", m.trend());

    // A fixed form keeps the weight it held.
    let [_, _, known] = fixed(1e250);
    let mut m = Holt::new(known).unwrap();
    m.step(&[], &[Some(1.0)], 1.0, 1.0);
    m.gain_w[0][1] = 5.0;
    let before = m.trend()[0];
    m.step(&[], &[Some(2.0)], 1e220, 1e100);
    assert_eq!((m.gain_w[0][1], m.trend()[0]), (5.0, before));
}

/// What release 2.2.0 (schema 75) would have saved of a model on rows at one
/// step `s`: the same numbers, but for the weight the trend's gain reads,
/// which it counted by rows, so `1/s` of what is kept now.
fn as_saved_by_rows(m: &Holt, s: f64) -> State {
    let mut old = m.clone();
    if old.cfg.fixed() {
        old.gain_w[0][1] /= s;
    } else {
        old.w_trend[0] /= s;
    }
    let mut state = old.state();
    state.schema_version = 75;
    state
}

/// On an even clock at one weight a state whose trend weight was counted by
/// rows goes on as the model that never stopped, to rounding, whatever the
/// clock's unit, the weight, and how long it had run: in its first rows,
/// under a half-life or none, and under each fixed start. Saved again before
/// it has learned a row, or after one, it loads as itself.
#[test]
fn a_state_that_counted_slopes_by_rows_goes_on_an_even_clock_as_if_never_stopped() {
    let [damped, heuristic, known] = fixed(1.0);
    for (what, base) in [
        ("warm", warm(1.0)),
        ("known", known),
        ("damped", damped),
        ("heuristic", heuristic),
        ("no decay", warm(f64::INFINITY)),
    ] {
        for (unit, w, rows) in [
            (1.0, 1.0, 2),
            (1.0, 1.0, 300),
            (3600.0, 1.0, 3),
            (3600.0, 2.5, 40),
            (1e-3, 0.5, 700),
        ] {
            // A fixed start's weight is one of unit rows until it is
            // forgotten, so only unit rows read it as rows of one weight.
            let w = if base.fixed() { 1.0 } else { w };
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
            for i in 0..rows {
                let (y, d) = row(i);
                never.step(&[], &[Some(y)], d, w);
            }
            // A known start stands one clock unit before its first row, so
            // on another unit its weight began at another step.
            if never.cfg.fixed() && unit != 1.0 {
                continue;
            }
            let mut loaded = Holt::restore(&as_saved_by_rows(&never, unit)).unwrap();
            let mut again = Holt::restore(&loaded.state()).unwrap();
            assert_eq!(
                format!("{loaded:?}"),
                format!("{again:?}"),
                "{what}: saved before it has learned a row"
            );
            for i in rows..rows + 200 {
                let (y, d) = row(i);
                let want = never.step(&[], &[Some(y)], d, w).pred[0];
                let got = loaded.step(&[], &[Some(y)], d, w).pred[0];
                assert_eq!(
                    got.to_bits(),
                    again.step(&[], &[Some(y)], d, w).pred[0].to_bits()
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

/// The weight put on the clock, on each side of what it turns on: a row
/// lighter than all before it, one that outweighs them, one so much lighter
/// that its share is below a double's resolution, and no half-life with and
/// without the clock the fit has seen.
#[test]
fn a_weight_by_rows_is_put_on_the_clock_at_every_size() {
    let (h, inf) = (30.0, f64::INFINITY);
    let whole = h / std::f64::consts::LN_2;
    let near = |a: f64, b: f64| (a - b).abs() < 1e-12 * b;
    // Even steps of 2 at weight 3, 25 slopes in: `Σ 3·λ^(2i)`, and twice it.
    let rows = sum((0..25).map(|i| 3.0 * 0.5f64.powf(2.0 * f64::from(i) / h)));
    assert!(near(on_clock(rows, 3.0, 9.0, 50.0, h), 2.0 * rows));
    // The next row heavier than every one before.
    assert!(near(on_clock(2.0, 7.0, 9.0, inf, h), 2.0 * whole));
    // Lighter than their last bit.
    assert!(near(on_clock(1e30, 7.0, 9.0, inf, h), 7.0 * whole));
    assert!(near(on_clock(inf, 7.0, 9.0, inf, h), 7.0 * whole));
    // Nothing decays.
    assert_eq!(on_clock(40.0, 1.0, 9.0, 80.0, inf), 80.0);
    assert_eq!(on_clock(40.0, 1.0, 9.0, inf, inf), 360.0);
}
