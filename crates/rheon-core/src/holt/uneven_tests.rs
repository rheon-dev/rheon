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
