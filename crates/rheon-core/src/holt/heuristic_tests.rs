//! What a heuristic start claims once it is fitted: the weight of the rows it
//! was read from, and no more. The level weighs its held rows, the trend at most
//! the clock its line spans, a seasonal value at most its phase's held visits; the fitted
//! states, the replay of the held rows and the first prediction are those of a
//! known start handed the same states.

use super::uneven_tests::{Draw, arrivals, fixed};
use super::young_tests::{Old, STREAMS};
use super::*;

const M: usize = 4;

/// `0.5^(s/h)`, by the platform's `pow` where the model's is its `exp2`.
fn left(s: f64, h: f64) -> f64 {
    0.5f64.powf(s / h)
}

/// A heuristic start with a season of 4 buckets of `bucket` clock units.
fn seasonal(season: HoltSeason, bucket: f64) -> HoltCfg {
    HoltCfg {
        level_half_life: 30.0 * bucket,
        trend_half_life: 120.0 * bucket,
        season,
        season_periods: M,
        period: M as f64 * bucket,
        seasonal_half_life: 40.0 * bucket,
        start: HoltStart::Heuristic,
        ..Default::default()
    }
}

/// `per` rows a bucket, a power of 2, at uneven weights: `(y, d, w)`.
fn rows(per: usize, seasons: usize, bucket: f64, seed: u64) -> Vec<(f64, f64, f64)> {
    let mut r = Draw(seed);
    (0..seasons * M * per)
        .map(|i| {
            let d = if i == 0 { 0.0 } else { bucket / per as f64 };
            let p = i / per % M;
            let y = 10.0 + [0.3, -0.1, -0.4, 0.2][p] + 0.02 * i as f64 + 0.3 * r.normal();
            (y, d, 0.25 + r.uniform())
        })
        .collect()
}

/// The known start handed the states the heuristic reads from `held`, a value
/// a bucket at its clock: the recursion the held rows are replayed through.
fn handed(cfg: &HoltCfg, held: &[(f64, f64)]) -> HoltCfg {
    let y: Vec<f64> = held.iter().map(|h| h.0).collect();
    let at: Vec<f64> = held.iter().map(|h| h.1).collect();
    let phase: Vec<u32> = (0..held.len())
        .map(|i| (i % cfg.season_periods.max(1)) as u32)
        .collect();
    let fit = super::ets::heuristic(
        &y,
        &phase,
        &at,
        cfg.season,
        cfg.season_periods,
        cfg.first_step(),
    );
    HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![fit.0],
        initial_trend: if cfg.trend { vec![fit.1] } else { Vec::new() },
        initial_seasonal: if cfg.season == HoltSeason::None {
            Vec::new()
        } else {
            vec![fit.2]
        },
        ..cfg.clone()
    }
}

/// The fit's own weights, from the rows it held `(clock, w)`, one lot a
/// bucket, and the recursion on from them: each update the weighted mean of
/// what the state gathered and the row, with no other gain in it.
struct Written {
    cfg: HoltCfg,
    level: f64,
    trend: f64,
    season: Vec<f64>,
    /// The weight of the rows learned, the clock the slope was read over, and
    /// each phase's rows' weight, decayed.
    rows: f64,
    span: f64,
    visits: Vec<f64>,
    last: Vec<f64>,
}

impl Written {
    fn read(m: &Holt, held: &[(f64, f64)]) -> Self {
        let cfg = m.cfg.clone();
        // The weight of the rows held up to `i`, decayed to its clock.
        let rows = |i: usize| -> f64 {
            let decayed = |r: &(f64, f64)| r.1 * left(held[i].0 - r.0, cfg.level_half_life);
            held[..=i].iter().map(decayed).sum()
        };
        let phases = cfg.season_periods;
        let by: Vec<_> = (0..phases)
            .map(|p| {
                // The replay's: begun at the first visit where a bucket's
                // share of the level's settled weight, a lot a season, does.
                let since = held[p].0 - held[0].0 + cfg.first_step();
                let level = rows(p) / (1.0 - left(since, cfg.level_half_life));
                let bucket = level * (1.0 - left(cfg.first_step(), cfg.level_half_life));
                let lam = left(cfg.span(), cfg.seasonal_half_life);
                let (mut replay, mut last) = (bucket / (1.0 - lam), held[p].0 - cfg.span());
                let (mut own, visits) = (0.0, held.iter().skip(p).step_by(phases));
                for &(at, w) in visits {
                    replay = replay * left(at - last, cfg.seasonal_half_life) + w;
                    own += w;
                    last = at;
                }
                (replay.min(own), last)
            })
            .collect();
        // The line runs through the ten values the season's moving average
        // leaves, from the third held bucket of a season of four on.
        let first = if cfg.season == HoltSeason::None {
            0
        } else {
            M / 2
        };
        let line = held[first + 9].0 - held[first].0;
        // The replay's own clock, from the settled one the known start has.
        let mut replay = f64::NAN;
        for i in 0..held.len() {
            let s = if i == 0 {
                cfg.first_step()
            } else {
                held[i].0 - held[i - 1].0
            };
            let lam = left(s, cfg.trend_half_life);
            if replay.is_nan() {
                replay = s / (1.0 - lam);
            }
            replay = lam * replay + s;
        }
        Self {
            level: m.level[0],
            trend: m.trend[0],
            season: m.season.first().cloned().unwrap_or_default(),
            rows: rows(held.len() - 1),
            span: replay.min(line),
            visits: by.iter().map(|v| v.0).collect(),
            last: by.iter().map(|v| v.1).collect(),
            cfg,
        }
    }

    /// The forecast of the row, before it is learned at phase `p`.
    fn step(&mut self, y: f64, s: f64, w: f64, at: f64, p: usize) -> f64 {
        let cfg = &self.cfg;
        let damped = cfg.damping_half_life.is_finite();
        let phi = left(1.0, cfg.damping_half_life);
        let steps = if damped {
            phi * (1.0 - phi.powf(s)) / (1.0 - phi)
        } else {
            s
        };
        let carried = self.level + steps * self.trend;
        let (pred, seen) = match cfg.season {
            HoltSeason::None => (carried, y),
            HoltSeason::Add => (carried + self.season[p], y - self.season[p]),
            HoltSeason::Mul => (carried * self.season[p], y / self.season[p]),
        };
        let held = self.rows * left(s, cfg.level_half_life);
        let level = (held * carried + w * seen) / (held + w);
        self.rows = held + w;
        let kept = if damped {
            left(s, cfg.damping_half_life)
        } else {
            1.0
        };
        let held = self.span * left(s, cfg.trend_half_life);
        let slope = kept * (level - self.level) / steps;
        self.trend = (held * kept * self.trend + s * slope) / (held + s);
        self.span = held + s;
        if cfg.season != HoltSeason::None {
            let of = if cfg.season == HoltSeason::Add {
                y - carried
            } else {
                y / carried
            };
            let held = self.visits[p] * left(at - self.last[p], cfg.seasonal_half_life);
            self.season[p] = (held * self.season[p] + w * of) / (held + w);
            self.visits[p] = held + w;
            self.last[p] = at;
        }
        self.level = level;
        pred
    }
}

/// After the start each piece is a plain weighted mean of what the held rows
/// gave it and the rows since: written out from the held rows' weights, the
/// clock the line spans and each phase's visits' weight, in every form, on uneven
/// weights, uneven steps where there is no season, and several rows a bucket.
/// Half-lives long and short beside the held rows: under a short one the
/// replay leaves the trend less clock than the line spans, and a phase less
/// than its visits weigh, and that is kept.
#[test]
fn the_fit_goes_on_from_the_rows_it_was_read_from() {
    let mut cases = Vec::new();
    for h in [1.0, 20.0] {
        let [_, plain, _] = fixed(h);
        for damping_half_life in [f64::INFINITY, 30.0] {
            cases.push((
                1,
                arrivals(5),
                HoltCfg {
                    damping_half_life,
                    ..plain.clone()
                },
            ));
        }
    }
    for season in [HoltSeason::Add, HoltSeason::Mul] {
        for damping_half_life in [f64::INFINITY, 40.0] {
            for per in [1, 4] {
                for shorter in [1.0, 20.0] {
                    let cfg = seasonal(season, 2.0);
                    cases.push((
                        per,
                        rows(per, 20, 2.0, 11),
                        HoltCfg {
                            damping_half_life,
                            level_half_life: cfg.level_half_life / shorter,
                            trend_half_life: cfg.trend_half_life / shorter,
                            seasonal_half_life: cfg.seasonal_half_life / shorter,
                            ..cfg
                        },
                    ));
                }
            }
        }
    }
    for (per, rows, cfg) in cases {
        let mut m = Holt::new(cfg.clone()).unwrap();
        let mut held: Vec<(f64, f64)> = Vec::new();
        let mut written: Option<Written> = None;
        let mut t = 0.0;
        for (i, (y, d, w)) in rows.into_iter().enumerate() {
            t += d;
            let bucket = i / per;
            let got = m.step(&[], &[Some(y)], d, w).pred[0];
            if let Some(wr) = &mut written {
                let want = wr.step(y, d, w, t, bucket % M);
                assert!(
                    (got - want).abs() < 1e-9 * want.abs().max(1.0),
                    "{per} a bucket, row {i}, {cfg:?}: {got} against {want}"
                );
                continue;
            }
            assert!(got.is_nan());
            if held.len() > bucket {
                held[bucket] = (t, held[bucket].1 + w);
            } else {
                held.push((t, w));
            }
            if !m.starting() {
                written = Some(Written::read(&m, &held));
            }
        }
        assert!(written.is_some(), "{cfg:?} was fitted");
    }
}

/// The states, the replay and the first forecast served are the known start's
/// handed the same states, to the bit, on rows of weight 1 a step apart; from
/// the second forecast on the two part, the held rows weighing less than a
/// long history would. A piece that never forgets is no weighted mean, and
/// parts nothing: with every half-life infinite they stay one model.
#[test]
fn the_first_forecast_is_the_known_starts_with_the_same_states() {
    let mut cases = vec![fixed(20.0)[1].clone()];
    for season in [HoltSeason::Add, HoltSeason::Mul] {
        for damping_half_life in [f64::INFINITY, 25.0] {
            cases.push(HoltCfg {
                damping_half_life,
                ..seasonal(season, 1.0)
            });
        }
    }
    for cfg in cases {
        for frozen in [false, true] {
            let mut cfg = cfg.clone();
            if frozen {
                cfg.level_half_life = f64::INFINITY;
                cfg.trend_half_life = f64::INFINITY;
                if cfg.season != HoltSeason::None {
                    cfg.seasonal_half_life = f64::INFINITY;
                }
            }
            let need = cfg.start_rows();
            let ys: Vec<f64> = rows(1, 30, 1.0, 4).iter().map(|r| r.0).collect();
            let held: Vec<_> = (0..need).map(|i| (ys[i], i as f64)).collect();
            let mut known = Holt::new(handed(&cfg, &held)).unwrap();
            let mut m = Holt::new(cfg.clone()).unwrap();
            let mut parted = 0;
            for (i, &y) in ys.iter().enumerate() {
                let d = if i == 0 { 0.0 } else { 1.0 };
                let a = m.step(&[], &[Some(y)], d, 1.0).pred[0];
                let b = known.step(&[], &[Some(y)], d, 1.0).pred[0];
                if i < need {
                    assert!(a.is_nan());
                } else if i == need || frozen {
                    assert_eq!(a.to_bits(), b.to_bits(), "row {i}, {cfg:?}");
                } else {
                    parted += usize::from(a != b);
                }
            }
            if !frozen {
                assert_eq!(parted, ys.len() - need - 1, "{cfg:?}");
            }
        }
    }
}

/// The error of the forecast of `l + b` over `rows` rows after the start, on
/// streams the settled recursion is the best forecast of (each innovation
/// moves the level and the trend by its own gains), under the heuristic start
/// and under the known one handed the same states: `(heuristic, known)`.
fn after_the_start(half_life: f64, rows: usize) -> (f64, f64) {
    let cfg = fixed(half_life)[1].clone();
    let need = cfg.start_rows();
    let a = 1.0 - left(1.0, cfg.level_half_life);
    let h = 1.0 - left(1.0, cfg.trend_half_life);
    let mut squares = [0.0; 2];
    for seed in 0..200 {
        let mut r = Draw(9 + 1013 * seed);
        let (mut l, mut b) = (0.0, 0.0);
        let stream: Vec<(f64, f64)> = (0..need + rows)
            .map(|_| {
                let (truth, e) = (l + b, r.normal());
                l = truth + a * e;
                b += a * h * e;
                (truth + e, truth)
            })
            .collect();
        let held: Vec<_> = (0..need).map(|i| (stream[i].0, i as f64)).collect();
        for (k, c) in [cfg.clone(), handed(&cfg, &held)].into_iter().enumerate() {
            let mut m = Holt::new(c).unwrap();
            for (i, &(y, truth)) in stream.iter().enumerate() {
                let d = if i == 0 { 0.0 } else { 1.0 };
                let p = m.step(&[], &[Some(y)], d, 1.0).pred[0];
                if i >= need {
                    squares[k] += (p - truth).powi(2);
                }
            }
        }
    }
    let n = 200.0 * rows as f64;
    ((squares[0] / n).sqrt(), (squares[1] / n).sqrt())
}

/// Where the half-lives are long beside the ten rows held, a line through ten
/// rows is a poor history, and weighed as one its error lasted for hundreds
/// of rows: weighed as ten rows, the forecast over the first three half-lives
/// is off by under half as much. Where they are short the ten rows are the
/// history, and the two agree.
#[test]
fn a_guessed_start_is_forgotten_as_a_guess() {
    for half_life in [20.0, 50.0] {
        let (ours, settled) = after_the_start(half_life, 3 * half_life as usize);
        assert!(
            ours < 0.5 * settled,
            "half-life {half_life}: {ours} against {settled}"
        );
    }
    for half_life in [1.0, 2.0] {
        let (ours, settled) = after_the_start(half_life, 30);
        assert!(
            ours < 1.01 * settled && settled < 1.1 * ours,
            "half-life {half_life}: {ours} against {settled}"
        );
    }
}

/// The same with a season, on a pattern that stands still: under half-lives
/// short beside the held rows the start loses nothing to the known one handed
/// its states, and under long ones it gains. A seasonal value is a mean of five
/// visits, and weighed by those visits decayed it was given up too soon: 8% more
/// error over the third to sixth seasons.
#[test]
fn a_seasons_guessed_start_loses_nothing_where_the_rows_held_are_the_history() {
    for (level, below) in [(0.5 * M as f64, 1.03), (8.0 * M as f64, 0.75)] {
        let cfg = HoltCfg {
            level_half_life: level,
            trend_half_life: 4.0 * level,
            seasonal_half_life: 3.0 * M as f64,
            ..seasonal(HoltSeason::Add, 1.0)
        };
        let need = cfg.start_rows();
        let a = 1.0 - left(1.0, cfg.level_half_life);
        let h = 1.0 - left(1.0, cfg.trend_half_life);
        let mut squares = [0.0; 2];
        for seed in 0..600 {
            let mut r = Draw(5 + 1013 * seed);
            let (mut l, mut b) = (0.0, 0.0);
            let stream: Vec<(f64, f64)> = (0..need + 6 * M)
                .map(|i| {
                    let (big, e) = (l + b, r.normal());
                    let truth = big + [2.0, -1.0, -2.0, 1.0][i % M];
                    l = big + a * e;
                    b += a * h * e;
                    (truth + e, truth)
                })
                .collect();
            let held: Vec<_> = (0..need).map(|i| (stream[i].0, i as f64)).collect();
            for (k, c) in [cfg.clone(), handed(&cfg, &held)].into_iter().enumerate() {
                let mut m = Holt::new(c).unwrap();
                for (i, &(y, truth)) in stream.iter().enumerate() {
                    let d = if i == 0 { 0.0 } else { 1.0 };
                    let p = m.step(&[], &[Some(y)], d, 1.0).pred[0];
                    if i >= need + 2 * M {
                        squares[k] += (p - truth).powi(2);
                    }
                }
            }
        }
        let ratio = (squares[0] / squares[1]).sqrt();
        assert!(ratio < below, "level half-life {level}: {ratio} times");
    }
}

/// The unit the clock counts in changes no forecast of a seasonal fit, whose
/// first step is a bucket. (Without a season the states stand one clock unit
/// before the first row, whatever the unit, as a known start's do.)
#[test]
fn the_clocks_unit_moves_no_forecast() {
    for season in [HoltSeason::Add, HoltSeason::Mul] {
        for per in [1, 4] {
            let mut one = Holt::new(seasonal(season, 1.0)).unwrap();
            let mut scaled = Holt::new(seasonal(season, 3600.0)).unwrap();
            for (i, (y, d, w)) in rows(per, 20, 1.0, 6).into_iter().enumerate() {
                let a = one.step(&[], &[Some(y)], d, w).pred[0];
                let b = scaled.step(&[], &[Some(y)], 3600.0 * d, w).pred[0];
                assert!(
                    a.is_nan() && b.is_nan() || (a - b).abs() < 1e-10,
                    "{season:?}, {per} a bucket, row {i}: {a} against {b}"
                );
            }
        }
    }
}

/// Only the rows the replay learned are claimed. On a falling multiplicative
/// series the carried level goes to 0 part of the way through and the guard
/// refuses buckets: a phase's weight is its learned visits' alone, and one
/// with none has no weight.
#[test]
fn a_refused_bucket_gives_its_phase_no_weight() {
    let cfg = HoltCfg {
        level_half_life: 2.0,
        trend_half_life: 3.0,
        ..seasonal(HoltSeason::Mul, 1.0)
    };
    let need = cfg.start_rows();
    let (mut none, mut mixed) = (0, 0);
    for trial in 0..400 {
        let mut r = Draw(70 + trial);
        let rate = 0.3 + 0.65 * r.uniform();
        let mut y = 1000.0;
        let ys: Vec<f64> = (0..need)
            .map(|_| {
                y *= rate * (0.8 + 0.4 * r.uniform());
                y
            })
            .collect();
        let held: Vec<_> = ys.iter().enumerate().map(|(i, &y)| (y, i as f64)).collect();
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (i, &y) in ys.iter().enumerate() {
            m.step(&[], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        if m.starting() {
            continue;
        }
        let mut twin = Holt::new(handed(&cfg, &held)).unwrap();
        let mut visits = [0.0; M];
        let mut refused = 0;
        for (i, &y) in ys.iter().enumerate() {
            twin.step(&[], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if twin.not_positive() {
                refused += 1;
                continue;
            }
            visits[i % M] += 1.0;
        }
        none += usize::from(refused == 0);
        mixed += usize::from((1..need).contains(&refused));
        for ((got, replay), visits) in m.season_w[0].iter().zip(&twin.season_w[0]).zip(visits) {
            assert!(
                got.is_nan() && visits == 0.0 || *got == visits && visits < *replay,
                "trial {trial}: {got} against {visits} visits, the replay's {replay}"
            );
        }
    }
    assert!(none > 10 && mixed > 100, "{none} {mixed}");
}

/// A phase no held row visited has nothing to claim: it stays unset, and its
/// first row, whenever it comes, sets its weight from the level's rate.
#[test]
fn a_phase_the_hold_never_saw_stays_unset() {
    let cfg = seasonal(HoltSeason::Add, 1.0);
    let mut m = Holt::new(cfg.clone()).unwrap();
    let mut fitted = false;
    for (i, (y, _, w)) in rows(1, 12, 1.0, 9).into_iter().enumerate() {
        let missing = i % M == 2;
        let y = (!missing).then_some(y);
        m.step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, w);
        if !m.starting() {
            fitted = true;
            assert!(m.season_w[0][2].is_nan());
            assert!((0..M).all(|p| p == 2 || m.season_w[0][p] > 0.0));
        }
    }
    assert!(fitted);
    let level = m.gain_w[0][0];
    m.step(&[], &[None], 1.0, 1.0);
    m.step(&[], &[None], 1.0, 1.0);
    m.step(&[], &[Some(10.0)], 1.0, 1.0);
    // Three steps after the last learned row, phase 3's before it.
    let level = level * left(3.0, cfg.level_half_life) + 1.0;
    let bucket = level * (1.0 - left(1.0, cfg.level_half_life));
    let lam = left(4.0, cfg.seasonal_half_life);
    let want = bucket / (1.0 - lam) * lam + 1.0;
    let got = m.season_w[0][2];
    assert!((got / want - 1.0).abs() < 1e-12, "{got} against {want}");
}

/// What release 2.2.0 saved of a heuristic start after `n` rows of weight `w`
/// a step apart: the states of `m`, the level's weight begun at one row of
/// weight 1 a first step, `λ^T/(1 − λ) + A`, and the trend's a count of rows.
fn saved_by_2_2_0(m: &Holt, t: f64) -> State {
    let mut old = m.clone();
    let (h, s) = (old.cfg.level_half_life, old.cfg.first_step());
    old.gain_w[0] = [
        left(t, h) / (1.0 - left(s, h)) + m.w_level[0],
        1.0 / (1.0 - left(s, old.cfg.trend_half_life)),
    ];
    old.w_trend[0] = 77.0;
    for (p, held) in old.season_w.iter_mut().flatten().enumerate() {
        // A phase's too, at weight 1 a visit; `m`'s hold its rows' own.
        let visits = t / old.cfg.span() - p as f64 / M as f64;
        let h = old.cfg.seasonal_half_life;
        *held += left(visits.floor() * old.cfg.span(), h) / (1.0 - left(old.cfg.span(), h));
    }
    let mut state = old.state();
    state.schema_version = 75;
    state
}

/// A state 2.2.0 saved holds the clock since its start in the level's weight,
/// `λ^T` of a row of weight 1 a step. While that is left, the level is read at
/// its rows' own weight and the trend over the clock since the first row; once it
/// has decayed to rounding the state is a long history and reads as one. No
/// value moves, and the first forecast after the load is the saved state's.
#[test]
fn a_state_2_2_0_saved_is_read_at_its_rows_weight() {
    let cfg = fixed(20.0)[1].clone();
    // 29 and 31 half-lives leave 1.9e-9 and 4.7e-10 of the start.
    for (n, young) in [(11, true), (60, true), (580, true), (620, false)] {
        for w in [0.01, 1.0, 1000.0] {
            let mut r = Draw(3);
            let mut m = Holt::new(cfg.clone()).unwrap();
            for i in 0..n {
                let y = Some(5.0 + r.normal());
                m.step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, w);
            }
            let state = saved_by_2_2_0(&m, n as f64);
            let ModelState::Holt(old) = &state.model else {
                unreachable!()
            };
            let mut new = Holt::restore(&state).unwrap();
            assert_eq!((&new.level, &new.trend), (&old.level, &old.trend));
            let what = format!("{n} rows of {w}");
            let (a, u) = (new.w_level[0], new.w_trend[0]);
            // The weight is a difference from one of a row of weight 1, so
            // the clock is as exact as that leaves it.
            let left_of = left(n as f64, cfg.level_half_life);
            if young && w * 1e-9 < left_of {
                assert_eq!(
                    (u, new.gain_w[0][0].to_bits()),
                    (1.0, a.to_bits()),
                    "{what}"
                );
            } else if !young {
                assert_eq!(new.gain_w[0][0].to_bits(), old.gain_w[0][0].to_bits());
                assert!((u - 1.0).abs() < 1e-6 * w.max(1.0 / w), "{what}: {u}");
            }
            // The trend's clock, set at the next row: the clock it has seen,
            // or the settled one.
            let (a, b) = (new.level[0], new.trend[0]);
            let p = new.step(&[], &[Some(5.0)], 1.0, w).pred[0];
            assert_eq!(p.to_bits(), (a + b).to_bits(), "{what}: the first forecast");
            let h = cfg.trend_half_life;
            let share = 1.0 - left((n - 1) as f64, h);
            let settled = 1.0 / (1.0 - left(1.0, h));
            let want = (if young { share } else { 1.0 }) * settled * left(1.0, h) + 1.0;
            let got = new.gain_w[0][1];
            assert!(
                (got / want - 1.0).abs() < 1e-6,
                "{what}: {got} against {want}"
            );
        }
    }
}

/// A young state on the streams the release's start was too heavy or too light
/// on, from its own recursion run from the heuristic's states: the slope's clock
/// is what its rows covered, from the first of them and not from where the
/// states stand, a clock unit before it that at sixty rows a unit is sixty rows
/// long. So the loaded state forecasts about as well as the release going on,
/// or better, where the level and the trend wander as the half-lives say.
#[test]
fn a_young_state_of_the_release_is_no_worse_off_for_the_load() {
    for (what, unit, per, w) in STREAMS {
        let step = unit / per;
        let cfg = HoltCfg {
            level_half_life: 20.0 * unit,
            trend_half_life: 80.0 * unit,
            ..fixed(1.0)[1].clone()
        };
        let a = 1.0 - left(step, cfg.level_half_life);
        let h = 1.0 - left(step, cfg.trend_half_life);
        for rows in [10, 15, 60] {
            let mut squares = [0.0; 2];
            for seed in 0..200 {
                let mut r = Draw(6 + 977 * seed);
                let (mut l, mut b) = (0.0, 0.0);
                let stream: Vec<(f64, f64)> = (0..rows + 200)
                    .map(|_| {
                        let (truth, e) = (l + b, r.normal());
                        l = truth + a * e;
                        b += a * h * e;
                        (truth + e, truth)
                    })
                    .collect();
                let held: Vec<_> = (0..10).map(|i| (stream[i].0, i as f64 * step)).collect();
                let mut old = Old::new(&handed(&cfg, &held));
                let mut new = None;
                for (i, &(y, truth)) in stream.iter().enumerate() {
                    if i == rows {
                        new = Some(Holt::restore(&old.state_under(&cfg)).unwrap());
                    }
                    let d = if i == 0 { 0.0 } else { step };
                    let theirs = old.step(Some(y), d, w);
                    let Some(m) = &mut new else { continue };
                    let ours = m.step(&[], &[Some(y)], d, w).pred[0];
                    if i == rows {
                        assert!((ours - theirs).abs() <= 1e-12 * theirs.abs(), "{what}");
                        let covered = (rows - 1) as f64 * step;
                        let share = 1.0 - left(covered, cfg.trend_half_life);
                        let lam = left(step, cfg.trend_half_life);
                        let want = share * step / (1.0 - lam) * lam + step;
                        let got = m.gain_w[0][1];
                        assert!(
                            (got / want - 1.0).abs() < 1e-6,
                            "{what}, {rows} rows: {got} against {want}"
                        );
                    }
                    squares[0] += (ours - truth) * (ours - truth);
                    squares[1] += (theirs - truth) * (theirs - truth);
                }
            }
            let [ours, theirs] = squares.map(|q| (q / 40_000.0).sqrt());
            assert!(
                ours < 1.1 * theirs,
                "{what}, saved after {rows}: {ours} against {theirs}"
            );
        }
    }
}

/// The same with a season: the phases' weights begun at one row of weight 1 a
/// visit are cut to what rows as light as these give, and kept where a bucket
/// weighs that or more, or where the state is a long history.
#[test]
fn light_rows_seasons_of_a_2_2_0_start_are_cut_at_the_load() {
    let cfg = seasonal(HoltSeason::Add, 2.0);
    for (n, w, cut) in [
        (30, 0.01, true),
        (30, 1.0, false),
        (30, 1000.0, false),
        (31 * 30, 0.01, false),
    ] {
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (y, d, _) in rows(1, n / M + 1, 2.0, 5).into_iter().take(n) {
            m.step(&[], &[Some(y)], d, w);
        }
        let state = saved_by_2_2_0(&m, 2.0 * n as f64);
        let ModelState::Holt(old) = &state.model else {
            unreachable!()
        };
        let new = Holt::restore(&state).unwrap();
        assert_eq!(new.season, old.season);
        let steady = w / (1.0 - left(8.0, cfg.seasonal_half_life));
        for (a, b) in old.season_w[0].iter().zip(&new.season_w[0]) {
            if cut {
                assert!(a > &(10.0 * b), "{n} of {w}: {a} to {b}");
                assert!((b / steady - 1.0).abs() < 1e-9, "{b} against {steady}");
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "{n} of {w}");
            }
        }
    }
}

/// What cannot be read is left: a start still holding its rows has nothing to
/// convert and claims by the new rule once fitted, and a level that never
/// forgets keeps no clock, so its state is read as it was.
#[test]
fn a_2_2_0_start_without_a_clock_is_left_as_it_was() {
    let cfg = fixed(20.0)[1].clone();
    let mut m = Holt::new(cfg.clone()).unwrap();
    for i in 0..5 {
        m.step(&[], &[Some(f64::from(i * 3 % 7))], f64::from(i.min(1)), 1.0);
    }
    let mut state = m.state();
    state.schema_version = 75;
    let mut loaded = Holt::restore(&state).unwrap();
    assert!(loaded.starting() && loaded.gain_w[0][0].is_nan());
    for i in 5..30 {
        let y = [Some(f64::from(i * 3 % 7))];
        let (a, b) = (m.step(&[], &y, 1.0, 1.0), loaded.step(&[], &y, 1.0, 1.0));
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
    }

    let mut m = Holt::new(HoltCfg {
        level_half_life: f64::INFINITY,
        ..cfg
    })
    .unwrap();
    for i in 0..30 {
        m.step(&[], &[Some(f64::from(i * 3 % 7))], f64::from(i.min(1)), 1.0);
    }
    let mut old = m.clone();
    old.gain_w[0] = [f64::INFINITY, 9.0];
    old.w_trend[0] = 77.0;
    let mut state = old.state();
    state.schema_version = 75;
    let mut loaded = Holt::restore(&state).unwrap();
    assert_eq!(
        (loaded.w_trend[0], loaded.gain_w[0][0]),
        (0.0, f64::INFINITY)
    );
    let level = loaded.level[0];
    let p = loaded.step(&[], &[Some(3.0)], 1.0, 1.0).pred[0];
    assert_eq!(loaded.level[0], p, "the level stands: {level}");
}
