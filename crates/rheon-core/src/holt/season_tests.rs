//! A seasonal value's weight under a known or heuristic start: at a phase's
//! first learned row, the weight one bucket carries at the rate the level has
//! seen, over the seasons a steady-state value remembers; a plain weighted
//! mean of the phase's rows from there.

use super::uneven_tests::Draw;
use super::*;

const M: usize = 4;
const P: f64 = 8.0;
/// Clock units a bucket.
const BUCKET: f64 = P / M as f64;

/// The forms a season is learned under, by name: added and a factor, each
/// known, damped and heuristic.
fn forms() -> Vec<(&'static str, HoltCfg)> {
    let mut all = Vec::new();
    for (season, names) in [
        (
            HoltSeason::Add,
            ["add known", "add damped", "add heuristic"],
        ),
        (
            HoltSeason::Mul,
            ["mul known", "mul damped", "mul heuristic"],
        ),
    ] {
        let known = seasonal(season);
        let damped = HoltCfg {
            damping_half_life: 40.0,
            ..known.clone()
        };
        let heuristic = HoltCfg {
            start: HoltStart::Heuristic,
            initial_level: Vec::new(),
            initial_trend: Vec::new(),
            initial_seasonal: Vec::new(),
            ..known.clone()
        };
        all.extend(names.into_iter().zip([known, damped, heuristic]));
    }
    all
}

fn seasonal(season: HoltSeason) -> HoltCfg {
    let pattern = |p: usize| [0.3, -0.1, -0.4, 0.2][p];
    HoltCfg {
        level_half_life: 20.0,
        trend_half_life: 80.0,
        season,
        season_periods: M,
        period: P,
        seasonal_half_life: 30.0,
        start: HoltStart::Known,
        initial_level: vec![10.0],
        initial_trend: vec![0.0],
        initial_seasonal: vec![
            (0..M)
                .map(|p| match season {
                    HoltSeason::Mul => 1.0 + pattern(p) / 10.0,
                    _ => pattern(p),
                })
                .collect(),
        ],
        ..Default::default()
    }
}

/// `per` rows a bucket, a power of 2 so that no step rounds across a bucket's
/// edge, for `seasons` seasons at uneven weights: `(y, d, w)`.
fn rows(per: usize, seasons: usize, seed: u64) -> Vec<(f64, f64, f64)> {
    let mut r = Draw(seed);
    (0..seasons * M * per)
        .map(|i| {
            let d = if i == 0 { 0.0 } else { BUCKET / per as f64 };
            let phase = i / per % M;
            let y = 10.0 + [0.3, -0.1, -0.4, 0.2][phase] + 0.3 * r.normal();
            (y, d, 0.25 + r.uniform())
        })
        .collect()
}

fn sat(s: f64, h: f64) -> f64 {
    1.0 / (1.0 - 0.5f64.powf(s / h))
}

/// Every weight times a constant changes no forecast in any form, one row a
/// bucket or several.
#[test]
fn the_weights_times_a_constant_move_no_seasonal_forecast() {
    for (what, cfg) in forms() {
        for per in [1, 4] {
            for by in [2.0, 1e6, 1e-3] {
                let mut one = Holt::new(cfg.clone()).unwrap();
                let mut scaled = Holt::new(cfg.clone()).unwrap();
                let mut served = 0;
                for (i, (y, d, w)) in rows(per, 30, 3).into_iter().enumerate() {
                    let a = one.step(&[], &[Some(y)], d, w).pred[0];
                    let b = scaled.step(&[], &[Some(y)], d, by * w).pred[0];
                    served += usize::from(a.is_finite());
                    assert!(
                        a.is_nan() && b.is_nan() || (a - b).abs() < 1e-10,
                        "{what}, {per} a bucket, times {by}, row {i}: {a} against {b}"
                    );
                }
                assert!(served >= 80, "{what}: {served} rows served");
            }
        }
    }
}

/// At a phase's first learned row its weight is the bucket's at the level's
/// rate, over the seasons remembered, and a weighted mean goes on from it:
/// written out beside the model from the level's weight it reports. A phase
/// whose first rows are null or of weight 0 reads at its first learned one.
#[test]
fn a_phases_weight_begins_at_the_levels_rate() {
    let cfg = seasonal(HoltSeason::Add);
    let (hl, hs) = (cfg.level_half_life, cfg.seasonal_half_life);
    let mut m = Holt::new(cfg).unwrap();
    let mut want = [f64::NAN; M];
    let mut at = [f64::NAN; M];
    let mut t = 0.0;
    for (i, (y, d, w)) in rows(4, 12, 8).into_iter().enumerate() {
        let p = i / 4 % M;
        t += d;
        let (y, w) = match i {
            4 => (None, w),
            5 => (Some(y), 0.0),
            _ => (Some(y), w),
        };
        m.step(&[], &[y], d, w);
        if i == 4 || i == 5 {
            assert!(m.season_w[0][p].is_nan(), "row {i} taught nothing");
            continue;
        }
        let first = want[p].is_nan();
        let start = if first {
            m.gain_w[0][0] * (1.0 - 0.5f64.powf(BUCKET / hl)) * sat(P, hs)
        } else {
            want[p]
        };
        let gap = if first { P } else { t - at[p] };
        want[p] = start * 0.5f64.powf(gap / hs) + w;
        at[p] = t;
        let got = m.season_w[0][p];
        assert!(
            (got / want[p] - 1.0).abs() < 1e-12,
            "row {i}: {got} against {}",
            want[p]
        );
    }
}

/// One row of weight 1 a bucket is the constant gain, to the bit: each phase's
/// weight is `1/(1 − λ)` at its first visit and stays it, though the level's
/// `(1/a)·a` is not always 1 in doubles. A step or a weight off that leaves
/// the constant.
#[test]
fn one_row_of_weight_one_a_bucket_keeps_the_constant_weight() {
    let mut off_one = 0;
    for hl in [3.0, 7.0, 20.0, 41.0, 49.0, 98.0, 103.0] {
        let cfg = HoltCfg {
            level_half_life: hl,
            ..seasonal(HoltSeason::Add)
        };
        let a = 1.0 - decay_over(BUCKET, hl);
        off_one += usize::from((1.0 / a) * a != 1.0);
        let a = 1.0 - decay_over(P, cfg.seasonal_half_life);
        let steady = (1.0 / a).to_bits();
        let mut m = Holt::new(cfg.clone()).unwrap();
        for (i, (y, d, _)) in rows(1, 5, 4).into_iter().enumerate() {
            m.step(&[], &[Some(y)], d, 1.0);
            assert_eq!(m.season_w[0][i % M].to_bits(), steady, "{hl}, row {i}");
        }
        let mut m = Holt::new(cfg).unwrap();
        m.step(&[], &[Some(9.0)], 0.0, 2.0);
        assert!((m.season_w[0][0] / (2.0 / a) - 1.0).abs() < 1e-12, "{hl}");
    }
    assert!(off_one > 0, "some level's reciprocal must round");
}

/// Where the level's weight says nothing of the rows' rate, a phase's first
/// row sets its own unit and the first gain is `1 − λ` at any weight: with no
/// level half-life, with one so long that a bucket decays nothing though the
/// clock before the row does, and not where a bucket decays something.
#[test]
fn a_level_with_no_rate_leaves_the_phase_its_own_unit() {
    for (hl, d, own) in [
        (f64::INFINITY, 0.0, true),
        (4e16, 8.0, true),
        (1e4, 0.0, false),
    ] {
        let mut m = Holt::new(HoltCfg {
            level_half_life: hl,
            trend: false,
            initial_trend: Vec::new(),
            ..seasonal(HoltSeason::Add)
        })
        .unwrap();
        // The first row at weight 5; its own unit makes the gain `1 − λ_s`.
        m.step(&[], &[Some(9.0)], d, 5.0);
        let p = m.phase(crate::ClockValue::F64(m.clock));
        let got = m.season_w[0][p];
        let steady = 5.0 * sat(P, 30.0);
        assert!((got / steady - 1.0).abs() < 1e-9, "{hl:e}: {got}");
        // A second phase's at weight 1: its own unit, or the level's rate,
        // which the row before it still sets.
        m.step(&[], &[Some(9.0)], BUCKET, 1.0);
        let q = (p + 1) % M;
        let got = m.season_w[0][q] / sat(P, 30.0);
        assert_eq!((got - 1.0).abs() < 1e-9, own, "{hl:e}: {got}");
        assert!(m.level()[0].is_finite() && m.season[0].iter().all(|v| v.is_finite()));
    }
}

/// With no seasonal half-life a phase's weight has no end: the values stand
/// where they start and nothing is a NaN, whatever the level's holds.
#[test]
fn without_a_seasonal_half_life_the_values_stand() {
    for hl in [20.0, f64::INFINITY] {
        for w in [1.0, 0.3] {
            let cfg = HoltCfg {
                level_half_life: hl,
                seasonal_half_life: f64::INFINITY,
                ..seasonal(HoltSeason::Mul)
            };
            let mut m = Holt::new(cfg.clone()).unwrap();
            for (y, d, _) in rows(2, 6, 6) {
                let p = m.step(&[], &[Some(y)], d, w).pred[0];
                assert!(p.is_finite());
            }
            assert_eq!(m.season, cfg.initial_seasonal, "{hl}, {w}");
        }
    }
}

/// Rows of one bucket are a weighted mean, from the phase's second stamp on:
/// their order, and a row of weight 2 against the row twice, move its value
/// only by rounding. (The level is held, by no half-life, so what is seen is
/// the season's own.)
#[test]
fn a_buckets_rows_are_one_batch() {
    let cfg = HoltCfg {
        level_half_life: f64::INFINITY,
        trend: false,
        initial_trend: Vec::new(),
        ..seasonal(HoltSeason::Add)
    };
    let mut ms: [Holt; 3] = std::array::from_fn(|_| Holt::new(cfg.clone()).unwrap());
    let mut r = Draw(15);
    for bucket in 0..80 {
        let d = if bucket == 0 { 0.0 } else { BUCKET };
        let (a, b) = (Some(10.0 + r.normal()), Some(10.0 + r.normal()));
        let (v, w) = (r.uniform(), 5.0 * r.uniform());
        // The first season opens every phase alike.
        let turned = bucket >= M;
        ms[0].step(&[], &[a], d, 2.0 * v);
        ms[0].step(&[], &[b], 0.0, w);
        let (first, second) = if turned {
            ((b, w), (a, 2.0 * v))
        } else {
            ((a, 2.0 * v), (b, w))
        };
        ms[1].step(&[], &[first.0], d, first.1);
        ms[1].step(&[], &[second.0], 0.0, second.1);
        if turned {
            ms[2].step(&[], &[a], d, v);
            ms[2].step(&[], &[a], 0.0, v);
        } else {
            ms[2].step(&[], &[a], d, 2.0 * v);
        }
        ms[2].step(&[], &[b], 0.0, w);
        for m in &ms[1..] {
            for (x, y) in ms[0].season[0].iter().zip(&m.season[0]) {
                assert!((x - y).abs() < 1e-11, "bucket {bucket}: {x} against {y}");
            }
        }
    }
}

/// A row the multiplicative guard refuses commits nothing, a phase's first
/// among them: the weight stays unset, the level's as it was, and the next
/// row it learns reads the rate then.
#[test]
fn a_refused_first_row_reads_nothing() {
    let mut m = Holt::new(HoltCfg {
        initial_trend: vec![-6.0],
        ..seasonal(HoltSeason::Mul)
    })
    .unwrap();
    // The trend carries the level below 0 by the first row, two units on.
    let before = (m.w_level.clone(), m.w_trend.clone(), m.level.clone());
    m.step(&[], &[Some(9.0)], 0.0, 3.0);
    assert!(m.not_positive());
    assert_eq!(
        (m.w_level.clone(), m.w_trend.clone(), m.level.clone()),
        before
    );
    assert!(m.gain_w[0][0].is_nan() && m.season_w[0].iter().all(|w| w.is_nan()));
    m.trend[0] = 0.0;
    m.step(&[], &[Some(9.0)], BUCKET, 3.0);
    assert!(!m.not_positive() && m.season_w[0][1].is_finite());
    assert!(m.season_w[0][0].is_nan(), "the refused row's phase waits");
}

/// Each target reads its own level's rate: two targets, one with nulls, are to
/// the bit two models of one target each.
#[test]
fn two_targets_read_their_own_rates() {
    for (what, cfg) in forms() {
        let twice = |v: &Vec<f64>| v.iter().chain(v).copied().collect::<Vec<_>>();
        let mut both = Holt::new(HoltCfg {
            n_targets: 2,
            initial_level: twice(&cfg.initial_level),
            initial_trend: twice(&cfg.initial_trend),
            initial_seasonal: cfg
                .initial_seasonal
                .iter()
                .chain(&cfg.initial_seasonal)
                .cloned()
                .collect(),
            ..cfg.clone()
        })
        .unwrap();
        let mut alone = [Holt::new(cfg.clone()).unwrap(), Holt::new(cfg).unwrap()];
        for (i, (y, d, w)) in rows(4, 25, 12).into_iter().enumerate() {
            let ys = [Some(y), (i > 7 && i % 5 != 2).then_some(1.5 * y)];
            let got = both.step(&[], &ys, d, w).pred;
            for (j, m) in alone.iter_mut().enumerate() {
                let want = m.step(&[], &[ys[j]], d, w).pred[0];
                assert_eq!(got[j].to_bits(), want.to_bits(), "{what}, row {i}, {j}");
            }
        }
    }
}

/// A state 2.2.0 saved: every learned phase's weight as if it had begun at one
/// row of weight 1 a visit, `λ^T/(1 − λ)` more than its rows; `unseen` phases
/// not learned.
fn saved_by_2_2_0(cfg: &HoltCfg, w: f64, per: usize, seasons: usize, skip: Option<usize>) -> State {
    let mut m = Holt::new(cfg.clone()).unwrap();
    let mut own = [0.0; M];
    let mut seen = [false; M];
    let mut t = 0.0;
    let mut last = [0.0; M];
    let mut first = [0.0; M];
    for (i, (y, d, _)) in rows(per, seasons, 5).into_iter().enumerate() {
        let p = i / per % M;
        t += d;
        let y = (Some(p) != skip).then_some(y);
        m.step(&[], &[y], d, w);
        if y.is_some() {
            if !seen[p] {
                (seen[p], first[p]) = (true, t - P);
            }
            own[p] = own[p] * 0.5f64.powf((t - last[p]) / cfg.seasonal_half_life) + w;
            last[p] = t;
        }
    }
    let ModelState::Holt(mut old) = m.state().model else {
        unreachable!()
    };
    if (w, per, skip) != (1.0, 1, None) {
        let since = |at: f64, h: f64| 0.5f64.powf(at / h);
        let t_level = BUCKET + t - old.since[0];
        old.gain_w[0][0] =
            since(t_level, cfg.level_half_life) * sat(BUCKET, cfg.level_half_life) + old.w_level[0];
        for p in 0..M {
            if seen[p] {
                old.season_w[0][p] = since(last[p] - first[p], cfg.seasonal_half_life)
                    * sat(P, cfg.seasonal_half_life)
                    + own[p];
            }
        }
    }
    old.w_trend[0] = 9.0;
    let mut state = State::new(ModelState::Holt(old));
    state.schema_version = 75;
    state
}

/// The load cuts a known start's seasonal weights to what the new definition
/// begins them at, where the level's rows weigh less than one of weight 1 a
/// bucket, the start 2.2.0 gave them: light rows' seasons had stood still.
/// Rows of weight 1 a bucket keep every bit, heavier ones or several a bucket
/// keep theirs, a phase not yet learned stays unset, and a heuristic start
/// keeps its own. No level, trend or value moves.
#[test]
fn a_known_starts_heavy_seasonal_weights_are_cut_at_the_load() {
    let known = seasonal(HoltSeason::Add);
    let heuristic = forms()[2].1.clone();
    for (what, cfg, w, per, skip, cut) in [
        ("light rows", &known, 0.001, 1, None, true),
        (
            "light rows, a phase unseen",
            &known,
            0.001,
            1,
            Some(2),
            true,
        ),
        ("four light rows a bucket", &known, 0.1, 4, None, true),
        ("one of weight 1", &known, 1.0, 1, None, false),
        ("four of weight 1", &known, 1.0, 4, None, false),
        ("heavy rows", &known, 1000.0, 1, None, false),
        ("light rows, heuristic", &heuristic, 0.001, 1, None, false),
    ] {
        let state = saved_by_2_2_0(cfg, w, per, 8, skip);
        let ModelState::Holt(old) = &state.model else {
            unreachable!()
        };
        let new = Holt::restore(&state).unwrap();
        assert_eq!(
            (&new.level, &new.trend, &new.season),
            (&old.level, &old.trend, &old.season)
        );
        let most = new.gain_w[0][0]
            * (1.0 - 0.5f64.powf(BUCKET / cfg.level_half_life))
            * sat(P, cfg.seasonal_half_life);
        for p in 0..M {
            let (a, b) = (old.season_w[0][p], new.season_w[0][p]);
            if Some(p) == skip {
                assert!(a.is_nan() && b.is_nan(), "{what}: unseen");
            } else if cut {
                assert!(
                    a > 1.2 * b && (b / most - 1.0).abs() < 1e-12,
                    "{what}: {a} to {b}"
                );
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "{what}: kept");
            }
        }
    }
}
