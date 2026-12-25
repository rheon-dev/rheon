//! Tests of `holt`'s fixed forms of seasonal exponential smoothing (task
//! 488): each form against its definition written out, the phase read from
//! the raw clock, the starts, both sides of every threshold, rows of weight
//! 0, and a save continued to the bit. statsmodels is the oracle in
//! `tests/test_second_opinion_ets.py`.

use super::*;
use crate::ClockValue;
use crate::oracle::gamma;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

const M: usize = 4;

/// A known start of the form: one target, the level's, trend's, season's
/// and damping's half-lives given, `m = 4` over 8 clock units, so on a
/// clock of 1 each bucket holds two rows.
fn known(season: HoltSeason, trend: bool, damped: bool) -> HoltCfg {
    let seasonal = season != HoltSeason::None;
    let (one, amp) = if season == HoltSeason::Mul {
        (1.0, 0.1)
    } else {
        (0.0, 0.5)
    };
    HoltCfg {
        n_targets: 1,
        level_half_life: 3.0,
        trend_half_life: 7.0,
        min_weight: 0.0,
        trend,
        season,
        season_periods: if seasonal { M } else { 0 },
        period: if seasonal { 8.0 } else { 0.0 },
        seasonal_half_life: if seasonal { 20.0 } else { f64::INFINITY },
        damping_half_life: if damped { 9.0 } else { f64::INFINITY },
        start: HoltStart::Known,
        initial_level: vec![10.0],
        initial_trend: if trend { vec![0.3] } else { Vec::new() },
        initial_seasonal: if seasonal {
            vec![(0..M).map(|p| one + amp * (p as f64 - 1.5)).collect()]
        } else {
            Vec::new()
        },
        max_state_bytes: None,
        horizons: Vec::new(),
    }
}

const FORMS: [(HoltSeason, bool, bool); 9] = [
    (HoltSeason::None, false, false),
    (HoltSeason::None, true, false),
    (HoltSeason::None, true, true),
    (HoltSeason::Add, false, false),
    (HoltSeason::Add, true, false),
    (HoltSeason::Add, true, true),
    (HoltSeason::Mul, false, false),
    (HoltSeason::Mul, true, false),
    (HoltSeason::Mul, true, true),
];

/// A stream with steps of 1, 2, 0.5 and 3, weights of 1, 0.5, 2.5 and 0,
/// and a null target, about a rising seasonal series.
fn stream(n: usize, seed: u64) -> Vec<(Option<f64>, f64, f64)> {
    let mut s = seed;
    let mut clock = 0.0;
    (0..n)
        .map(|i| {
            let d = match i {
                0 => 0.0,
                _ if i % 7 == 3 => 2.0,
                _ if i % 11 == 5 => 0.5,
                _ if i % 13 == 8 => 3.0,
                _ => 1.0,
            };
            clock += d;
            let y = 10.0
                + 0.3 * clock
                + (clock * std::f64::consts::TAU / 8.0).sin()
                + 0.2 * lcg(&mut s);
            let w = match i % 9 {
                2 => 0.5,
                5 => 2.5,
                7 => 0.0,
                _ => 1.0,
            };
            ((i % 10 != 6).then_some(y), d, w)
        })
        .collect()
}

/// The model written out from its definitions: each update a weighted mean
/// of the state carried over the step and what the row observes: the level's
/// at `A/u`, the rows' weight since the start over the share of a settled
/// span they fill; the trend's counted by the clock, from what steps like the
/// first saturate at, `s/(1 − λ)`, `s` at most `√3/ln 2` trend half-lives; a seasonal value's of its visits' rows,
/// its weight `W` decayed and grown, starting at its first visit where rows
/// that weigh a bucket's share of the level's, one lot a season, saturate; the damped trend's slope read in the trend's units,
/// `(l' − l)·φ^s/φ_s` (M13-3); `φ_s`
/// from the platform's `powf`, not the model's `exp2`; the phase from the
/// sum of the steps. Returns each row's prediction and the final level,
/// trend and seasonal values.
fn written_out(cfg: &HoltCfg, rows: &[(Option<f64>, f64, f64)]) -> (Vec<f64>, f64, f64, Vec<f64>) {
    let half = |s: f64, h: f64| 0.5f64.powf(s / h);
    let seasonal = cfg.season != HoltSeason::None;
    let m = cfg.season_periods;
    let p_len = cfg.period;
    let mut l = cfg.initial_level[0];
    let mut b = cfg.initial_trend.first().copied().unwrap_or(0.0);
    let mut seas = cfg.initial_seasonal.first().cloned().unwrap_or_default();
    let mut at: Vec<Option<f64>> = vec![None; m];
    let mut ws = vec![f64::NAN; m];
    let (mut rows_w, mut unfilled, mut wb) = (0.0, 1.0, f64::NAN);
    let (mut clock, mut origin, mut since) =
        (0.0, None, if seasonal { p_len / m as f64 } else { 1.0 });
    let mut preds = Vec::new();
    for &(y, d, w) in rows {
        let c = clock + d;
        if origin.is_none() && w > 0.0 {
            origin = Some(c);
        }
        let p = match origin {
            Some(o) if seasonal => {
                (((c - o) * m as f64 / p_len).floor() as i64).rem_euclid(m as i64) as usize
            }
            _ => 0,
        };
        clock = c;
        let s = since + d;
        let phi_s = if cfg.damping_half_life.is_finite() {
            let phi = half(1.0, cfg.damping_half_life);
            phi * (1.0 - phi.powf(s)) / (1.0 - phi)
        } else {
            s
        };
        let big_l = l + if cfg.trend { phi_s * b } else { 0.0 };
        preds.push(match cfg.season {
            HoltSeason::None => big_l,
            HoltSeason::Add => big_l + seas[p],
            HoltSeason::Mul => big_l * seas[p],
        });
        let Some(y) = y.filter(|_| w > 0.0) else {
            since = s;
            continue;
        };
        let mean = |old: f64, new: f64, lam: f64, bucket: f64, held: &mut f64| {
            let start = if held.is_nan() {
                bucket / (1.0 - lam)
            } else {
                *held
            };
            let decayed = lam * start;
            *held = decayed + w;
            (decayed * old + w * new) / (decayed + w)
        };
        let deseason = match cfg.season {
            HoltSeason::None => y,
            HoltSeason::Add => y - seas[p],
            HoltSeason::Mul => y / seas[p],
        };
        // The level's: `A/u`, the weight of the rows since the start over
        // the share of a settled span they fill.
        let lam = half(s, cfg.level_half_life);
        rows_w = lam * rows_w + w;
        unfilled *= lam;
        let g = w * (1.0 - unfilled) / rows_w;
        let level = big_l + g * (deseason - big_l);
        if cfg.trend {
            // The level's move over the clock it took: `s` times the slope
            // `(l' − l)·φ^s/φ_s`, whose `s/φ_s` at `s = 0` is its limit.
            let phi = half(1.0, cfg.damping_half_life);
            let (kept, unit) = match (cfg.damping_half_life.is_finite(), s > 0.0) {
                (false, _) => (1.0, 1.0),
                (true, true) => (half(s, cfg.damping_half_life), s / phi_s),
                (true, false) => (1.0, (1.0 - phi) / (phi * -phi.ln())),
            };
            let lam = half(s, cfg.trend_half_life);
            let c = s.min(3f64.sqrt() / 2f64.ln() * cfg.trend_half_life);
            if wb.is_nan() && lam < 1.0 {
                wb = c / (1.0 - lam);
            }
            b *= kept;
            if !wb.is_nan() {
                let before = lam * wb;
                wb = before + c;
                // A move over no clock joins whole, as over any step of `c`.
                let counted = if s > 0.0 { c / s } else { 1.0 };
                b = (before * b + (level - l) * kept * unit * counted) / wb;
            }
        }
        if seasonal {
            let gap = at[p].map_or(p_len, |t| clock - t);
            let observed = if cfg.season == HoltSeason::Add {
                y - big_l
            } else {
                y / big_l
            };
            seas[p] = mean(
                seas[p],
                observed,
                half(gap, cfg.seasonal_half_life),
                // The share of the level's weight that goes in a bucket.
                rows_w / (1.0 - unfilled) * (1.0 - half(p_len / m as f64, cfg.level_half_life)),
                &mut ws[p],
            );
            at[p] = Some(clock);
        }
        l = level;
        since = 0.0;
    }
    (preds, l, b, seas)
}

/// The relative distance of `a` from `b`, on the scale of `b` and at least
/// 1.
fn off(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

/// Every one of the nine forms, under the known start, on an uneven clock
/// with weights, a weight of 0, nulls and several rows a bucket, against
/// its definition written out another way. The bound: each row is about 40
/// roundings and four calls to the math library, and the level, trend and
/// seasonal values contract their errors, so `γ_{60·n}` over `n` rows
/// bounds the run with room (measured, Linux x86-64: at most 1.2e-15,
/// 9.1e-4 of the bound's 1.3e-12 at 200 rows).
#[test]
fn every_form_is_its_definition_written_out() {
    let rows = stream(200, 7);
    let bound = gamma(60 * rows.len());
    for (season, trend, damped) in FORMS {
        let cfg = known(season, trend, damped);
        let (want, l, b, seas) = written_out(&cfg, &rows);
        let mut m = Holt::new(cfg).unwrap();
        for (i, &(y, d, w)) in rows.iter().enumerate() {
            let got = m.step(&[], &[y], d, w).pred[0];
            assert!(
                off(got, want[i]) <= bound,
                "{season:?} trend {trend} damped {damped}, row {i}: {got} vs {}",
                want[i]
            );
        }
        let what = format!("{season:?} trend {trend} damped {damped}");
        assert!(off(m.level()[0], l) <= bound, "{what}: level");
        assert!(off(m.trend()[0], b) <= bound, "{what}: trend");
        for (g, w) in m.seasonal(0).iter().zip(&seas) {
            assert!(off(*g, *w) <= bound, "{what}: season {g} vs {w}");
        }
    }
}

/// At a step of one clock unit and a weight of 1 every gain is the fixed
/// one to the bit, and the update is statsmodels' `ExponentialSmoothing`'s,
/// operation for operation: `α·y − α·S + (1 − α)·L` with `α = 1 − λ`.
#[test]
fn a_unit_row_takes_the_fixed_gains_to_the_bit() {
    for (season, trend, damped) in FORMS {
        let cfg = known(season, trend, damped);
        // Each gain through `black_box`: with its half-life a constant,
        // `exp2(-1/h)` is folded at compile time to the correctly rounded
        // value, where the model calls the platform's `exp2` on its config
        // (on Windows an ulp away at `h = 7`).
        let gain = |h: f64| (-(1.0 / std::hint::black_box(h))).exp2();
        let alpha = 1.0 - gain(cfg.level_half_life);
        let mut m = Holt::new(cfg.clone()).unwrap();
        // The first row is one step after the initial states: a season's
        // bucket, 2 clock units here, so step it with 2 first.
        m.since[0] = 1.0;
        let (l, b, s0) = (m.level()[0], m.trend()[0], m.seasonal(0).first().copied());
        let phi = if damped { gain(9.0) } else { 1.0 };
        let big_l = if trend { l + b * phi } else { l };
        let y = 12.5;
        m.step(&[], &[Some(y)], 0.0, 1.0);
        let want = match season {
            HoltSeason::None => alpha * y + (1.0 - alpha) * big_l,
            HoltSeason::Add => alpha * y - alpha * s0.unwrap() + (1.0 - alpha) * big_l,
            HoltSeason::Mul => alpha * y / s0.unwrap() + (1.0 - alpha) * big_l,
        };
        assert_eq!(
            m.level()[0].to_bits(),
            want.to_bits(),
            "{season:?} {trend} {damped}"
        );
        if trend {
            let beta = 1.0 - gain(7.0);
            let want_b = beta * (want - l) + (1.0 - beta) * (b * phi);
            assert_eq!(m.trend()[0].to_bits(), want_b.to_bits());
        }
    }
}

/// The phase is read from the row's raw clock, in integers on a temporal
/// clock: hourly rows over a day of 24 buckets, the steps the model decays
/// by capped at 2 hours so a gap shortens them, and every row learns the
/// bucket of its own hour of the day, whatever the steps between: on a
/// clock column the phase is anchored at the epoch (PLAN 584 M13-11), so
/// the first row, at 05:00, is phase 5, not phase 0.
#[test]
fn the_phase_is_the_raw_clocks_not_the_steps() {
    const H: i64 = 3_600_000_000_000;
    let cfg = HoltCfg {
        season: HoltSeason::Add,
        season_periods: 24,
        period: 86_400.0,
        seasonal_half_life: 86_400.0 * 3.0,
        initial_seasonal: vec![vec![0.0; 24]],
        ..known(HoltSeason::Add, true, false)
    };
    let mut m = Holt::new(cfg).unwrap();
    let start = 1_700_000_000_000_000_000i64 - 1_700_000_000_000_000_000i64 % (24 * H) + 5 * H;
    let mut last = start;
    let mut s = 3u64;
    for hour in (0..200).filter(|h| !(40..70).contains(h)) {
        let raw = start + hour * H;
        let d = (((raw - last) / H) as f64).min(2.0) * 3600.0;
        last = raw;
        let before = m.seasonal(0).to_vec();
        m.clock_next(ClockValue::Ns(raw));
        m.step(&[], &[Some(10.0 + lcg(&mut s))], d, 1.0);
        let moved: Vec<usize> = (0..24).filter(|&p| m.seasonal(0)[p] != before[p]).collect();
        assert_eq!(moved, vec![((hour + 5) % 24) as usize], "hour {hour}");
    }
}

/// The integer and the float paths of the phase, and both sides of a
/// bucket's edge: on an integer clock with `P = 10` and `m = 4` the edges
/// are at 2.5, 5 and 7.5 units, so 2 is phase 0 and 3 is phase 1 exactly;
/// a float clock reads them the same, and a period that is not a whole
/// number of an integer clock's units takes the float path.
#[test]
fn a_phase_on_each_side_of_a_buckets_edge() {
    let cfg = HoltCfg {
        period: 10.0,
        ..known(HoltSeason::Add, false, false)
    };
    let mut m = Holt::new(cfg.clone()).unwrap();
    m.origin = Some(ClockValue::I64(100));
    let ints: Vec<usize> = [100, 102, 103, 104, 105, 107, 108, 109, 110, 99, 90]
        .iter()
        .map(|&c| m.phase(ClockValue::I64(c)))
        .collect();
    assert_eq!(ints, [0, 0, 1, 1, 2, 2, 3, 3, 0, 3, 0]);
    m.origin = Some(ClockValue::F64(100.0));
    let floats: Vec<usize> = [100.0, 102.4, 102.5, 104.99, 105.0, 109.99, 110.0, 97.5]
        .iter()
        .map(|&c| m.phase(ClockValue::F64(c)))
        .collect();
    assert_eq!(floats, [0, 0, 1, 1, 2, 3, 0, 3]);
    let mut odd = Holt::new(HoltCfg { period: 2.5, ..cfg }).unwrap();
    odd.origin = Some(ClockValue::I64(0));
    let phases: Vec<usize> = (0..6).map(|c| odd.phase(ClockValue::I64(c))).collect();
    assert_eq!(
        phases,
        [0, 1, 3, 0, 2, 0],
        "P = 2.5 over 4 buckets of 0.625"
    );
}

/// A row of weight 0, and one whose weight is below the smallest normal
/// double, learns nothing: the level, trend, seasonal values and weights
/// stay, and only the clock it was handed passes.
#[test]
fn a_row_of_weight_zero_learns_nothing() {
    for w in [0.0, 1e-310] {
        for (season, trend, damped) in FORMS {
            let mut m = Holt::new(known(season, trend, damped)).unwrap();
            for (y, d, w) in stream(30, 1)
                .into_iter()
                .map(|(y, d, w)| (y, d, w.max(0.5)))
            {
                m.step(&[], &[y], d, w);
            }
            let before = m.clone();
            let step = m.step(&[], &[Some(-50.0)], 1.0, w);
            assert!(step.pred[0].is_finite(), "it is predicted");
            assert_eq!(m.level, before.level);
            assert_eq!(m.trend, before.trend);
            assert_eq!(m.season, before.season);
            assert_eq!(m.season_at, before.season_at);
            assert_eq!(m.w_level, before.w_level);
            assert_eq!(m.since[0], before.since[0] + 1.0, "its step is carried");
            assert!(!m.not_positive(), "and it is no refusal");
        }
    }
}

/// A multiplicative season divides by the target: a target of 0 is
/// predicted and not learned, and named; the smallest positive one is
/// learned. So is an update that would leave the level at 0 or below.
#[test]
fn a_multiplicative_target_of_zero_is_predicted_and_not_learned() {
    for y in [0.0, -1.0, f64::MIN_POSITIVE] {
        let mut m = Holt::new(known(HoltSeason::Mul, true, false)).unwrap();
        m.step(&[], &[Some(10.0)], 0.0, 1.0);
        let before = m.clone();
        let step = m.step(&[], &[Some(y)], 1.0, 1.0);
        assert!(step.pred[0].is_finite());
        if y > 0.0 {
            assert!(!m.not_positive(), "{y} is learned");
            assert_ne!(m.level, before.level);
        } else {
            assert!(m.not_positive(), "{y} is not learned");
            assert_eq!(m.level, before.level);
            assert_eq!(m.season, before.season);
            assert_eq!(m.since[0], 1.0);
        }
    }
    // A trend that carries the level below 0: the update is not taken.
    for (trend, taken) in [(-10.0, false), (-9.0, true)] {
        let mut m = Holt::new(HoltCfg {
            initial_trend: vec![trend],
            ..known(HoltSeason::Mul, true, false)
        })
        .unwrap();
        m.since[0] = 0.0;
        m.step(&[], &[Some(5.0)], 1.0, 1.0);
        assert_eq!(!m.not_positive(), taken, "trend {trend}");
        assert_eq!(m.level()[0] != 10.0, taken, "trend {trend}");
    }
}

/// The heuristic start holds exactly the rows its definition reads -- 10
/// without a season, else 5 seasons, raised where `m` is small -- and
/// predicts from the row after; a row it cannot hold (a null) is not
/// counted.
#[test]
fn the_heuristic_start_holds_its_rows_and_no_more() {
    let rows_for = |season: HoltSeason, m: usize| {
        HoltCfg {
            season,
            season_periods: m,
            ..HoltCfg::default()
        }
        .start_rows()
    };
    assert_eq!(rows_for(HoltSeason::None, 0), 10);
    assert_eq!(rows_for(HoltSeason::Add, 2), 12);
    assert_eq!(rows_for(HoltSeason::Add, 3), 15);
    assert_eq!(rows_for(HoltSeason::Mul, 4), 20);
    assert_eq!(rows_for(HoltSeason::Add, 12), 60);
    for (season, m) in [
        (HoltSeason::None, 0),
        (HoltSeason::Add, 3),
        (HoltSeason::Mul, 4),
    ] {
        let mut cfg = known(season, true, true);
        cfg.start = HoltStart::Heuristic;
        cfg.initial_level.clear();
        cfg.initial_trend.clear();
        cfg.initial_seasonal.clear();
        if season != HoltSeason::None {
            cfg.season_periods = m;
            cfg.period = m as f64;
        }
        let need = cfg.start_rows();
        let mut model = Holt::new(cfg).unwrap();
        let mut s = 9u64;
        let mut held = 0;
        let mut i = 0;
        while held < need {
            let null = i % 5 == 4;
            let y = (!null).then(|| 20.0 + 0.1 * i as f64 + lcg(&mut s));
            assert!(model.starting(), "row {i}: still holding");
            let pred = model
                .step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0)
                .pred[0];
            assert!(pred.is_nan(), "row {i}: no prediction while it holds");
            held += usize::from(y.is_some());
            i += 1;
        }
        assert!(!model.starting(), "{season:?}: fitted at its {need}-th row");
        let pred = model.step(&[], &[Some(20.0)], 1.0, 1.0).pred[0];
        assert!(pred.is_finite(), "{season:?}: the next row predicts");
    }
}

/// The heuristic's definition on series whose answer is known: a line
/// through the first 10 rows without a season, `1 + 2x` at `x = 1..10`;
/// with a season, a line plus a periodic term, which the centred moving
/// average over a season removes, so the seasonal values are the term's
/// offsets about their mean and the line is read off the average.
#[test]
fn the_heuristic_reads_a_line_and_a_season_exactly() {
    let y: Vec<f64> = (0..10).map(|i| 3.0 + 2.0 * i as f64).collect();
    let at: Vec<f64> = (1..=10).map(f64::from).collect();
    let (l, b, s, _) = super::ets::heuristic(&y, &[0; 10], &at, HoltSeason::None, 0, 1.0);
    assert!(
        (l - 1.0).abs() < 1e-13 && (b - 2.0).abs() < 1e-13 && s.is_empty(),
        "{l} {b}"
    );
    for m in [3usize, 4] {
        let offs: Vec<f64> = (0..m).map(|p| [1.0, -2.0, 0.5, 0.5][p]).collect();
        let mean = offs.iter().sum::<f64>() / m as f64;
        let n = 5 * m.max(3);
        let y: Vec<f64> = (0..n).map(|i| 3.0 + 2.0 * i as f64 + offs[i % m]).collect();
        let phase: Vec<u32> = (0..n).map(|i| (i % m) as u32).collect();
        let at: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let (l, b, s, _) = super::ets::heuristic(&y, &phase, &at, HoltSeason::Add, m, 1.0);
        for (p, v) in s.iter().enumerate() {
            assert!((v - (offs[p] - mean)).abs() < 1e-12, "m {m} phase {p}: {v}");
        }
        // The average's first value sits at row `⌊m/2⌋` (x = 1 there), so
        // its line is `3 + 2(⌊m/2⌋ + x − 1) + mean`.
        let first = 3.0 + 2.0 * (m / 2) as f64 + mean;
        assert!((b - 2.0).abs() < 1e-12, "m {m}: trend {b}");
        assert!(
            (l - (first - 2.0)).abs() < 1e-11,
            "m {m}: level {l} vs {}",
            first - 2.0
        );
    }
}

/// A state saved part way -- the heuristic start holding, and fitted, and
/// the known start -- loads and goes on to the bit beside the model that
/// was not saved.
#[test]
fn a_saved_state_goes_on_to_the_bit() {
    let rows = stream(120, 4);
    for (season, trend, damped) in FORMS {
        for start in [HoltStart::Known, HoltStart::Heuristic] {
            let mut cfg = known(season, trend, damped);
            if start == HoltStart::Heuristic {
                cfg.start = start;
                cfg.initial_level.clear();
                cfg.initial_trend.clear();
                cfg.initial_seasonal.clear();
            }
            for cut in [5, 60] {
                let mut a = Holt::new(cfg.clone()).unwrap();
                for &(y, d, w) in &rows[..cut] {
                    a.step(&[], &[y], d, w);
                }
                let bytes = rmp_serde::to_vec_named(&a.state()).unwrap();
                let mut b = Holt::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
                for &(y, d, w) in &rows[cut..] {
                    let (pa, pb) = (a.step(&[], &[y], d, w), b.step(&[], &[y], d, w));
                    assert_eq!(
                        pa.pred[0].to_bits(),
                        pb.pred[0].to_bits(),
                        "{season:?} {start:?} {cut}"
                    );
                }
                assert_eq!(
                    rmp_serde::to_vec_named(&a.state()).unwrap(),
                    rmp_serde::to_vec_named(&b.state()).unwrap()
                );
            }
        }
    }
}

/// A state whose seasonal values are not the config's shape is refused.
#[test]
fn a_season_of_the_wrong_shape_is_refused() {
    let m = Holt::new(known(HoltSeason::Add, true, false)).unwrap();
    for cut in ["season", "season_at"] {
        let mut s = m.state();
        let ModelState::Holt(inner) = &mut s.model else {
            unreachable!()
        };
        match cut {
            "season" => inner.season[0].pop(),
            _ => inner.season_at[0].pop(),
        };
        match Holt::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{cut}: {other:?}"),
        }
    }
}

/// Each refusal, beside the config it is the edge of.
#[test]
fn each_form_is_refused_where_it_has_no_definition() {
    let ok = |c: HoltCfg| Holt::new(c).map(|_| ()).map_err(|e| e.to_string());
    let base = known(HoltSeason::Add, true, false);
    // The warm start has no season and no damping.
    let warm = HoltCfg {
        start: HoltStart::Warm,
        initial_level: Vec::new(),
        initial_trend: Vec::new(),
        initial_seasonal: Vec::new(),
        ..base.clone()
    };
    assert!(ok(warm.clone()).unwrap_err().contains("no warm start"));
    assert!(
        ok(HoltCfg {
            season: HoltSeason::None,
            season_periods: 0,
            period: 0.0,
            seasonal_half_life: f64::INFINITY,
            ..warm.clone()
        })
        .is_ok()
    );
    // A season of 1 value, and of 2.
    let two = HoltCfg {
        season_periods: 2,
        initial_seasonal: vec![vec![0.0, 0.0]],
        ..base.clone()
    };
    assert!(ok(two.clone()).is_ok());
    assert!(
        ok(HoltCfg {
            season_periods: 1,
            initial_seasonal: vec![vec![0.0]],
            ..two
        })
        .unwrap_err()
        .contains("at least 2")
    );
    // Damping without a trend.
    let flat = HoltCfg {
        trend: false,
        initial_trend: Vec::new(),
        ..base.clone()
    };
    assert!(ok(flat.clone()).is_ok());
    assert!(
        ok(HoltCfg {
            damping_half_life: 9.0,
            ..flat
        })
        .unwrap_err()
        .contains("damping_half_life")
    );
    // An infinite half-life is a defined recursion, a gain of 0: allowed.
    assert!(
        ok(HoltCfg {
            level_half_life: f64::INFINITY,
            seasonal_half_life: f64::INFINITY,
            damping_half_life: f64::INFINITY,
            ..base.clone()
        })
        .is_ok()
    );
    // A known start's states of the wrong shape, and a factor of 0.
    assert!(
        ok(HoltCfg {
            initial_seasonal: vec![vec![0.0; 3]],
            ..base.clone()
        })
        .unwrap_err()
        .contains("initial_seasonal")
    );
    let mul = known(HoltSeason::Mul, true, false);
    assert!(ok(mul.clone()).is_ok());
    let mut zero = mul;
    zero.initial_seasonal[0][2] = 0.0;
    assert!(ok(zero).unwrap_err().contains("above 0"));
}

/// The state's size against `max_state_bytes`, on both sides: a cap of
/// exactly the bytes the season and the start's held rows take builds, a
/// byte less is refused with a message giving the bytes needed.
#[test]
fn the_state_is_held_to_its_cap_on_both_sides() {
    let cfg = HoltCfg {
        n_targets: 3,
        season: HoltSeason::Add,
        season_periods: 8760,
        period: 8760.0,
        seasonal_half_life: 1e5,
        start: HoltStart::Heuristic,
        ..HoltCfg::default()
    };
    let bytes = cfg.state_bytes();
    assert_eq!(bytes, 2048 + 3 * (91 + 27 * 8760 + 41 * 5 * 8760));
    let refused = Holt::new(cfg.clone()).map(|_| ()).unwrap_err();
    assert!(
        refused.contains(&format!("raise max_state_bytes to at least {bytes}")),
        "{refused}"
    );
    assert!(
        Holt::new(HoltCfg {
            max_state_bytes: Some(bytes),
            ..cfg.clone()
        })
        .is_ok()
    );
    assert!(
        Holt::new(HoltCfg {
            max_state_bytes: Some(bytes - 1),
            ..cfg
        })
        .is_err()
    );
    // Under the default cap, a season of a week's hours with a known start.
    let week = HoltCfg {
        season_periods: 168,
        period: 168.0,
        start: HoltStart::Known,
        initial_level: vec![0.0],
        initial_trend: vec![0.0],
        initial_seasonal: vec![vec![0.0; 168]],
        n_targets: 1,
        seasonal_half_life: 1e3,
        season: HoltSeason::Add,
        ..HoltCfg::default()
    };
    assert!(week.state_bytes() < HOLT_MAX_STATE_BYTES);
    assert!(Holt::new(week).is_ok());
}

/// A row at the clock of the last learned row teaches the level, the trend
/// and a seasonal value: the level and the value are weighted means that
/// count the row (PLAN 584 M13-4; a gain read from the step alone, `1 − λ⁰`,
/// gave the level nothing), and the trend moves with the level, up here, over
/// the clock already gathered. A level held without a trend has none.
#[test]
fn a_row_at_the_last_rows_clock_teaches_the_level_the_trend_and_the_season() {
    for (season, trend, damped) in FORMS {
        let mut m = Holt::new(known(season, trend, damped)).unwrap();
        m.step(&[], &[Some(11.0)], 0.0, 1.0);
        let before = (m.level.clone(), m.trend.clone(), m.season.clone());
        m.step(&[], &[Some(40.0)], 0.0, 1.0);
        if trend {
            assert!(m.trend[0] > before.1[0], "{season:?}: the row counts");
        } else {
            assert_eq!(m.trend, before.1, "{season:?}: no trend to teach");
        }
        assert_ne!(m.level, before.0, "{season:?}: the row counts");
        if season == HoltSeason::None {
            assert!(m.season.is_empty());
        } else {
            assert_ne!(m.season, before.2, "{season:?}: the row counts");
        }
        assert!(m.level[0].is_finite() && m.trend[0].is_finite());
    }
}

/// PLAN 584 M13-1. The heuristic start's trend is per clock unit: the same
/// hourly rows on a row clock and on a clock in seconds (every half-life
/// times 3,600, the season's period a day, its bucket an hour) give the
/// same predictions to rounding, where a slope a row stored as a slope a
/// second was 34 off on the first prediction. Without a season the
/// definition's line is read the same way: its slope a second is the slope
/// a row over 3,600.
#[test]
fn the_heuristic_start_is_the_same_on_any_clock() {
    let y: Vec<f64> = (0..10)
        .map(|i| 3.0 + 0.7 * i as f64 + [0.1, -0.2][i % 2])
        .collect();
    let rows: Vec<f64> = (1..=10).map(f64::from).collect();
    let secs: Vec<f64> = rows.iter().map(|r| r * 3600.0).collect();
    let (_, b_row, _, _) = super::ets::heuristic(&y, &[0; 10], &rows, HoltSeason::None, 0, 1.0);
    let (_, b_sec, _, _) = super::ets::heuristic(&y, &[0; 10], &secs, HoltSeason::None, 0, 1.0);
    assert!(off(b_sec * 3600.0, b_row) < 1e-12, "{b_sec} {b_row}");
    for season in [HoltSeason::Add] {
        let mut row = HoltCfg {
            n_targets: 1,
            trend: true,
            start: HoltStart::Heuristic,
            season,
            level_half_life: 20.0,
            trend_half_life: 40.0,
            ..HoltCfg::default()
        };
        if season != HoltSeason::None {
            row.season_periods = 24;
            row.period = 24.0;
            row.seasonal_half_life = 200.0;
        }
        let secs = HoltCfg {
            level_half_life: row.level_half_life * 3600.0,
            trend_half_life: row.trend_half_life * 3600.0,
            seasonal_half_life: if season == HoltSeason::None {
                f64::INFINITY
            } else {
                row.seasonal_half_life * 3600.0
            },
            period: row.period * 3600.0,
            ..row.clone()
        };
        let (mut a, mut b) = (Holt::new(row).unwrap(), Holt::new(secs).unwrap());
        let mut s = 11;
        for i in 0..400 {
            let t = i as f64;
            let y = 10.0
                + 0.05 * t
                + (t * std::f64::consts::TAU / 24.0).sin()
                + 0.3 * (lcg(&mut s) - 0.5);
            let d = if i == 0 { 0.0 } else { 1.0 };
            let pa = a.step(&[], &[Some(y)], d, 1.0).pred[0];
            let pb = b.step(&[], &[Some(y)], d * 3600.0, 1.0).pred[0];
            assert_eq!(pa.is_nan(), pb.is_nan(), "{season:?} row {i}");
            if pa.is_finite() {
                assert!(off(pa, pb) < 1e-9, "{season:?} row {i}: {pa} vs {pb}");
            }
        }
        assert!(off(b.trend()[0] * 3600.0, a.trend()[0]) < 1e-9);
    }
}

/// PLAN 584 M13-3. The damped trend is its own process at any step: a
/// noise-free damped series, `l_t = l₀ + b φ(1 − φ^t)/(1 − φ)` in clock
/// units from its known start one clock unit before the first row, is
/// predicted to rounding with every row observed, with every other target
/// null (each learned row at a step of 2), and on a clock in seconds.
#[test]
fn a_damped_trend_is_its_own_process_at_any_step() {
    for (unit, every) in [(1.0, 1usize), (1.0, 2), (3600.0, 1)] {
        let h = 4.0 * unit;
        let phi = 0.5f64.powf(1.0 / h);
        let (l0, b0) = (10.0, 2.0 / unit);
        let truth = |t: f64| l0 + b0 * phi * (1.0 - phi.powf(t)) / (1.0 - phi);
        let cfg = HoltCfg {
            n_targets: 1,
            trend: true,
            start: HoltStart::Known,
            initial_level: vec![l0],
            initial_trend: vec![b0],
            damping_half_life: h,
            level_half_life: 5.0 * unit,
            trend_half_life: 7.0 * unit,
            ..HoltCfg::default()
        };
        let mut m = Holt::new(cfg).unwrap();
        for i in 0..60 {
            let t = 1.0 + unit * i as f64;
            let y = (i % every == 0).then(|| truth(t));
            let d = if i == 0 { 0.0 } else { unit };
            let p = m.step(&[], &[y], d, 1.0).pred[0];
            assert!(
                off(p, truth(t)) < 1e-12,
                "unit {unit} every {every} row {i}: {p} vs {}",
                truth(t)
            );
        }
    }
}

/// PLAN 584 M13-10. `φ_s` is formed without the subtraction `1 − φ`: on
/// both sides of the half-life where `φ` rounds to 1, it stays near `s`
/// (the undamped limit), never `0/0`.
#[test]
fn the_damped_steps_hold_where_phi_rounds_to_one() {
    for h in [1e12, 2.6e15, 1e16, 1e17] {
        let cfg = HoltCfg {
            n_targets: 1,
            trend: true,
            start: HoltStart::Known,
            initial_level: vec![1.0],
            initial_trend: vec![1.0],
            damping_half_life: h,
            ..HoltCfg::default()
        };
        let m = Holt::new(cfg).unwrap();
        let s = 3600.0;
        let got = m.damped_steps(s);
        let r = std::f64::consts::LN_2 / h;
        // Σ_{i=1..s} φ^i ≈ s (1 − (s + 1) r / 2) for small `r`.
        let want = s * (1.0 - (s + 1.0) * r / 2.0);
        assert!(off(got, want) < 1e-12, "h {h}: {got} vs {want}");
    }
}

/// PLAN 584 M13-4. Several rows a bucket each count: under a fixed seasonal
/// form with 4 rows a bucket and noise of 1, the season's error after many
/// visits is the weighted mean's, about half of the one-row-a-bucket
/// error, where an elapsed-clock gain gave the three rows after the first
/// almost nothing (an error the same as at one row a bucket).
#[test]
fn rows_sharing_a_bucket_each_count() {
    let run = |per: usize| {
        let mut errs = 0.0;
        for seed in 0..20u64 {
            let cfg = HoltCfg {
                n_targets: 1,
                start: HoltStart::Known,
                season: HoltSeason::Add,
                season_periods: 24,
                period: 24.0,
                trend: false,
                initial_level: vec![0.0],
                initial_seasonal: vec![vec![0.0; 24]],
                level_half_life: f64::INFINITY,
                seasonal_half_life: 24.0 * 7.0,
                ..HoltCfg::default()
            };
            let mut m = Holt::new(cfg).unwrap();
            let mut s = 100 + seed;
            let truth = |p: usize| (p as f64 * std::f64::consts::TAU / 24.0).sin() * 3.0;
            for b in 0..24 * 60 {
                for r in 0..per {
                    let d = if r == 0 { 1.0 } else { 0.0 };
                    let y = truth(b % 24) + lcg(&mut s) * 3f64.sqrt();
                    let _ = (b, r);
                    m.step(&[], &[Some(y)], if b == 0 && r == 0 { 0.0 } else { d }, 1.0);
                }
            }
            let rms = (0..24)
                .map(|p| {
                    let e = m.seasonal(0)[p] - truth(p);
                    e * e
                })
                .sum::<f64>()
                / 24.0;
            errs += rms.sqrt();
        }
        errs / 20.0
    };
    let (one, four) = (run(1), run(4));
    assert!(four < 0.7 * one, "one a bucket {one}, four {four}");
}

/// A heuristic start, the trend on, a season of `m` over `period` clock
/// units, every half-life finite.
fn heuristic_cfg(season: HoltSeason, m: usize, period: f64) -> HoltCfg {
    HoltCfg {
        n_targets: 1,
        trend: true,
        start: HoltStart::Heuristic,
        season,
        season_periods: m,
        period,
        level_half_life: 5.0,
        trend_half_life: 20.0,
        seasonal_half_life: 4.0 * period,
        ..HoltCfg::default()
    }
}

/// Task 613. Rows sharing a bucket are held as one value a bucket, the
/// weighted mean of its rows, at their summed weight and the clock of its
/// last row, so the start reads one value a bucket as its definition does,
/// and starts at the first row of the bucket that completes its buckets;
/// at two rows a bucket and more it held on for good, the oldest row going.
#[test]
fn rows_sharing_a_bucket_are_held_as_one_value_a_bucket() {
    for season in [HoltSeason::Add, HoltSeason::Mul] {
        let cfg = heuristic_cfg(season, 4, 4.0);
        let need = cfg.start_rows();
        let mut model = Holt::new(cfg).unwrap();
        let mut s = 21u64;
        let mut last = 0.0;
        let mut clock = 0.0;
        let mut want: Vec<(f64, f64, f64, f64)> = Vec::new();
        let mut started_at = None;
        for k in 0..need + 3 {
            // One to three rows a bucket, a quarter of a unit apart.
            let rows = 1 + k % 3;
            let (mut swy, mut sw) = (0.0, 0.0);
            for r in 0..rows {
                let c = k as f64 + 0.25 * r as f64;
                let d = if k == 0 && r == 0 { 0.0 } else { c - clock };
                clock = c;
                let y = 20.0 + 0.3 * k as f64 + [1.0, -2.0, 0.5, 0.5][k % 4] + 0.4 * lcg(&mut s);
                let w = [1.0, 0.5, 2.0][(k + r) % 3];
                let pred = model.step(&[], &[Some(y)], d, w).pred[0];
                if started_at.is_none() {
                    assert!(pred.is_nan(), "{season:?} bucket {k} row {r}: held");
                    if !model.starting() {
                        started_at = Some((k, r));
                    }
                } else {
                    assert!(pred.is_finite(), "{season:?} bucket {k} row {r}");
                }
                swy += w * y;
                sw += w;
            }
            if k + 1 < need {
                let step = if k == 0 { f64::NAN } else { clock - last };
                want.push((swy / sw, sw, step, clock));
                let h = &model.held[0];
                assert_eq!(h.y.len(), k + 1, "{season:?}: one value a bucket");
                for (i, &(y, w, st, at)) in want.iter().enumerate() {
                    assert!(
                        off(h.y[i], y) < 1e-14,
                        "{season:?} bucket {i}: {} {y}",
                        h.y[i]
                    );
                    assert_eq!(
                        (h.w[i], h.at[i], h.phase[i] as usize),
                        (w, at, i % 4),
                        "{season:?} bucket {i}"
                    );
                    if i > 0 {
                        assert_eq!(h.step[i], st, "{season:?} bucket {i}");
                    }
                }
            }
            last = clock;
        }
        assert_eq!(started_at, Some((need - 1, 0)), "{season:?}");
    }
}

/// THY-18 (review 2026-12-05). A season whose rows leave buckets empty --
/// 7 values a week on rows from Monday to Friday, or to Saturday -- starts
/// once it holds the start's values for a season of the days it visits,
/// where the mean of no values held it off for good; each phase no value
/// reaches starts at the neutral 0 or 1 and stays there, and the start on
/// the visited phases is the definition's own on the series with the empty
/// phases taken out and the period reduced to the phases it visits, to the
/// bit.
#[test]
fn a_season_with_empty_buckets_starts_neutral_there() {
    for days in [5usize, 6] {
        for season in [HoltSeason::Add, HoltSeason::Mul] {
            let neutral = if season == HoltSeason::Add { 0.0 } else { 1.0 };
            let cfg = heuristic_cfg(season, 7, 7.0);
            // The start's values for a season of the visited days: 25 and
            // 30, where a season of 7 reads 35.
            let need = heuristic_cfg(season, days, days as f64).start_rows();
            assert_eq!(need, 5 * days);
            let mut model = Holt::new(cfg).unwrap();
            let mut s = 5u64;
            let (mut ys, mut ats, mut phases) = (Vec::new(), Vec::new(), Vec::new());
            let mut prev: Option<f64> = None;
            let mut n = 0;
            for day in 0..7 * 40 {
                if day % 7 >= days {
                    continue;
                }
                let c = day as f64;
                let y = 30.0
                    + 0.1 * c
                    + [2.0, 1.0, 0.0, -1.0, -2.0, 0.5, 0.0][day % 7]
                    + 0.3 * lcg(&mut s);
                let pred = model
                    .step(&[], &[Some(y)], prev.map_or(0.0, |p| c - p), 1.0)
                    .pred[0];
                prev = Some(c);
                n += 1;
                assert_eq!(pred.is_nan(), n <= need, "{days} {season:?} row {n}");
                if n <= need {
                    ys.push(y);
                    ats.push(c);
                    phases.push((day % 7) as u32);
                }
            }
            for p in days..7 {
                assert_eq!(model.seasonal(0)[p], neutral, "{days} {season:?} phase {p}");
            }
            let (l7, b7, s7, _) = super::ets::heuristic(&ys, &phases, &ats, season, 7, 1.0);
            let (l, b, s, _) = super::ets::heuristic(&ys, &phases, &ats, season, days, 1.0);
            assert_eq!(l7.to_bits(), l.to_bits(), "{days} {season:?}");
            assert_eq!(b7.to_bits(), b.to_bits(), "{days} {season:?}");
            assert_eq!(s7[..days], s[..], "{days} {season:?}");
            assert!(s7[days..].iter().all(|v| *v == neutral));
            let mean = s7.iter().sum::<f64>() / 7.0;
            assert!((mean - neutral).abs() < 1e-14, "{days} {season:?}: {mean}");
        }
    }
}

/// THY-18 (review 2026-12-05), the replay's first step. The fitted states
/// stand one step before the first held value, as the definition reads
/// them: rows before it without a value of the target (here 8 null rows of
/// weight 1, two seasons) do not carry its level 8 steps of trend on, so
/// from the start on the stream predicts as the same rows without them, to
/// the bit, with a season and without.
#[test]
fn the_start_stands_one_step_before_its_first_value() {
    for season in [HoltSeason::None, HoltSeason::Add] {
        let cfg = if season == HoltSeason::None {
            HoltCfg {
                start: HoltStart::Heuristic,
                level_half_life: 5.0,
                trend_half_life: 20.0,
                ..HoltCfg::default()
            }
        } else {
            heuristic_cfg(season, 4, 4.0)
        };
        let (mut a, mut b) = (Holt::new(cfg.clone()).unwrap(), Holt::new(cfg).unwrap());
        for i in 0..8 {
            a.step(&[], &[None], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let mut s = 8u64;
        let mut predicted = 0;
        for i in 0..80 {
            let y = 10.0 + 0.5 * i as f64 + [1.0, -1.0, 0.5, -0.5][i % 4] + 0.2 * lcg(&mut s);
            let pa = a.step(&[], &[Some(y)], 1.0, 1.0).pred[0];
            let pb = b
                .step(&[], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0)
                .pred[0];
            assert_eq!(
                pa.to_bits(),
                pb.to_bits(),
                "{season:?} row {i}: {pa} vs {pb}"
            );
            predicted += usize::from(pa.is_finite());
        }
        assert!(predicted > 50, "{season:?}");
    }
}

/// A hold saved before rows were joined by bucket, several rows of one
/// bucket held apart, is joined when the start next fits and holds on until
/// it has the buckets the definition reads: from there it is the hold that
/// joined as it went, to the bit.
#[test]
fn a_hold_of_rows_not_joined_is_joined_at_the_fit() {
    let cfg = heuristic_cfg(HoltSeason::Add, 4, 4.0);
    let rows: Vec<(f64, f64, f64)> = {
        let mut s = 31u64;
        (0..120)
            .map(|i| {
                let c = 0.5 * i as f64;
                let y =
                    15.0 + 0.2 * c + [1.0, -2.0, 0.5, 0.5][(c as usize) % 4] + 0.3 * lcg(&mut s);
                (y, if i == 0 { 0.0 } else { 0.5 }, [1.0, 2.0, 0.5][i % 3])
            })
            .collect()
    };
    let (mut a, mut b) = (Holt::new(cfg.clone()).unwrap(), Holt::new(cfg).unwrap());
    let cut = 17;
    let mut raw = super::ets::Held::default();
    for &(y, d, w) in &rows[..cut] {
        a.step(&[], &[Some(y)], d, w);
        let (s, at, p) = (
            b.since[0] + d,
            b.clock + d,
            b.phase(ClockValue::F64(b.clock + d)) as u32,
        );
        b.step(&[], &[Some(y)], d, w);
        raw.y.push(y);
        raw.w.push(w);
        raw.step.push(s);
        raw.at.push(at);
        raw.phase.push(p);
    }
    assert!(
        raw.y.len() > a.held[0].y.len(),
        "rows of one bucket held apart"
    );
    b.held[0] = raw;
    for (i, &(y, d, w)) in rows[cut..].iter().enumerate() {
        let (pa, pb) = (a.step(&[], &[Some(y)], d, w), b.step(&[], &[Some(y)], d, w));
        assert_eq!(
            pa.pred[0].to_bits(),
            pb.pred[0].to_bits(),
            "row {}",
            cut + i
        );
    }
    assert!(!a.starting());
    assert_eq!(
        rmp_serde::to_vec_named(&a.state()).unwrap(),
        rmp_serde::to_vec_named(&b.state()).unwrap()
    );
}

/// PLAN 584 M13-16. The state's bound holds the bytes a state writes, fresh,
/// holding the heuristic start's rows, and after a stream, every form, and
/// is not loose by more than the field names and four times the numbers.
#[test]
fn the_bound_holds_the_bytes_a_state_writes() {
    let rows = stream(150, 5);
    for (season, trend, damped) in FORMS {
        for start in [HoltStart::Known, HoltStart::Heuristic] {
            let mut cfg = known(season, trend, damped);
            if start == HoltStart::Heuristic {
                cfg.start = start;
                cfg.initial_level.clear();
                cfg.initial_trend.clear();
                cfg.initial_seasonal.clear();
            }
            let bound = cfg.state_bytes();
            let mut m = Holt::new(cfg).unwrap();
            let written = |m: &Holt| rmp_serde::to_vec_named(&m.state()).unwrap().len() as u64;
            assert!(written(&m) <= bound, "{season:?} {start:?} fresh");
            for (i, &(y, d, w)) in rows.iter().enumerate() {
                m.step(&[], &[y], d, w);
                let got = written(&m);
                assert!(
                    got <= bound,
                    "{season:?} {start:?} row {i}: {got} > {bound}"
                );
            }
            assert!(m.held.iter().all(|h| h.y.capacity() <= m.cfg.start_rows()));
        }
    }
}

/// PLAN 584 B2 (M13-4 beyond the seasonal values). Rows sharing a clock
/// each count toward the level, as toward a seasonal value: with four rows
/// a clock unit the level's error is about half that at one, where a gain
/// read from the step alone gave the three after the first nothing (the
/// same error as at one row). At one unit row a step the gain is the fixed
/// one to the bit (`a_unit_row_takes_the_fixed_gains_to_the_bit`).
#[test]
fn rows_sharing_a_clock_each_count_toward_the_level() {
    let run = |per: usize| {
        let mut errs = 0.0;
        for seed in 0..200u64 {
            let cfg = HoltCfg {
                n_targets: 1,
                start: HoltStart::Known,
                initial_level: vec![5.0],
                trend: false,
                level_half_life: 20.0,
                ..HoltCfg::default()
            };
            let mut m = Holt::new(cfg).unwrap();
            let mut s = 300 + seed;
            for t in 0..200 {
                for r in 0..per {
                    let d = if r == 0 && t > 0 { 1.0 } else { 0.0 };
                    let y = 5.0 + lcg(&mut s) * 3f64.sqrt();
                    m.step(&[], &[Some(y)], d, 1.0);
                }
            }
            errs += (m.level()[0] - 5.0).powi(2);
        }
        (errs / 200.0).sqrt()
    };
    let (one, four) = (run(1), run(4));
    assert!(four < 0.65 * one, "one a clock unit {one}, four {four}");
}

/// The heuristic start replays its held buckets through the recursion from
/// the states it gives, and a replayed bucket the guard refuses (a
/// multiplicative level that a falling trend carries to 0 or below) is not
/// learned, its step carried to the next bucket's, as a row refused after
/// the start is. So the start equals, to the bit, a model begun on the same
/// states that is fed those buckets row by row, where `step` carries a
/// refused row's clock on its own: the first bucket one step after the
/// states (a known start's `since`), each later one over its own step. A falling series, where the
/// carried level goes below 0 part of the way through the replay.
/// (`+` against `-` and `+=` against `*=`, `-=` in `Holt::fit_start`.)
#[test]
fn a_refused_replayed_bucket_carries_its_step_as_a_refused_row_does() {
    let mut s = 12345u64;
    let mut rnd = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut ended_refused, mut mid_refused) = (0, 0);
    for trial in 0..2000 {
        let m = 2 + (trial % 3);
        let cfg = HoltCfg {
            level_half_life: 0.5 + rnd() * 6.0,
            trend_half_life: 0.5 + rnd() * 6.0,
            ..heuristic_cfg(HoltSeason::Mul, m, m as f64)
        };
        let need = cfg.start_rows();
        let rate = 0.3 + rnd() * 0.65;
        let mut y = 50.0 + rnd() * 1000.0;
        let ys: Vec<f64> = (0..need)
            .map(|_| {
                let v = y;
                y *= rate * (0.8 + 0.4 * rnd());
                v
            })
            .collect();
        let mut model = Holt::new(cfg.clone()).unwrap();
        for (k, v) in ys.iter().enumerate() {
            model.step(&[], &[Some(*v)], if k == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        if !model.seen[0] {
            continue;
        }
        let phase: Vec<u32> = (0..need).map(|k| (k % m) as u32).collect();
        let at: Vec<f64> = (0..need).map(|k| k as f64).collect();
        let (level, trend, season, _) =
            super::ets::heuristic(&ys, &phase, &at, HoltSeason::Mul, m, 1.0);
        let mut twin = Holt::new(HoltCfg {
            start: HoltStart::Known,
            initial_level: vec![level],
            initial_trend: vec![trend],
            initial_seasonal: vec![season],
            ..cfg
        })
        .unwrap();
        let mut refused = Vec::new();
        for (k, v) in ys.iter().enumerate() {
            twin.step(&[], &[Some(*v)], if k == 0 { 0.0 } else { 1.0 }, 1.0);
            refused.push(twin.not_positive());
        }
        if refused[need - 1] {
            ended_refused += 1;
        } else if refused[..need - 1].iter().any(|r| *r) {
            mid_refused += 1;
        }
        assert_eq!(model.level, twin.level, "trial {trial}");
        assert_eq!(model.trend, twin.trend, "trial {trial}");
        assert_eq!(model.season, twin.season, "trial {trial}");
        assert_eq!(model.since, twin.since, "trial {trial}");
    }
    assert!(
        ended_refused > 20 && mid_refused > 2,
        "{ended_refused} {mid_refused}"
    );
}
