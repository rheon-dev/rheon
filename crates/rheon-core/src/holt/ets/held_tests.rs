//! The heuristic start's hold: rows of one bucket joined into one, the
//! buckets a start needs when a season has phases no row reaches, and the
//! half a season that makes a bucket.

use super::*;

fn held(rows: &[(f64, f64, f64, u32)]) -> Held {
    let mut h = Held::with_capacity(rows.len());
    for &(y, w, step, phase) in rows {
        h.y.push(y);
        h.w.push(w);
        h.step.push(step);
        h.at.push(h.at.len() as f64);
        h.phase.push(phase);
    }
    h
}

/// A model of season `m` whose start reads `start_rows_of(m)` values.
fn model(season: HoltSeason, m: usize) -> Holt {
    Holt::new(HoltCfg {
        n_targets: 1,
        start: HoltStart::Heuristic,
        season,
        season_periods: m,
        period: m as f64,
        level_half_life: 5.0,
        trend_half_life: 20.0,
        seasonal_half_life: if season == HoltSeason::None {
            f64::INFINITY
        } else {
            4.0 * m as f64
        },
        ..HoltCfg::default()
    })
    .unwrap()
}

#[test]
fn a_season_is_half_its_span_and_none_without_one() {
    assert_eq!(model(HoltSeason::Add, 4).season_half(), Some(2.0));
    assert_eq!(model(HoltSeason::Mul, 7).season_half(), Some(3.5));
    assert_eq!(model(HoltSeason::None, 0).season_half(), None);
}

/// Rows of the last bucket's phase less than half a season after it join
/// it, at their weighted mean and summed weight; no others do.
#[test]
fn rows_join_a_bucket_only_in_its_phase_and_within_half_a_season() {
    let half = Some(0.5);
    // Two rows of one phase 0.25 apart: one bucket at the weighted mean.
    let h = held(&[(2.0, 1.0, 0.0, 3), (6.0, 3.0, 0.25, 3)]).joined(half, 8);
    assert_eq!(
        (h.y.clone(), h.w.clone(), h.step.clone()),
        (vec![5.0], vec![4.0], vec![0.25])
    );
    assert_eq!(h.phase, vec![3]);
    // At exactly half a season, in another phase, or with no season: apart.
    for rows in [
        [(2.0, 1.0, 0.0, 3), (6.0, 3.0, 0.5, 3)],
        [(2.0, 1.0, 0.0, 3), (6.0, 3.0, 0.25, 4)],
        [(2.0, 1.0, 0.0, 3), (6.0, 3.0, 0.75, 3)],
    ] {
        let h = held(&rows).joined(half, 8);
        assert_eq!(h, held(&rows), "{rows:?}");
    }
    let apart = held(&[(2.0, 1.0, 0.0, 3), (6.0, 3.0, 0.25, 3)]);
    assert_eq!(apart.clone().joined(None, 8), apart);
    // A run: three rows of a phase, then another phase, then two more of
    // the first within half a season of the one before.
    let h = held(&[
        (1.0, 1.0, 0.0, 0),
        (3.0, 1.0, 0.25, 0),
        (5.0, 2.0, 0.25, 0),
        (9.0, 1.0, 1.0, 1),
        (2.0, 1.0, 1.0, 0),
        (4.0, 1.0, 0.25, 0),
    ])
    .joined(half, 8);
    assert_eq!(h.phase, vec![0, 1, 0]);
    assert_eq!(h.w, vec![4.0, 1.0, 2.0]);
    assert_eq!(h.step, vec![0.5, 1.0, 1.25]);
    assert!((h.y[0] - (1.0 + 3.0 + 10.0) / 4.0).abs() < 1e-15);
    assert!((h.y[2] - 3.0).abs() < 1e-15);
}

/// A hold has the buckets a start reads where it holds the values of a
/// season of the phases it visits, and no other count: 10 values read one
/// phase, 12 two, 15 three, then 5 each.
#[test]
fn a_hold_has_enough_where_it_holds_a_seasons_values_of_the_phases_it_visits() {
    let m = model(HoltSeason::Add, 7);
    assert_eq!(m.cfg.start_rows(), 35);
    let rows = |n: usize, phases: usize| {
        held(
            &(0..n)
                .map(|i| (i as f64, 1.0, 1.0, (i % phases) as u32))
                .collect::<Vec<_>>(),
        )
    };
    for (v, n) in [(1, 10), (2, 12), (3, 15), (4, 20), (5, 25), (6, 30)] {
        assert_eq!(start_rows_of(v), n);
        assert!(m.holds_enough(&rows(n, v)), "{v} phases at {n} values");
        assert!(m.holds_enough(&rows(n, 1)), "fewer phases than it reads");
        if v < 6 {
            assert!(
                !m.holds_enough(&rows(n, v + 1)),
                "a phase more than it reads"
            );
        }
        assert!(!m.holds_enough(&rows(n + 1, v)), "{n} + 1 values");
        assert!(!m.holds_enough(&rows(n - 1, v)), "{n} - 1 values");
    }
    assert!(m.holds_enough(&rows(35, 7)), "the season's own");
    assert!(m.holds_enough(&rows(36, 7)));
    assert!(!m.holds_enough(&rows(5, 1)));
    // No season, or a season of one value, holds only at its start's rows.
    let mut none = model(HoltSeason::None, 0);
    assert!(!none.holds_enough(&rows(9, 1)));
    assert!(none.holds_enough(&rows(10, 1)));
    none.cfg.season_periods = 7;
    // A season of phases that the config says is none: no phases to read.
    assert!(!none.holds_enough(&rows(10, 1)) || none.cfg.start_rows() == 10);
    assert_eq!(none.cfg.start_rows(), 10);
    assert!(none.holds_enough(&rows(10, 1)), "full at its own 10");
    assert!(!none.holds_enough(&rows(9, 1)));
    let mut two = model(HoltSeason::Add, 2);
    assert_eq!(two.cfg.start_rows(), 12);
    assert!(
        two.holds_enough(&rows(10, 1)),
        "one phase of two at 10 values"
    );
    assert!(!two.holds_enough(&rows(11, 1)));
    two.cfg.season_periods = 1;
    assert!(
        !two.holds_enough(&rows(9, 1)),
        "a season of one has no phases to read"
    );
}

/// Ten falling values of one phase, then `tail` (value, step and decayed
/// clock), replayed from the start the first ten give: every later bucket
/// teaches the level and the trend, or is refused where it would not leave
/// the multiplicative factor above 0.
fn started(tail: &[(f64, f64, f64)]) -> Holt {
    let mut m = model(HoltSeason::Mul, 2);
    m.cfg.trend = true;
    // One phase, so every count of values from ten is a start's, and no
    // two buckets here within half a season.
    m.cfg.season_periods = 1;
    m.cfg.period = 0.5;
    let rows: Vec<(f64, f64, f64, u32)> = (0..10)
        .map(|i| (f64::from(100 - 10 * i), 1.0, 1.0, 0))
        .collect();
    let mut h = held(&rows);
    for &(y, step, at) in tail {
        h.y.push(y);
        h.w.push(1.0);
        h.step.push(step);
        h.at.push(at);
        h.phase.push(0);
    }
    m.held[0] = h;
    m.fit_start(0);
    assert!(m.seen[0], "started");
    m
}

/// A replayed bucket the guard refuses is not learned, and its step is
/// carried to the next one that is: the same state as that next bucket
/// alone, over both steps.
#[test]
fn a_refused_buckets_step_is_carried_to_the_next_learned() {
    // The eleventh value goes on along the line, to near 5. Carried 5 steps
    // of -10 from there the level is below 0, and a value of a million
    // would make its factor negative.
    let next = (5.0, 0.5, 10.0);
    let refused = (1e6, 5.0, 11.0);
    assert_eq!(started(&[next]).since[0], 0.0);
    assert_eq!(started(&[next, refused]).since[0], 5.0);

    for i in 1..200 {
        let y = 1.05_f64.powi(i);
        let a = started(&[next, refused, (y, 1.0, 12.0)]);
        let b = started(&[next, (y, 6.0, 12.0)]);
        println!(
            "DBG {y} {} {} {} {}",
            a.since[0], b.since[0], a.level[0], b.level[0]
        );
    }
    let with = started(&[next, refused, (20.0, 1.0, 12.0)]);
    let without = started(&[next, (20.0, 6.0, 12.0)]);
    assert_eq!(with.since[0], 0.0);
    assert_eq!(
        (with.level[0].to_bits(), with.trend[0].to_bits()),
        (without.level[0].to_bits(), without.trend[0].to_bits())
    );
    assert_eq!(with.season[0], without.season[0]);
}

/// A weight of the smallest normal double is a weight: the row is learned,
/// where one below it only moves the clock.
#[test]
fn the_smallest_normal_weight_is_still_a_weight() {
    let after = |weight: f64| {
        let mut m = Holt::new(HoltCfg {
            n_targets: 1,
            level_half_life: 5.0,
            trend_half_life: 20.0,
            ..HoltCfg::default()
        })
        .unwrap();
        crate::OnlineModel::step(&mut m, &[], &[Some(3.0)], 1.0, weight);
        crate::OnlineModel::predict_with(&m, &[], &[None], 1.0).pred
    };
    assert_eq!(after(f64::MIN_POSITIVE), after(1.0));
    let below = after(f64::MIN_POSITIVE / 2.0);
    assert!(below.iter().all(|p| !p.is_finite()), "{below:?}");
}
