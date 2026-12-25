//! The bytes a windowed model's snapshots take: `next_bytes` against the
//! bytes the ring really adds, and `window_could_outgrow`'s bound against the
//! size a model reaches once every growth it was told of has happened.

use super::*;
use crate::{OnlineModel, WindowBudget, WindowGrowth};

fn cfg(decay: Decay, gaps: TargetGaps, prior_weight: Option<f64>) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 3,
        fit_intercept: true,
        decay,
        ridge: vec![1e-3],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: gaps,
        window: Some(1e9),
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight,
        prior_include_intercept: true,
    }
}

fn model(decay: Decay, gaps: TargetGaps, prior_weight: Option<f64>) -> EwRidge {
    let mut m = EwRidge::new(cfg(decay, gaps, prior_weight)).unwrap();
    m.set_window_budget(Some(WindowBudget::Refuse(256.0)));
    m
}

/// A row, without target `gap`, at `weight`: the features and targets vary
/// with `i`.
fn step(m: &mut EwRidge, i: usize, gap: Option<usize>, weight: f64) {
    let u = (i as f64 * 0.7).sin();
    let v = (i as f64 * 1.3).cos();
    let mut y = [Some(1.0 + u), Some(v - 2.0 * u), Some(u * v + 0.5)];
    if let Some(j) = gap {
        y[j] = None;
    }
    let d = if i == 0 { 0.0 } else { 1.0 };
    m.step(&[u, v], &y, d, weight);
}

/// Rows that could part each target from the others and weigh them
/// differently: the model's largest state.
fn grow(m: &mut EwRidge, from: usize) {
    for i in from..from + 6 {
        step(m, i, Some(i % 3), 1.0 + 0.25 * (i % 3) as f64);
    }
}

const ROWS: usize = 1 << 40;

/// The bytes of the next snapshot are what the ring holds more of after the
/// next row, with and without decay (without, the ring keeps low parts from
/// its first row), before the Grams part and after.
#[test]
fn next_bytes_is_what_the_next_row_adds_to_the_ring() {
    for decay in [Decay::Halflife(20.0), Decay::Lam(1.0)] {
        for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
            let mut m = model(decay, gaps, Some(1.0));
            for i in 0..4 {
                let (held, next) = (m.window_bytes(), m.next_bytes());
                step(&mut m, i, None, 1.0);
                assert_eq!(
                    m.window_bytes() - held,
                    next as u64,
                    "{decay:?} {gaps:?} row {i}"
                );
            }
            grow(&mut m, 4);
            let (held, next) = (m.window_bytes(), m.next_bytes());
            step(&mut m, 10, None, 1.0);
            assert_eq!(m.window_bytes() - held, next as u64, "{decay:?} {gaps:?}");
        }
    }
}

/// `window_could_outgrow` is the size of the snapshot of the model once every
/// growth it names has happened, from a model that has not grown.
#[test]
fn the_bound_is_the_grown_snapshots_size() {
    for decay in [Decay::Halflife(20.0), Decay::Lam(1.0)] {
        for rows_before in [0, 4] {
            for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
                for prior_weight in [None, Some(1.0)] {
                    for parts in [false, true] {
                        for weighs in [false, true] {
                            if !(parts || weighs) {
                                continue;
                            }
                            let why = format!(
                                "{decay:?} {rows_before} {gaps:?} {prior_weight:?} \
                                 parts {parts} weighs {weighs}"
                            );
                            let mut m = model(decay, gaps, prior_weight);
                            for i in 0..rows_before {
                                step(&mut m, i, None, 1.0);
                            }
                            let got = m.window_could_outgrow(ROWS, WindowGrowth { parts, weighs });
                            // What this growth can do: part the Grams only
                            // under own rows, weigh only with a prior weight.
                            let parting = parts && gaps == TargetGaps::OwnRows;
                            let weighing = weighs && prior_weight.is_some();
                            if !parting && !weighing {
                                assert_eq!(got, None, "{why}");
                                continue;
                            }
                            let mut grown = model(decay, gaps, prior_weight);
                            for i in 0..rows_before {
                                step(&mut grown, i, None, 1.0);
                            }
                            for i in rows_before..rows_before + 6 {
                                let w = if weighing {
                                    1.0 + 0.25 * (i % 3) as f64
                                } else {
                                    1.0
                                };
                                step(&mut grown, i, parting.then_some(i % 3), w);
                            }
                            assert_eq!(got, Some(grown.next_bytes()), "{why}");
                        }
                    }
                }
            }
        }
    }
}

/// Once grown, the bound is the model's own size, whichever growth is named:
/// the snapshots held from before are smaller. With nothing named to grow
/// there is no bound, smaller snapshots or not.
#[test]
fn on_a_grown_model_the_bound_is_its_own_size() {
    for decay in [Decay::Halflife(20.0), Decay::Lam(1.0)] {
        let mut m = model(decay, TargetGaps::OwnRows, Some(1.0));
        for i in 0..4 {
            step(&mut m, i, None, 1.0);
        }
        grow(&mut m, 4);
        let next = m.next_bytes();
        for (parts, weighs) in [(true, true), (true, false), (false, true)] {
            assert_eq!(
                m.window_could_outgrow(ROWS, WindowGrowth { parts, weighs }),
                Some(next),
                "{decay:?} parts {parts} weighs {weighs}"
            );
        }
        let nothing = WindowGrowth {
            parts: false,
            weighs: false,
        };
        assert_eq!(m.window_could_outgrow(ROWS, nothing), None, "{decay:?}");
    }
}

/// A model with no window has no bound.
#[test]
fn a_model_without_a_window_has_no_bound() {
    let mut c = cfg(Decay::Halflife(20.0), TargetGaps::OwnRows, Some(1.0));
    c.window = None;
    let mut m = EwRidge::new(c).unwrap();
    step(&mut m, 0, None, 1.0);
    let all = WindowGrowth {
        parts: true,
        weighs: true,
    };
    assert_eq!(m.window_could_outgrow(ROWS, all), None);
}
