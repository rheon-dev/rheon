//! The k-nearest-neighbor models against their definition written out
//! longhand: the window, the scale, the neighbors by a stable sort, the
//! weights and the estimate, recomputed from the rows at every row.

use super::*;
use crate::model::{OnlineModel, Reason, Step};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn base(p: usize) -> KnnCfg {
    KnnCfg {
        n_features: p,
        n_neighbors: 3,
        window_rows: Some(12),
        ..KnnCfg::default()
    }
}

/// A learned row: features, targets (NaN absent), weight, clock.
#[derive(Clone)]
struct Row {
    x: Vec<f64>,
    y: Vec<f64>,
    w: f64,
    t: f64,
}

/// The window at clock `now` before the row: the learned rows it holds.
fn window<'a>(cfg: &KnnCfg, rows: &'a [Row], now: f64) -> Vec<&'a Row> {
    match (cfg.window_rows, cfg.window_clock) {
        (Some(n), _) => rows[rows.len().saturating_sub(n)..].iter().collect(),
        (_, Some(span)) => rows
            .iter()
            .filter(|r| match cfg.closed {
                WindowClosed::Both => now - r.t <= span,
                _ => now - r.t < span,
            })
            .collect(),
        _ => unreachable!(),
    }
}

/// `ω` of each window row at `now`.
fn omega(cfg: &KnnCfg, win: &[&Row], now: f64) -> Vec<f64> {
    win.iter()
        .map(|r| r.w * cfg.decay.factor(now - r.t))
        .collect()
}

/// The scale per feature, by the definition.
fn scales(cfg: &KnnCfg, win: &[&Row], om: &[f64]) -> Vec<f64> {
    if let Some(s) = &cfg.scale {
        return s.clone();
    }
    (0..cfg.n_features)
        .map(|j| {
            let sw: f64 = om.iter().sum();
            let m = win.iter().zip(om).map(|(r, w)| w * r.x[j]).sum::<f64>() / sw;
            let v = win
                .iter()
                .zip(om)
                .map(|(r, w)| w * (r.x[j] - m).powi(2))
                .sum::<f64>()
                / sw;
            if win.iter().all(|r| r.x[j] == win[0].x[j]) || v == 0.0 {
                1.0
            } else {
                v.sqrt()
            }
        })
        .collect()
}

/// The `k` neighbors of target `j` (window index, distance, `a_i`), or
/// `None` short of `k`.
fn neighbors(
    cfg: &KnnCfg,
    win: &[&Row],
    om: &[f64],
    x: &[f64],
    j: usize,
) -> Option<Vec<(usize, f64, f64)>> {
    let s = scales(cfg, win, om);
    let mut c: Vec<(usize, f64)> = win
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.y[j].is_nan())
        .map(|(i, r)| {
            let d = match cfg.metric {
                KnnMetric::Euclidean => (0..x.len())
                    .map(|f| ((x[f] - r.x[f]) / s[f]).powi(2))
                    .sum::<f64>()
                    .sqrt(),
                KnnMetric::Manhattan => (0..x.len()).map(|f| ((x[f] - r.x[f]) / s[f]).abs()).sum(),
            };
            (i, d)
        })
        .collect();
    if c.len() < cfg.n_neighbors {
        return None;
    }
    // A stable sort: the earlier row first among equal distances.
    c.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    c.truncate(cfg.n_neighbors);
    let zero = c.iter().any(|&(_, d)| d == 0.0);
    Some(
        c.into_iter()
            .map(|(i, d)| {
                let v = match cfg.weights {
                    KnnWeights::Uniform => 1.0,
                    KnnWeights::Distance if zero => f64::from(d == 0.0),
                    KnnWeights::Distance => 1.0 / d,
                };
                (i, d, om[i] * v)
            })
            .collect(),
    )
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1.0 + b.abs())
}

/// A row of a test stream: its features, targets, weight and clock.
type StreamRow = (Vec<f64>, Vec<Option<f64>>, f64, f64);

/// Rows of `p` features and `t` targets, a target absent now and then,
/// weights in (0.5, 1.5), clock steps of 1 or 2.
fn stream(n: usize, p: usize, t: usize, seed: u64) -> Vec<StreamRow> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..p)
                .map(|f| (f as f64 + 1.0) * (lcg(&mut s) - 0.5))
                .collect();
            let y = (0..t)
                .map(|j| {
                    let v = x.iter().map(|v| v.sin()).sum::<f64>() + 0.1 * lcg(&mut s);
                    (!(i % 7 == 3 && j == 1)).then_some(v + j as f64)
                })
                .collect();
            (x, y, 0.5 + lcg(&mut s), 1.0 + (i % 2) as f64)
        })
        .collect()
}

fn run_regressor(cfg: KnnRegressorCfg, n: usize, seed: u64) -> usize {
    let (p, t) = (cfg.knn.n_features, cfg.n_targets);
    let mut m = KnnRegressor::new(cfg.clone()).unwrap();
    let mut rows: Vec<Row> = Vec::new();
    let (mut now, mut checked) = (0.0, 0);
    for (x, y, w, dt) in stream(n, p, t, seed) {
        now += dt;
        let win = window(&cfg.knn, &rows, now);
        let om = omega(&cfg.knn, &win, now);
        let got = m.step(&x, &y, dt, w);
        // Before the row's own decay (hard rule 8): the window's rows at
        // the last row's clock.
        let n_eff: f64 = omega(&cfg.knn, &win, now - dt).iter().sum();
        assert!(
            close(got.n_eff, n_eff, 1e-12),
            "n_eff {} {n_eff}",
            got.n_eff
        );
        for j in 0..t {
            let want = match neighbors(&cfg.knn, &win, &om, &x, j) {
                None => f64::NAN,
                Some(nb) => {
                    let (num, den) = nb.iter().fold((0.0, 0.0), |(a, b), &(i, _, w)| {
                        (a + w * win[i].y[j], b + w)
                    });
                    num / den
                }
            };
            assert!(
                close(got.pred[j], want, 1e-11),
                "row {now} target {j}: {} {want}",
                got.pred[j]
            );
            if want.is_nan() {
                assert_eq!(got.withheld, Reason::WarmRows);
            } else {
                checked += 1;
            }
        }
        rows.push(Row {
            x,
            y: y.iter().map(|v| v.unwrap_or(f64::NAN)).collect(),
            w,
            t: now,
        });
    }
    checked
}

#[test]
fn the_mean_is_its_definition_under_every_window_weight_and_metric() {
    for (rows, clock, closed) in [
        (Some(12), None, WindowClosed::Right),
        (None, Some(9.0), WindowClosed::Right),
        (None, Some(9.0), WindowClosed::Both),
    ] {
        for weights in [KnnWeights::Uniform, KnnWeights::Distance] {
            for metric in [KnnMetric::Euclidean, KnnMetric::Manhattan] {
                for decay in [Decay::Halflife(f64::INFINITY), Decay::Halflife(4.0)] {
                    for scale in [None, Some(vec![0.5, 2.0, 1.0])] {
                        let cfg = KnnRegressorCfg {
                            knn: KnnCfg {
                                weights,
                                metric,
                                decay,
                                scale,
                                window_rows: rows,
                                window_clock: clock,
                                closed,
                                ..base(3)
                            },
                            n_targets: 2,
                            aggregation: KnnAggregation::Mean,
                        };
                        assert!(run_regressor(cfg, 120, 7) > 100);
                    }
                }
            }
        }
    }
}

#[test]
fn ties_go_to_the_row_earlier_in_the_window() {
    // river's LazySearch: of three rows at distance 1, the two oldest.
    let cfg = KnnRegressorCfg {
        knn: KnnCfg {
            n_neighbors: 2,
            scale: Some(vec![1.0]),
            ..base(1)
        },
        ..KnnRegressorCfg::default()
    };
    let mut m = KnnRegressor::new(cfg).unwrap();
    for (x, y) in [(1.0, 10.0), (-1.0, 20.0), (1.0, 30.0), (3.0, 99.0)] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.predict(&[0.0], 1.0).pred, vec![15.0]);
}

#[test]
fn a_neighbor_at_distance_zero_takes_the_whole_weight_under_distance() {
    let cfg = KnnRegressorCfg {
        knn: KnnCfg {
            n_neighbors: 2,
            weights: KnnWeights::Distance,
            scale: Some(vec![1.0]),
            ..base(1)
        },
        ..KnnRegressorCfg::default()
    };
    let mut m = KnnRegressor::new(cfg).unwrap();
    for (x, y) in [(1.0, 10.0), (-2.0, 20.0)] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    // river's and scikit-learn's: (10/1 + 20/2) / (1/1 + 1/2).
    let p = m.predict(&[0.0], 1.0).pred[0];
    assert!((p - 40.0 / 3.0).abs() < 1e-14, "{p}");
    assert_eq!(m.predict(&[1.0], 1.0).pred, vec![10.0]);
}

#[test]
fn fewer_rows_than_neighbors_withholds_as_warming() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: base(1),
        ..KnnRegressorCfg::default()
    })
    .unwrap();
    for i in 0..3 {
        let s = m.step(&[i as f64], &[Some(1.0)], 1.0, 1.0);
        assert!(s.pred[0].is_nan());
        assert_eq!(s.withheld, Reason::WarmRows);
    }
    assert!(!m.step(&[0.5], &[Some(1.0)], 1.0, 1.0).pred[0].is_nan());
}

#[test]
fn a_zero_weight_row_is_read_and_learns_nothing() {
    // Stepped at weight 0, a row ages the state by its step and keeps
    // nothing: the rows after it read as if it were not there, its step
    // carried into the next row's.
    let cfg = KnnRegressorCfg {
        knn: KnnCfg {
            decay: Decay::Halflife(3.0),
            window_rows: None,
            window_clock: Some(6.0),
            ..base(2)
        },
        ..KnnRegressorCfg::default()
    };
    let mut a = KnnRegressor::new(cfg.clone()).unwrap();
    let mut b = KnnRegressor::new(cfg).unwrap();
    let mut carry = 0.0;
    for (i, (x, y, w, dt)) in stream(60, 2, 1, 3).into_iter().enumerate() {
        if i % 5 == 2 {
            let pa = a.step(&x, &y, dt, 0.0);
            let pb = b.predict(&x, carry + dt);
            assert!(close(pa.pred[0], pb.pred[0], 1e-12));
            carry += dt;
            continue;
        }
        let sa = a.step(&x, &y, dt, w);
        let sb = b.step(&x, &y, carry + dt, w);
        carry = 0.0;
        assert!(
            close(sa.pred[0], sb.pred[0], 1e-12),
            "{} {}",
            sa.pred[0],
            sb.pred[0]
        );
        assert_eq!(a.window_len(), b.window_len());
    }
    // Directly handed, a zero-weight first row leaves no NaN.
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: KnnCfg {
            decay: Decay::Halflife(3.0),
            ..base(1)
        },
        ..KnnRegressorCfg::default()
    })
    .unwrap();
    m.step(&[1.0], &[Some(2.0)], 1.0, 0.0);
    assert_eq!(m.n_eff(), 0.0);
    assert_eq!(m.window_len(), 0);
}

#[test]
fn predict_is_the_step_and_a_saved_state_continues_to_the_bit() {
    for agg in [KnnAggregation::Mean, KnnAggregation::Rbf(RbfCfg::default())] {
        let cfg = KnnRegressorCfg {
            knn: KnnCfg {
                n_neighbors: 6,
                decay: Decay::Halflife(5.0),
                window_rows: None,
                window_clock: Some(15.0),
                ..base(2)
            },
            n_targets: 2,
            aggregation: agg,
        };
        let mut m = KnnRegressor::new(cfg).unwrap();
        let rows = stream(80, 2, 2, 11);
        for (i, (x, y, w, dt)) in rows.iter().enumerate() {
            if i == 40 {
                let r = KnnRegressor::restore(&m.state()).unwrap();
                assert_eq!(r, m);
                m = r;
            }
            let p = m.predict(x, *dt);
            let s = m.step(x, y, *dt, *w);
            assert_eq!(
                p.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
        }
    }
}

#[test]
fn the_classifier_writes_each_class_share_and_the_first_class_on_a_tie() {
    let cfg = KnnClassifierCfg {
        knn: KnnCfg {
            n_neighbors: 4,
            scale: Some(vec![1.0]),
            ..base(1)
        },
        n_classes: 3,
    };
    let mut m = KnnClassifier::new(cfg).unwrap();
    for (x, c, w) in [
        (0.0, 2.0, 1.0),
        (0.1, 1.0, 1.0),
        (0.2, 2.0, 2.0),
        (0.3, 0.0, 1.0),
    ] {
        m.step(&[x], &[Some(c)], 1.0, w);
    }
    let s = m.predict(&[0.0], 1.0);
    assert_eq!(s.pred, vec![2.0, 0.2, 0.2, 0.6]);
    // A tie of shares goes to the first class.
    let mut t = KnnClassifier::new(KnnClassifierCfg {
        knn: KnnCfg {
            n_neighbors: 2,
            scale: Some(vec![1.0]),
            ..base(1)
        },
        n_classes: 2,
    })
    .unwrap();
    t.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    t.step(&[2.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(t.predict(&[0.0], 1.0).pred, vec![0.0, 0.5, 0.5]);
    // An unlabeled row holds a slot and votes in none.
    t.step(&[0.0], &[None], 1.0, 1.0);
    assert_eq!(t.labeled_weight(), 2.0);
    assert_eq!(t.n_eff(), 3.0);
    let r = KnnClassifier::restore(&t.state()).unwrap();
    assert_eq!(r, t);
}

#[test]
fn the_settings_are_checked_at_the_call() {
    let ok = KnnRegressorCfg {
        knn: base(2),
        ..KnnRegressorCfg::default()
    };
    assert!(KnnRegressor::new(ok.clone()).is_ok());
    let bad = |f: &dyn Fn(&mut KnnRegressorCfg), word: &str| {
        let mut c = ok.clone();
        f(&mut c);
        let e = KnnRegressor::new(c).unwrap_err();
        assert!(e.contains(word), "{e}");
    };
    bad(&|c| c.knn.window_rows = None, "needs a window");
    bad(&|c| c.knn.window_clock = Some(3.0), "not both");
    bad(&|c| c.knn.n_neighbors = 0, "n_neighbors");
    bad(&|c| c.knn.window_rows = Some(2), "below n_neighbors");
    bad(&|c| c.knn.scale = Some(vec![1.0]), "scale gives");
    bad(&|c| c.knn.scale = Some(vec![1.0, 0.0]), "above 0");
    bad(&|c| c.knn.closed = WindowClosed::Both, "closed");
    bad(&|c| c.knn.window_rows = Some(100_000), "past");
    bad(
        &|c| {
            c.aggregation = KnnAggregation::Rbf(RbfCfg {
                kernel: RbfKernel::Gaussian,
                ..RbfCfg::default()
            })
        },
        "epsilon",
    );
    bad(
        &|c| {
            c.aggregation = KnnAggregation::Rbf(RbfCfg {
                degree: Some(0),
                ..RbfCfg::default()
            })
        },
        "degree 0",
    );
    bad(
        &|c| {
            c.aggregation = KnnAggregation::Rbf(RbfCfg {
                degree: Some(2),
                ..RbfCfg::default()
            })
        },
        "terms",
    );
    bad(
        &|c| {
            c.knn.weights = KnnWeights::Distance;
            c.aggregation = KnnAggregation::Rbf(RbfCfg::default());
        },
        "weights",
    );
    assert!(
        KnnClassifier::new(KnnClassifierCfg {
            knn: base(1),
            n_classes: 1
        })
        .is_err()
    );
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: base(2),
        ..KnnRegressorCfg::default()
    })
    .unwrap();
    for (x, y, w, dt) in stream(10, 2, 1, 1) {
        m.step(&x, &y, dt, w);
    }
    let mut s = m.state();
    if let crate::ModelState::KnnRegressor(b) = &mut s.model {
        b.cfg.knn.n_features = 3;
    }
    assert!(KnnRegressor::restore(&s).is_err());
    let mut c = KnnClassifier::new(KnnClassifierCfg {
        knn: base(1),
        n_classes: 2,
    })
    .unwrap();
    c.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    let mut s = c.state();
    assert!(KnnClassifier::restore(&s).is_ok());
    if let crate::ModelState::KnnClassifier(b) = &mut s.model {
        b.cfg.knn.n_features = 2;
    }
    assert!(KnnClassifier::restore(&s).is_err());
}

#[test]
fn a_clock_window_is_warned_of_at_half_the_cap_and_stopped_at_it() {
    let knn = KnnCfg {
        window_rows: None,
        window_clock: Some(1e9),
        ..base(4)
    };
    let row = knn.row_bytes(1);
    let knn_fixed = knn.fixed_bytes(1);
    let cap = knn_fixed + 40 * row;
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: KnnCfg {
            max_state_bytes: Some(cap),
            ..knn
        },
        ..KnnRegressorCfg::default()
    })
    .unwrap();
    let (mut warned, mut over) = (None, None);
    for (i, (x, y, w, dt)) in stream(60, 4, 1, 5).into_iter().enumerate() {
        m.step(&x, &y, dt, w);
        assert!(m.bytes() <= cap);
        if warned.is_none() && m.take_state_warning().is_some() {
            warned = Some(i);
        }
        if over.is_none() && m.state_over_cap().is_some() {
            over = Some(i);
        }
    }
    let half = (1..).find(|n| 2 * (knn_fixed + n * row) > cap).unwrap();
    assert_eq!(warned, Some(half as usize - 1));
    assert_eq!(over, Some(40));
    assert_eq!(m.window_len(), 40);
}

#[test]
fn rbf_monomials_are_scipys_order() {
    let cfg = RbfCfg {
        degree: Some(2),
        ..RbfCfg::default()
    };
    let mut out = Vec::new();
    cfg.powers(3, &mut out);
    #[rustfmt::skip]
    let want = [
        0, 0, 0,
        1, 0, 0, 0, 1, 0, 0, 0, 1,
        2, 0, 0, 1, 1, 0, 1, 0, 1, 0, 2, 0, 0, 1, 1, 0, 0, 2,
    ];
    assert_eq!(out, want);
    assert_eq!(cfg.n_monomials(3), 10);
}

#[test]
fn step_into_a_used_buffer_is_the_step() {
    let cfg = KnnClassifierCfg {
        knn: base(2),
        n_classes: 3,
    };
    let (mut a, mut b) = (
        KnnClassifier::new(cfg.clone()).unwrap(),
        KnnClassifier::new(cfg).unwrap(),
    );
    let mut buf = Step::default();
    for (i, (x, _, w, dt)) in stream(30, 2, 1, 9).into_iter().enumerate() {
        let y = [Some((i % 3) as f64)];
        let s = a.step(&x, &y, dt, w);
        b.step_into(&x, &y, dt, w, &mut buf);
        assert_eq!(
            s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            buf.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(a, b);
}
