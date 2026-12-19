//! Core state fixture cases for the k-nearest-neighbour models
//! (`knn_regressor`, `knn_classifier`, PLAN 810): a row window full and
//! turning over, a decay past an origin's move, the RBF in a clock window
//! with a target that joins late, a clock window learned out of stamp order
//! (a label that comes after younger rows), and one stopped at its cap.
//! Kept apart from `cases/mod.rs` to hold that file under the source-size
//! cap.

use super::*;

/// The window's rows stamped on a number clock as a stream stamps them,
/// each row of weight 2.5 handed a stamp 2.5 before its place, as a row
/// whose label comes after younger rows' is: the window holds it at its
/// own stamp, among them. A stamp's half tells a late row's place apart,
/// so a restored run resumes from the state's last stamp alone.
struct LateLabels(KnnRegressor);

const LATE: f64 = 2.5;

fn clock_of(m: &KnnRegressor) -> f64 {
    match m.last_stamp() {
        Some(Stamp::Raw(v, _)) if v.fract() != 0.0 => v + LATE,
        Some(Stamp::Raw(v, _)) => v,
        _ => 0.0,
    }
}

impl Run for LateLabels {
    fn step(&mut self, r: &Row) -> Out {
        let at = clock_of(&self.0) + r.d;
        let stamp = if r.w == 2.5 { at - LATE } else { at };
        self.0.stamp_next(Stamp::Raw(stamp, 0.0));
        out_of(self.0.step(&r.x, &r.y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_late(s: &State) -> Result<Box<dyn Run>, String> {
    let m = KnnRegressor::restore(s).map_err(|e| e.to_string())?;
    Ok(Box::new(LateLabels(m)))
}

/// Three classes read off the features, so every class holds a share and
/// its neighbours find it: `[a > b] + [a - b > 0.6]`, nulls kept.
struct FeatureClass(KnnClassifier);

impl Run for FeatureClass {
    fn step(&mut self, r: &Row) -> Out {
        let (a, b) = (r.x[0], r.x[1]);
        let c = f64::from(u8::from(a > b)) + f64::from(u8::from(a - b > 0.6));
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|_| c)).collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_class(s: &State) -> Result<Box<dyn Run>, String> {
    let m = KnnClassifier::restore(s).map_err(|e| e.to_string())?;
    Ok(Box::new(FeatureClass(m)))
}

fn base(window_rows: Option<usize>, window_clock: Option<f64>) -> KnnCfg {
    KnnCfg {
        n_features: K,
        n_neighbors: 4,
        window_rows,
        window_clock,
        ..KnnCfg::default()
    }
}

fn rbf_clock() -> KnnRegressorCfg {
    KnnRegressorCfg {
        knn: KnnCfg {
            n_neighbors: 7,
            decay: Decay::Halflife(20.0),
            ..base(None, Some(20.0))
        },
        n_targets: 2,
        aggregation: KnnAggregation::Rbf(RbfCfg {
            kernel: RbfKernel::Gaussian,
            epsilon: Some(0.8),
            degree: Some(1),
            smoothing: 0.05,
        }),
    }
}

/// A clock window under a cap fifteen rows above its fixed part: the
/// window fills past it before the save, so the state holds the bytes the
/// refused row would have taken.
fn capped() -> KnnClassifierCfg {
    let knn = KnnCfg {
        weights: KnnWeights::Distance,
        ..base(None, Some(40.0))
    };
    let cap = knn.fixed_bytes(1) + 15 * knn.row_bytes(1);
    KnnClassifierCfg {
        knn: KnnCfg {
            max_state_bytes: Some(cap),
            ..knn
        },
        n_classes: 3,
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // A row window, full and turning over: the ring, each target's
        // weight, uniform weights on the window's own scale.
        case!(
            "knn_regressor",
            "KnnRegressor",
            KnnRegressor,
            KnnRegressor::new(KnnRegressorCfg {
                knn: base(Some(25), None),
                n_targets: 2,
                aggregation: KnnAggregation::Mean,
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            60
        ),
        // Distance weights, the Manhattan metric and given scales under a
        // decay that moves the origin: the kept weights rebased.
        case!(
            "knn_regressor_decayed",
            "KnnRegressor",
            KnnRegressor,
            KnnRegressor::new(KnnRegressorCfg {
                knn: KnnCfg {
                    weights: KnnWeights::Distance,
                    metric: KnnMetric::Manhattan,
                    scale: Some(vec![0.5, 2.0]),
                    decay: Decay::Halflife(0.4),
                    ..base(Some(30), None)
                },
                n_targets: 2,
                aggregation: KnnAggregation::Mean,
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            70
        ),
        // The neighbour-only RBF in a clock window under a decay, the
        // second target joining late: a stamp a row, a target's weight
        // over the rows it is present on.
        case!(
            "knn_regressor_rbf_clock",
            "KnnRegressor",
            KnnRegressor,
            KnnRegressor::new(rbf_clock()).unwrap(),
            K,
            Targets::JoiningFrom(2, 30),
            60
        ),
        Case {
            name: "knn_regressor_late_labels",
            variant: "KnnRegressor",
            build: || {
                Box::new(LateLabels(
                    KnnRegressor::new(KnnRegressorCfg {
                        aggregation: KnnAggregation::Mean,
                        ..rbf_clock()
                    })
                    .unwrap(),
                ))
            },
            restore: restore_late,
            n_features: K,
            targets: Targets::Linear(2),
            before: 60,
        },
        // Three classes in a row window, distance votes.
        Case {
            name: "knn_classifier",
            variant: "KnnClassifier",
            build: || {
                Box::new(FeatureClass(
                    KnnClassifier::new(KnnClassifierCfg {
                        knn: KnnCfg {
                            weights: KnnWeights::Distance,
                            ..base(Some(25), None)
                        },
                        n_classes: 3,
                    })
                    .unwrap(),
                ))
            },
            restore: restore_class,
            n_features: K,
            targets: Targets::Class(3),
            before: 60,
        },
        Case {
            name: "knn_classifier_capped",
            variant: "KnnClassifier",
            build: || Box::new(FeatureClass(KnnClassifier::new(capped()).unwrap())),
            restore: restore_class,
            n_features: K,
            targets: Targets::Class(3),
            before: 60,
        },
    ]
}
