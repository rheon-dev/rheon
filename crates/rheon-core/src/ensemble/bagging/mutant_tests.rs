//! The bagged classifier's calibration and size reads, its soundness, the
//! read of a row it cannot use, the pooled pairs at three classes and the
//! weight its read waits for.

use super::*;
use crate::{HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg};

const CLASSES: usize = 3;

fn tree() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: CLASSES,
        grace_period: 40.0,
        ..Default::default()
    })
    .unwrap()
}

fn bag(
    cfg: impl FnOnce(&mut OnlineBaggingClassifierCfg),
) -> OnlineBaggingClassifier<HoeffdingTreeClassifier> {
    let mut c = OnlineBaggingClassifierCfg {
        n_classes: CLASSES,
        n_models: 3,
        seed: 5,
        ..Default::default()
    };
    cfg(&mut c);
    OnlineBaggingClassifier::new(c, tree()).unwrap()
}

/// Row `i` and its class, three blobs on a line, one of them spread wide.
fn row(i: usize) -> ([f64; 2], f64) {
    let class = i % CLASSES;
    let jitter = ((i * 7919) % 101) as f64 / 101.0;
    ([2.0 * class as f64 + 3.0 * jitter, jitter], class as f64)
}

fn learned(
    mut m: OnlineBaggingClassifier<HoeffdingTreeClassifier>,
) -> OnlineBaggingClassifier<HoeffdingTreeClassifier> {
    for i in 0..600 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m
}

/// The calibration reported is the calibrator's means, which the rows move.
#[test]
fn the_calibration_reported_is_the_calibrators() {
    let fresh = bag(|_| {}).pool_calibration();
    let m = learned(bag(|_| {}));
    assert_eq!(m.pool_calibration(), m.pool_calibrator().means());
    assert_ne!(m.pool_calibration(), fresh);
    assert!(m.state_bytes() > ENSEMBLE_POOL_CALIBRATOR_BYTES);
}

/// A restored state is refused where the lean, the calibration or a weight
/// is not sound.
#[test]
fn an_unsound_sum_is_told() {
    let good = learned(bag(|_| {}));
    assert!(good.sound());
    type Change = fn(&mut OnlineBaggingClassifier<HoeffdingTreeClassifier>);
    let breaks: [Change; 6] = [
        |m| m.w_sum = -1.0,
        |m| m.w_sum = f64::INFINITY,
        |m| m.labeled_weight = -1.0,
        |m| m.labeled_weight = f64::INFINITY,
        |m| m.pool_calibrator.age(-1.0),
        |m| m.pool_lean.age(-1.0),
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = good.clone();
        change(&mut bad);
        assert!(!bad.sound(), "{i}");
    }
}

/// A row with a feature it cannot use is read as no number in every slot.
#[test]
fn an_unusable_row_is_read_as_no_number_in_every_slot() {
    let m = learned(bag(|_| {}));
    let out = m.predict(&[f64::NAN, 0.0], 1.0);
    assert_eq!(out.pred.len(), 1 + CLASSES);
    assert!(out.pred.iter().all(|v| v.is_nan()), "{:?}", out.pred);
}

/// The members' two forecasts are each averaged over the members, and the
/// pools mixed by the lean.
#[test]
fn the_pairs_are_pooled_class_by_class() {
    let m = learned(bag(|c| c.calibration = false));
    for i in [1, 17, 40] {
        let (x, _) = row(i);
        let mut pools = vec![0.0; 2 * CLASSES];
        let mut pair = vec![0.0; 2 * CLASSES];
        for member in m.members() {
            let mut step = Step::default();
            assert!(member.member_predict_pair_into(&x, 1.0, &mut step, &mut pair));
            for (p, q) in pools.iter_mut().zip(&pair) {
                *p += q / m.members().len() as f64;
            }
        }
        let a = m.pool_lean.lean();
        let got = m.predict(&x, 1.0);
        for c in 0..CLASSES {
            let want = pools[c] + a * (pools[CLASSES + c] - pools[c]);
            assert!(
                (got.pred[1 + c] - want).abs() < 1e-12,
                "row {i}, class {c}: {} {want}",
                got.pred[1 + c]
            );
        }
    }
}

/// The read waits while the labelled weight is below `min_weight`, and no
/// longer once it is there.
#[test]
fn the_read_starts_at_the_weight_asked_for() {
    let mut m = bag(|c| c.min_weight = 2.0);
    let (x, y) = row(0);
    m.step(&x, &[Some(y)], 1.0, 1.0);
    assert!(m.predict(&x, 1.0).pred.iter().all(|v| v.is_nan()));
    m.step(&x, &[Some(y)], 1.0, 1.0);
    assert!(m.predict(&x, 1.0).pred.iter().all(|v| v.is_finite()));
}
