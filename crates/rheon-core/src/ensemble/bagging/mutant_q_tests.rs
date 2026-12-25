//! What the bagged wrappers do with their members, read through a member that
//! records it: presets and refusals, the reads a learner is given, the clock
//! carried to it, the resampling counts, the drift replacement, the cap and
//! the soundness of a restored state.

use super::*;
use crate::ensemble::probe::{Call, Probe};
use crate::philox::LaneReader;

type Clf = OnlineBaggingClassifier<Probe>;
type Reg = OnlineBaggingRegressor<Probe>;

fn clf_cfg() -> OnlineBaggingClassifierCfg {
    OnlineBaggingClassifierCfg {
        n_classes: 3,
        n_models: 4,
        seed: 11,
        group_id: 3,
        slot_id: 2,
        ..Default::default()
    }
}

fn reg_cfg() -> OnlineBaggingRegressorCfg {
    OnlineBaggingRegressorCfg {
        n_targets: 2,
        n_models: 3,
        seed: 11,
        group_id: 3,
        slot_id: 2,
        ..Default::default()
    }
}

fn clf(c: OnlineBaggingClassifierCfg, p: Probe) -> Clf {
    OnlineBaggingClassifier::new(c, p).unwrap()
}

fn reg(c: OnlineBaggingRegressorCfg, p: Probe) -> Reg {
    OnlineBaggingRegressor::new(c, p).unwrap()
}

fn probe3() -> Probe {
    Probe::classifier(3, &[0.2, 0.5, 0.3])
}

fn halflife() -> Decay {
    Decay::Halflife(10.0)
}

/// The presets name their method and its rate, and leave the rest at the
/// defaults.
#[test]
fn a_preset_is_the_defaults_with_its_method() {
    let c = OnlineBaggingClassifierCfg::adwin(5);
    assert_eq!(
        c,
        OnlineBaggingClassifierCfg {
            n_classes: 5,
            method: BaggingMethod::Adwin,
            ..Default::default()
        }
    );
    assert_eq!((c.n_classes, c.lambda_value), (5, 1.0));
    let c = OnlineBaggingClassifierCfg::leveraging(4, LeveragingRule::Half);
    assert_eq!(c.n_classes, 4);
    assert_eq!(c.method, BaggingMethod::Leveraging(LeveragingRule::Half));
    assert_eq!(c.lambda_value, 6.0);
    let r = OnlineBaggingRegressorCfg::adwin(5);
    assert_eq!(
        (r.n_targets, r.method, r.lambda_value),
        (5, BaggingMethod::Adwin, 1.0)
    );
    let r = OnlineBaggingRegressorCfg::leveraging(4, LeveragingRule::Half);
    assert_eq!(r.n_targets, 4);
    assert_eq!(r.method, BaggingMethod::Leveraging(LeveragingRule::Half));
    assert_eq!(r.lambda_value, 6.0);
}

/// A detector's bytes are counted for every method that has one, at the
/// configured width, and none for Oza's.
#[test]
fn only_a_method_with_a_detector_is_charged_for_one() {
    let mut c = clf_cfg();
    let mut r = reg_cfg();
    assert_eq!(c.member_adwin_bytes(), 0);
    assert_eq!(r.member_adwin_bytes(), 0);
    c.method = BaggingMethod::Adwin;
    r.method = BaggingMethod::Adwin;
    let (w, b) = (c.adwin_max_width, c.adwin_max_buckets);
    assert_eq!(c.member_adwin_bytes(), Adwin::state_bytes_with(w, b, false));
    assert_eq!(r.member_adwin_bytes(), Adwin::state_bytes_with(w, b, true));
}

/// Each setting is refused outside its range and taken at its ends.
#[test]
fn a_classifier_setting_outside_its_range_is_refused() {
    let with = |change: &dyn Fn(&mut OnlineBaggingClassifierCfg)| {
        let mut c = clf_cfg();
        change(&mut c);
        c.validate()
    };
    assert_eq!(with(&|_| {}), Ok(()));
    assert!(
        with(&|c| c.n_classes = 1)
            .unwrap_err()
            .contains("n_classes")
    );
    assert_eq!(with(&|c| c.n_classes = 2), Ok(()));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 10_000.5] {
        let err = with(&|c| c.lambda_value = bad).unwrap_err();
        assert!(err.contains("lambda_value"), "{bad}: {err}");
    }
    assert_eq!(with(&|c| c.lambda_value = 10_000.0), Ok(()));
    for bad in [0.0, 1.0, -0.5, 2.0, f64::NAN] {
        let err = with(&|c| c.adwin_delta = bad).unwrap_err();
        assert!(err.contains("adwin_delta"), "{bad}: {err}");
    }
    assert_eq!(with(&|c| c.adwin_delta = 0.5), Ok(()));
}

/// The same for the regressor, which also refuses no targets and the
/// misclassification rule.
#[test]
fn a_regressor_setting_outside_its_range_is_refused() {
    let with = |change: &dyn Fn(&mut OnlineBaggingRegressorCfg)| {
        let mut c = reg_cfg();
        change(&mut c);
        c.validate()
    };
    assert_eq!(with(&|_| {}), Ok(()));
    assert!(
        with(&|c| c.n_targets = 0)
            .unwrap_err()
            .contains("n_targets")
    );
    let me = BaggingMethod::Leveraging(LeveragingRule::Me);
    assert!(
        with(&|c| c.method = me)
            .unwrap_err()
            .contains("leveraging me")
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 10_000.5] {
        let err = with(&|c| c.lambda_value = bad).unwrap_err();
        assert!(err.contains("lambda_value"), "{bad}: {err}");
    }
    assert_eq!(with(&|c| c.lambda_value = 10_000.0), Ok(()));
    for bad in [0.0, 1.0, -0.5, 2.0, f64::NAN] {
        let err = with(&|c| c.adwin_delta = bad).unwrap_err();
        assert!(err.contains("adwin_delta"), "{bad}: {err}");
    }
    assert_eq!(with(&|c| c.adwin_delta = 0.5), Ok(()));
}

/// The bytes of a wrapper: its header, a classifier's lean and calibration,
/// the template, each member and its pending step.
#[test]
fn the_counts_and_bytes_are_the_members_and_the_wrappers_own() {
    let cfg = OnlineBaggingClassifierCfg {
        calibration: false,
        ..clf_cfg()
    };
    let m = clf(cfg.clone(), probe3());
    assert_eq!(m.cfg(), &cfg);
    assert_eq!(m.n_features(), 2);
    assert_eq!(m.n_classes(), 3);
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_outputs(), 4);
    assert_eq!(m.n_models(), 4);
    assert_eq!(m.members().len(), 4);
    let own = ENSEMBLE_HEADER_BYTES + ENSEMBLE_POOL_LEAN_BYTES + ENSEMBLE_POOL_CALIBRATOR_BYTES;
    let meta = 4 * ENSEMBLE_BAG_MEMBER_META_BYTES;
    assert_eq!(m.state_bytes(), own + 100 + meta + 400);
    assert_eq!(m.n_drifts_detected(), 0);

    let cfg = reg_cfg();
    let mut p = Probe::regressor(&[1.0, 2.0]);
    p.n_features = 3;
    let m = reg(cfg.clone(), p);
    assert_eq!(m.cfg(), &cfg);
    assert_eq!(m.n_features(), 3);
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.n_outputs(), 2);
    assert_eq!(m.n_models(), 3);
    assert_eq!(m.members().len(), 3);
    let meta = 3 * ENSEMBLE_BAG_MEMBER_META_BYTES;
    assert_eq!(m.state_bytes(), ENSEMBLE_HEADER_BYTES + 100 + meta + 300);
    assert_eq!(m.n_drifts_detected(), 0);
}

/// `n_eff` is the stream's weight on `W <- f W + w`, a row of weight 0
/// ageing it and no row's count in it; the labelled weight ages with it and
/// gains only on a labelled row.
#[test]
fn the_wrappers_sums_follow_the_decayed_recursion() {
    let cfg = OnlineBaggingClassifierCfg {
        decay: halflife(),
        ..clf_cfg()
    };
    let mut m = clf(cfg, probe3());
    let mut r = reg(
        OnlineBaggingRegressorCfg {
            decay: halflife(),
            ..reg_cfg()
        },
        Probe::regressor(&[1.0, 2.0]),
    );
    let (mut w, mut l) = (0.0_f64, 0.0_f64);
    let mut t = [0.0_f64; 2];
    // (clock step, weight, label)
    for (d, weight, labelled) in [
        (1.0, 2.0, true),
        (5.0, 3.0, true),
        (7.0, 0.0, true),
        (2.0, 1.5, false),
        (3.0, 4.0, true),
    ] {
        let f = halflife().factor(d);
        w = f * w + weight;
        l = f * l
            + if labelled && weight > 0.0 {
                weight
            } else {
                0.0
            };
        t[0] = f * t[0]
            + if labelled && weight > 0.0 {
                weight
            } else {
                0.0
            };
        t[1] *= f;
        let y = labelled.then_some(1.0);
        m.step(&[0.5, 0.5], &[y], d, weight);
        r.step(&[0.5, 0.5], &[y, None], d, weight);
        assert!((m.n_eff() - w).abs() < 1e-12, "{} {w}", m.n_eff());
        assert!((r.n_eff() - w).abs() < 1e-12, "{} {w}", r.n_eff());
        let mut got = vec![9.0; 3];
        assert!(m.target_n_eff_into(&mut got));
        assert_eq!(got.len(), 1);
        assert!((got[0] - l).abs() < 1e-12, "{got:?} {l}");
        assert!(r.target_n_eff_into(&mut got));
        assert_eq!(got.len(), 2);
        assert!((got[0] - t[0]).abs() < 1e-12, "{got:?} {t:?}");
        assert!((got[1] - t[1]).abs() < 1e-12, "{got:?} {t:?}");
    }
}

/// A row no member learns (a weight of 0, a label missing, a feature refused)
/// is carried into the clock step each member is given next, and each member
/// is read at that step.
#[test]
fn a_row_no_member_learns_is_carried_into_the_next_steps() {
    let mut m = clf(clf_cfg(), probe3());
    m.step(&[0.5, 0.5], &[Some(1.0)], 3.0, 0.0);
    m.step(&[0.5, 0.5], &[None], 4.0, 1.0);
    m.step(&[f64::NAN, 0.5], &[Some(1.0)], 5.0, 1.0);
    assert!(m.members().iter().all(|p| p.calls.is_empty()));
    m.predict(&[0.5, 0.5], 2.0);
    for p in m.members() {
        assert_eq!(*p.predicted.borrow().last().unwrap(), 14.0);
    }

    let mut r = reg(reg_cfg(), Probe::regressor(&[1.0, 2.0]));
    r.step(&[0.5, 0.5], &[Some(1.0), None], 3.0, 0.0);
    r.step(&[0.5, 0.5], &[None, None], 4.0, 1.0);
    r.step(&[0.5, f64::INFINITY], &[Some(1.0), None], 5.0, 1.0);
    assert!(r.members().iter().all(|p| p.calls.is_empty()));
    r.predict(&[0.5, 0.5], 2.0);
    for p in r.members() {
        assert_eq!(*p.predicted.borrow().last().unwrap(), 14.0);
    }
}

/// A row with a label reaches each member once, `k` times over, with the
/// pending clock in its step, its own weight, and the class or targets.
#[test]
fn a_labelled_row_reaches_each_member_with_its_count() {
    let mut m = clf(clf_cfg(), probe3());
    m.step(&[0.5, 0.5], &[None], 4.0, 1.0);
    m.step(&[0.5, 0.5], &[Some(2.0)], 3.0, 2.0);
    let stream = DrawStream::new(11, 3, 2);
    let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, 0, 0);
    let mut drawn = 0;
    for p in m.members() {
        let k = reader.next_poisson(1.0);
        if k == 0 {
            assert!(p.calls.is_empty());
        } else {
            drawn += 1;
            let want = Call {
                d_clock: 7.0,
                weight: 2.0,
                k,
                y: vec![Some(2.0)],
            };
            assert_eq!(p.calls, [want]);
        }
    }
    assert!(drawn > 0);

    let mut r = reg(reg_cfg(), Probe::regressor(&[1.0, 2.0]));
    r.step(&[0.5, 0.5], &[Some(3.0), Some(4.0)], 3.0, 2.0);
    let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, 0, 0);
    for p in r.members() {
        let k = reader.next_poisson(1.0);
        let got = p.calls.first().map(|c| (c.k, c.y.clone()));
        let want = (k > 0).then(|| (k, vec![Some(3.0), Some(4.0)]));
        assert_eq!(got, want);
    }
}

/// A refused target reads as missing: it is neither counted nor passed on.
#[test]
fn a_target_out_of_range_is_passed_to_no_member() {
    let cfg = OnlineBaggingRegressorCfg {
        method: BaggingMethod::Leveraging(LeveragingRule::Wt),
        ..reg_cfg()
    };
    let mut r = reg(cfg, Probe::regressor(&[1.0, 2.0]));
    r.step(&[0.5, 0.5], &[Some(f64::NAN), Some(4.0)], 1.0, 1.0);
    for p in r.members() {
        assert_eq!(p.calls[0].y, [None, Some(4.0)]);
    }
    let mut w = Vec::new();
    r.target_n_eff_into(&mut w);
    assert_eq!(w, [0.0, 1.0]);
}

/// A row no member can read, or with a clock that runs backwards, leaves the
/// state as it was.
#[test]
fn a_bad_row_changes_nothing() {
    let mut m = clf(
        OnlineBaggingClassifierCfg {
            decay: halflife(),
            ..clf_cfg()
        },
        probe3(),
    );
    m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    let before = m.clone();
    for d in [-1.0, f64::INFINITY, f64::NAN] {
        m.step(&[0.5, 0.5], &[Some(1.0)], d, 1.0);
        assert_eq!(m, before, "{d}");
    }
    let mut r = reg(
        OnlineBaggingRegressorCfg {
            decay: halflife(),
            ..reg_cfg()
        },
        Probe::regressor(&[1.0, 2.0]),
    );
    r.step(&[0.5, 0.5], &[Some(1.0), Some(1.0)], 1.0, 1.0);
    let before = r.clone();
    for d in [-1.0, f64::INFINITY, f64::NAN] {
        r.step(&[0.5, 0.5], &[Some(1.0), Some(1.0)], d, 1.0);
        assert_eq!(r, before, "{d}");
    }
    r.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(r, before, "one target of two");
    r.step(&[0.5, 0.5], &[Some(1.0), Some(1.0), Some(1.0)], 1.0, 1.0);
    assert_eq!(r, before, "three targets of two");
}

/// A row is read as no number where its features are too few, not usable, or
/// its clock is not a step forward.
#[test]
fn an_unreadable_row_is_read_as_no_number() {
    let m = clf(clf_cfg(), probe3());
    let r = reg(reg_cfg(), Probe::regressor(&[1.0, 2.0]));
    for (x, d) in [
        (vec![0.5], 1.0),
        (vec![0.5, 0.5, 0.5], 1.0),
        (vec![f64::NAN, 0.5], 1.0),
        (vec![0.5, 0.5], -1.0),
        (vec![0.5, 0.5], f64::INFINITY),
        (vec![0.5, 0.5], f64::NAN),
    ] {
        let got = m.predict(&x, d).pred;
        assert_eq!(got.len(), 4, "{x:?} {d}");
        assert!(got.iter().all(|v| v.is_nan()), "{x:?} {d}: {got:?}");
        let got = r.predict(&x, d).pred;
        assert_eq!(got.len(), 2, "{x:?} {d}");
        assert!(got.iter().all(|v| v.is_nan()), "{x:?} {d}: {got:?}");
    }
    assert!(
        m.predict(&[0.5, 0.5], 0.0)
            .pred
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        r.predict(&[0.5, 0.5], 0.0)
            .pred
            .iter()
            .all(|v| v.is_finite())
    );
}

/// With no pairs a bag's probabilities are its members' mean; where no
/// member reads, the read is no number and its reason the wait.
#[test]
fn the_pool_without_pairs_is_the_members_mean() {
    let mut m = clf(
        OnlineBaggingClassifierCfg {
            calibration: false,
            ..clf_cfg()
        },
        probe3(),
    );
    let probs = [
        [0.6, 0.3, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.2, 0.6],
        [0.4, 0.4, 0.2],
    ];
    for (p, probs) in m.members.iter_mut().zip(probs) {
        p.pred = vec![0.0, probs[0], probs[1], probs[2]];
    }
    let got = m.predict(&[0.5, 0.5], 1.0);
    for c in 0..3 {
        let want = probs.iter().map(|p| p[c]).sum::<f64>() / 4.0;
        assert!((got.pred[1 + c] - want).abs() < 1e-12, "{:?}", got.pred);
    }
    assert_eq!(got.pred[0], 1.0);

    for p in &mut m.members {
        p.pred = vec![0.0, f64::NAN, 0.0, 0.0];
    }
    let got = m.predict(&[0.5, 0.5], 1.0);
    assert_eq!(got.pred.len(), 4);
    assert!(got.pred.iter().all(|v| v.is_nan()), "{:?}", got.pred);
    assert_eq!(got.withheld, Reason::WarmRows);
}

/// The pooled forecasts are the members' two, averaged, at every class.
#[test]
fn the_pooled_forecasts_are_the_members_means() {
    let mut m = clf(clf_cfg(), probe3());
    let pairs = [
        [0.6, 0.3, 0.1, 0.2, 0.2, 0.6],
        [0.1, 0.8, 0.1, 0.3, 0.3, 0.4],
        [0.2, 0.2, 0.6, 0.5, 0.4, 0.1],
        [0.4, 0.4, 0.2, 0.1, 0.1, 0.8],
    ];
    for (p, pair) in m.members.iter_mut().zip(pairs) {
        p.pair = Some(pair.to_vec());
    }
    let (mut shares, mut nb) = (vec![1.0], vec![2.0]);
    assert!(m.pooled_forecasts_into(&[0.5, 0.5], 1.0, &mut shares, &mut nb));
    assert_eq!((shares.len(), nb.len()), (3, 3));
    for c in 0..3 {
        let s = pairs.iter().map(|p| p[c]).sum::<f64>() / 4.0;
        let b = pairs.iter().map(|p| p[3 + c]).sum::<f64>() / 4.0;
        assert!((shares[c] - s).abs() < 1e-12, "{shares:?}");
        assert!((nb[c] - b).abs() < 1e-12, "{nb:?}");
    }
    m.members[0].pair = None;
    assert!(!m.pooled_forecasts_into(&[0.5, 0.5], 1.0, &mut shares, &mut nb));
    assert!(shares.is_empty() && nb.is_empty());
}

/// `min_weight` withholds a target's read while its labelled weight is below
/// it, and no longer once it is there; an empty member list of a target is
/// its own wait.
#[test]
fn a_target_is_read_from_the_weight_asked_for() {
    let cfg = OnlineBaggingRegressorCfg {
        min_weight: 2.0,
        ..reg_cfg()
    };
    let mut r = reg(cfg, Probe::regressor(&[1.0, 2.0]));
    let y = [Some(1.0), None];
    r.step(&[0.5, 0.5], &y, 1.0, 1.0);
    let got = r.predict(&[0.5, 0.5], 1.0);
    assert!(got.pred.iter().all(|v| v.is_nan()), "{:?}", got.pred);
    r.step(&[0.5, 0.5], &y, 1.0, 1.0);
    let got = r.predict(&[0.5, 0.5], 1.0);
    assert_eq!(got.pred[0], 1.0);
    assert!(got.pred[1].is_nan(), "{:?}", got.pred);
    assert_eq!(got.withheld, Reason::None);
    // A target no member reads is the wait's own reason.
    for p in &mut r.members {
        p.pred = vec![1.0, f64::NAN];
    }
    let got = r.predict(&[0.5, 0.5], 1.0);
    assert!(got.pred[1].is_nan());
    assert_eq!(got.withheld, Reason::WarmRows);
}

/// The mean of the members' predictions, and their median, odd or even in
/// number.
#[test]
fn the_aggregate_is_the_mean_or_the_median_of_the_members() {
    let read = |n: usize, aggregation: EnsembleAggregation, preds: &[f64]| {
        let cfg = OnlineBaggingRegressorCfg {
            n_targets: 1,
            n_models: n,
            aggregation,
            ..reg_cfg()
        };
        let mut r = reg(cfg, Probe::regressor(&[0.0]));
        for (p, &v) in r.members.iter_mut().zip(preds) {
            p.pred = vec![v];
        }
        r.predict(&[0.5, 0.5], 1.0).pred[0]
    };
    let even = [10.0, 1.0, 3.0, 2.0];
    let odd = [9.0, 1.0, 4.0];
    assert_eq!(read(4, EnsembleAggregation::Mean, &even), 4.0);
    assert_eq!(read(3, EnsembleAggregation::Mean, &odd), 14.0 / 3.0);
    assert_eq!(read(4, EnsembleAggregation::Median, &even), 2.5);
    assert_eq!(read(3, EnsembleAggregation::Median, &odd), 4.0);
}

/// Each member's detector is fed its mean absolute error over the targets
/// that have one, and a target with no finite read adds nothing.
#[test]
fn a_detector_is_fed_its_members_mean_absolute_error() {
    let cfg = OnlineBaggingRegressorCfg {
        method: BaggingMethod::Adwin,
        ..reg_cfg()
    };
    let mut r = reg(cfg, Probe::regressor(&[0.0, 0.0]));
    let preds = [[1.0, 2.0], [4.0, 8.0], [f64::NAN, 6.0]];
    for (p, pr) in r.members.iter_mut().zip(preds) {
        p.pred = pr.to_vec();
    }
    r.step(&[0.5, 0.5], &[Some(10.0), Some(20.0)], 1.0, 1.0);
    let got: Vec<f64> = r.detectors.iter().map(Adwin::estimation).collect();
    assert_eq!(got, [13.5, 9.0, 14.0]);
    // A member with no finite read of either target feeds its detector
    // nothing.
    for p in &mut r.members {
        p.pred = vec![f64::NAN, f64::NAN];
    }
    let before = r.detectors.clone();
    r.step(&[0.5, 0.5], &[Some(10.0), Some(20.0)], 1.0, 1.0);
    assert_eq!(r.detectors, before);
}

/// A classifier's detector is fed 0 for a right class and 1 for a wrong one,
/// and a rise in the estimate after a cut replaces the worst member with a
/// fresh copy; a rise with no cut, or a fall, replaces none.
#[test]
fn a_rise_in_the_error_after_a_cut_replaces_a_member() {
    let cfg = OnlineBaggingClassifierCfg {
        n_classes: 2,
        n_models: 1,
        method: BaggingMethod::Adwin,
        ..clf_cfg()
    };
    let p = Probe::classifier(2, &[1.0, 0.0]);

    // Few rows, one error: the estimate rises with no cut.
    let mut m = clf(cfg.clone(), p.clone());
    for y in [0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
        m.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.n_drifts_detected(), 0);
    assert_eq!(m.detectors[0].estimation(), 1.0 / 6.0);

    // The error falls: a cut, and no replacement.
    let mut m = clf(cfg.clone(), p.clone());
    for i in 0..600 {
        let y = if i < 300 { 1.0 } else { 0.0 };
        m.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.detectors[0].estimation() < 0.5);
    assert_eq!(m.n_drifts_detected(), 0);

    // The error rises: a cut and a replacement, which starts anew.
    let mut m = clf(cfg, p);
    for _ in 0..300 {
        m.step(&[0.5, 0.5], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.n_drifts_detected(), 0);
    let mut held = m.members()[0].calls.len();
    let mut rows = 0;
    while m.n_drifts_detected() == 0 {
        held = m.members()[0].calls.len();
        m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 300, "no drift");
    }
    assert_eq!(m.n_drifts_detected(), 1);
    assert!(held > 100);
    assert!(m.members()[0].calls.len() <= 1, "a fresh copy");
    assert_eq!(m.detectors[0].estimation(), 0.0);
    assert_eq!(m.pending_d_clock[0], 0.0);
}

/// The regressor's detector cuts on a rise in the error as the
/// classifier's.
#[test]
fn a_rise_in_the_regression_error_replaces_a_member() {
    let cfg = OnlineBaggingRegressorCfg {
        n_targets: 1,
        n_models: 1,
        method: BaggingMethod::Adwin,
        ..reg_cfg()
    };
    let p = Probe::regressor(&[0.0]);
    let mut r = reg(cfg.clone(), p.clone());
    for i in 0..600 {
        let y = if i < 300 { 5.0 } else { 0.0 };
        r.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(r.n_drifts_detected(), 0, "a fall");
    let mut r = reg(cfg, p);
    for i in 0..600 {
        let y = if i < 300 { 0.0 } else { 5.0 };
        r.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
        if r.n_drifts_detected() > 0 {
            break;
        }
    }
    assert_eq!(r.n_drifts_detected(), 1, "a rise");
}

fn reader(row: u64) -> LaneReader {
    DrawStream::new(11, 3, 2).reader(LANE_ENSEMBLE_DRAW, row, 0)
}

/// The misclassification rule: 1 for a wrong or missing read; for a right
/// one, 0 at no error, 1 at an error of a half or more, else 1 with
/// probability `err / (1 - err)`, and a draw only where a chance is taken.
#[test]
fn the_misclassification_rule_draws_by_the_error() {
    let cfg = OnlineBaggingClassifierCfg {
        n_classes: 2,
        method: BaggingMethod::Leveraging(LeveragingRule::Me),
        ..clf_cfg()
    };
    let at = |ones: usize, zeros: usize| {
        let mut m = clf(cfg.clone(), Probe::classifier(2, &[1.0, 0.0]));
        for i in 0..ones + zeros {
            let e = if i < ones { 1.0 } else { 0.0 };
            m.detectors[0].update(e);
        }
        let want = ones as f64 / (ones + zeros).max(1) as f64;
        assert_eq!(m.detectors[0].estimation(), want);
        m
    };
    let k = |m: &Clf, oos: Option<usize>| {
        let mut r = reader(7);
        let k = m.draw_k(&mut r, 0, oos, 1);
        (k, r.next_word())
    };
    let untouched = reader(7).next_word();
    for m in [at(0, 0), at(0, 8), at(4, 4), at(8, 0)] {
        assert_eq!(k(&m, Some(0)), (1, untouched), "wrong");
        assert_eq!(k(&m, None), (1, untouched), "no read");
    }
    assert_eq!(k(&at(0, 8), Some(1)), (0, untouched), "no error");
    assert_eq!(k(&at(0, 0), Some(1)), (0, untouched), "no rows");
    assert_eq!(k(&at(4, 4), Some(1)), (1, untouched), "half");
    assert_eq!(k(&at(8, 0), Some(1)), (1, untouched), "all");

    let m = at(2, 6);
    let p = 0.25_f64 / 0.75;
    let mut ones = 0;
    for row in 0..400 {
        let mut a = reader(row);
        let got = m.draw_k(&mut a, 0, Some(1), 1);
        let want = usize::from(reader(row).next_u01() < p);
        assert_eq!(got, want, "row {row}");
        ones += got;
    }
    assert!((100..170).contains(&ones), "{ones}");
}

/// The other rules draw what they name: Poisson of the rate, half of the
/// rows, one more than Poisson(1), and one where Poisson(1) is positive.
#[test]
fn each_rule_draws_its_count() {
    use LeveragingRule::{Bag, Half, Subag, Wt};
    let rules = [
        BaggingMethod::Oza,
        BaggingMethod::Adwin,
        BaggingMethod::Leveraging(Bag),
        BaggingMethod::Leveraging(Half),
        BaggingMethod::Leveraging(Wt),
        BaggingMethod::Leveraging(Subag),
    ];
    for method in rules {
        let c = OnlineBaggingClassifierCfg {
            method,
            lambda_value: 3.0,
            ..clf_cfg()
        };
        let r = OnlineBaggingRegressorCfg {
            method,
            lambda_value: 3.0,
            ..reg_cfg()
        };
        let m = clf(c, probe3());
        let g = reg(r, Probe::regressor(&[0.0, 0.0]));
        let mut seen = [false; 2];
        for row in 0..200 {
            let mut x = reader(row);
            let want = match method {
                BaggingMethod::Leveraging(Half) => usize::from(x.next_u01() < 0.5),
                BaggingMethod::Leveraging(Wt) => 1 + x.next_poisson(1.0) as usize,
                BaggingMethod::Leveraging(Subag) => usize::from(x.next_poisson(1.0) > 0),
                _ => x.next_poisson(3.0) as usize,
            };
            let mut a = reader(row);
            assert_eq!(m.draw_k(&mut a, 0, Some(0), 1), want, "{method:?} {row}");
            let mut b = reader(row);
            assert_eq!(g.draw_k(&mut b), want, "{method:?} {row}");
            seen[usize::from(want > 0)] = true;
        }
        let can_be_zero = method != BaggingMethod::Leveraging(Wt);
        assert_eq!(seen, [can_be_zero, true], "{method:?}");
    }
}

/// Setting a floor returns the old one, a cap is written as given, and a step
/// returns the row's read.
#[test]
fn the_floor_and_cap_are_set_as_given() {
    let mut m = clf(
        OnlineBaggingClassifierCfg {
            min_weight: 3.0,
            ..clf_cfg()
        },
        probe3(),
    );
    assert_eq!(m.replace_min_weight(7.0), 3.0);
    assert_eq!(m.cfg().min_weight, 7.0);
    assert_eq!(m.replace_min_weight(0.0), 7.0);
    m.replace_cap(Some(12_345));
    assert_eq!(m.cfg().max_state_bytes, Some(12_345));
    let got = m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(got.pred.len(), 4);
    assert!(got.pred[1..].iter().all(|v| v.is_finite()));

    let mut r = reg(
        OnlineBaggingRegressorCfg {
            min_weight: 3.0,
            ..reg_cfg()
        },
        Probe::regressor(&[1.0, 2.0]),
    );
    assert_eq!(r.replace_min_weight(7.0), 3.0);
    assert_eq!(r.cfg().min_weight, 7.0);
    r.replace_cap(Some(12_345));
    assert_eq!(r.cfg().max_state_bytes, Some(12_345));
}

/// The smallest cap a wrapper takes is what its own bytes and its members'
/// reserves need; a cap set reaches each member as its share, and a cap a
/// member refuses leaves the wrapper as it was.
#[test]
fn the_cap_is_split_among_the_members() {
    let own = ENSEMBLE_HEADER_BYTES + ENSEMBLE_POOL_LEAN_BYTES + ENSEMBLE_POOL_CALIBRATOR_BYTES;
    let meta = ENSEMBLE_BAG_MEMBER_META_BYTES;
    let mut p = probe3();
    p.bytes = 1000;
    let mut m = clf(clf_cfg(), p.clone());
    let needed = own + 1000 + 4 * (meta + 1000);
    assert_eq!(m.reserved_bytes(), needed);
    assert_eq!(m.min_cap_now(), needed);
    let fixed = own + 1000 + 4 * meta;
    let cap = fixed + 4 * 5000 + 3;
    m.set_state_cap(Some(cap)).unwrap();
    assert_eq!(m.cfg().max_state_bytes, Some(cap));
    for p in m.members() {
        assert_eq!(p.cap, Some(5000));
    }
    assert_eq!(m.template().cap, Some(5000));
    let before = m.clone();
    assert!(m.set_state_cap(Some(needed - 1)).is_err());
    assert_eq!(m, before);

    // A member that refuses a cap the sums would fit keeps the old one.
    p.least = 5000;
    let mut m = clf(clf_cfg(), p.clone());
    let before = m.clone();
    assert!(m.set_state_cap(Some(fixed + 4 * 4999)).is_err());
    assert_eq!(m, before);

    let mut p = Probe::regressor(&[1.0, 2.0]);
    p.bytes = 1000;
    let mut r = reg(reg_cfg(), p.clone());
    let needed = ENSEMBLE_HEADER_BYTES + 1000 + 3 * (meta + 1000);
    assert_eq!(r.reserved_bytes(), needed);
    assert_eq!(r.min_cap_now(), needed);
    let fixed = ENSEMBLE_HEADER_BYTES + 1000 + 3 * meta;
    r.set_state_cap(Some(fixed + 3 * 5000 + 2)).unwrap();
    for p in r.members() {
        assert_eq!(p.cap, Some(5000));
    }
    assert_eq!(r.template().cap, Some(5000));
    let before = r.clone();
    assert!(r.set_state_cap(Some(needed - 1)).is_err());
    assert_eq!(r, before);
    p.least = 5000;
    let mut r = reg(reg_cfg(), p);
    let before = r.clone();
    assert!(r.set_state_cap(Some(fixed + 3 * 4999)).is_err());
    assert_eq!(r, before);
}

/// A restored classifier is refused where any one part of it is not sound.
#[test]
fn each_unsound_part_of_a_classifier_is_told() {
    let cfg = OnlineBaggingClassifierCfg {
        method: BaggingMethod::Adwin,
        ..clf_cfg()
    };
    let mut good = clf(cfg, probe3());
    good.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert!(good.sound());
    assert!(good.clone().validate_restored().is_ok());
    type Change = fn(&mut Clf);
    let breaks: [(&str, Change); 15] = [
        ("cfg", |m| m.cfg.n_classes = 1),
        ("template outputs", |m| m.template.n_outputs = 2),
        ("lean", |m| m.pool_lean.age(f64::INFINITY)),
        ("calibrator", |m| m.pool_calibrator.age(-1.0)),
        ("weight below 0", |m| m.w_sum = -1.0),
        ("weight infinite", |m| m.w_sum = f64::INFINITY),
        ("labelled below 0", |m| m.labeled_weight = -1.0),
        ("labelled infinite", |m| m.labeled_weight = f64::INFINITY),
        ("a member missing", |m| {
            m.members.pop();
        }),
        ("a pending step missing", |m| {
            m.pending_d_clock.pop();
        }),
        ("a pending step below 0", |m| m.pending_d_clock[0] = -1.0),
        ("a pending step infinite", |m| {
            m.pending_d_clock[0] = f64::INFINITY;
        }),
        ("a detector too many", |m| {
            let d = m.detectors[0].clone();
            m.detectors.push(d);
        }),
        ("the template", |m| m.template.sound = false),
        ("a member", |m| m.members[2].sound = false),
    ];
    for (name, change) in breaks {
        let mut bad = good.clone();
        change(&mut bad);
        assert!(!bad.sound(), "{name}");
        assert!(bad.validate_restored().is_err(), "{name}");
    }
}

/// And a regressor.
#[test]
fn each_unsound_part_of_a_regressor_is_told() {
    let cfg = OnlineBaggingRegressorCfg {
        method: BaggingMethod::Adwin,
        ..reg_cfg()
    };
    let mut good = reg(cfg, Probe::regressor(&[1.0, 2.0]));
    good.step(&[0.5, 0.5], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    assert!(good.sound());
    assert!(good.clone().validate_restored().is_ok());
    type Change = fn(&mut Reg);
    let breaks: [(&str, Change); 16] = [
        ("cfg", |r| r.cfg.n_targets = 0),
        ("template features", |r| r.template.n_features = 0),
        ("template targets", |r| r.template.n_targets = 3),
        ("template outputs", |r| r.template.n_outputs = 3),
        ("weight below 0", |r| r.w_sum = -1.0),
        ("weight infinite", |r| r.w_sum = f64::INFINITY),
        ("a target weight missing", |r| {
            r.target_weights.pop();
        }),
        ("a target weight below 0", |r| r.target_weights[1] = -1.0),
        ("a target weight infinite", |r| {
            r.target_weights[1] = f64::INFINITY;
        }),
        ("a member missing", |r| {
            r.members.pop();
        }),
        ("a pending step missing", |r| {
            r.pending_d_clock.pop();
        }),
        ("a pending step below 0", |r| r.pending_d_clock[0] = -1.0),
        ("a pending step infinite", |r| {
            r.pending_d_clock[0] = f64::INFINITY;
        }),
        ("a detector too many", |r| {
            let d = r.detectors[0].clone();
            r.detectors.push(d);
        }),
        ("the template", |r| r.template.sound = false),
        ("a member", |r| r.members[2].sound = false),
    ];
    for (name, change) in breaks {
        let mut bad = good.clone();
        change(&mut bad);
        assert!(!bad.sound(), "{name}");
        assert!(bad.validate_restored().is_err(), "{name}");
    }
}

/// 53 errors, 11 rows without one and 31 more errors: the next error makes
/// ADWIN at `delta = 0.5` cut and leaves the window's mean at 0.8, the mean
/// before the row, to the bit.
fn feed_up_to_a_level_cut(d: &mut Adwin) {
    for i in 0..95 {
        d.update(if (53..64).contains(&i) { 0.0 } else { 1.0 });
    }
    assert_eq!(d.estimation(), 0.8);
    let mut next = d.clone();
    assert!(next.update(1.0), "a cut");
    assert_eq!(next.estimation(), 0.8);
}

/// A cut that leaves the mean error where it was is no rise: no member is
/// replaced, by either bagging wrapper.
#[test]
fn a_cut_that_leaves_the_mean_replaces_no_member() {
    let cfg = OnlineBaggingClassifierCfg {
        n_classes: 2,
        n_models: 1,
        method: BaggingMethod::Adwin,
        adwin_delta: 0.5,
        ..clf_cfg()
    };
    let mut m = clf(cfg, Probe::classifier(2, &[1.0, 0.0]));
    feed_up_to_a_level_cut(&mut m.detectors[0]);
    m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.detectors[0].estimation(), 0.8);
    assert_eq!(m.n_drifts_detected(), 0);

    let cfg = OnlineBaggingRegressorCfg {
        n_targets: 1,
        n_models: 1,
        method: BaggingMethod::Adwin,
        adwin_delta: 0.5,
        ..reg_cfg()
    };
    let mut r = reg(cfg, Probe::regressor(&[0.0]));
    // The regressor's detector scales by the window's range, 0 to 1 here.
    feed_up_to_a_level_cut(&mut r.detectors[0]);
    r.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(r.detectors[0].estimation(), 0.8);
    assert_eq!(r.n_drifts_detected(), 0);
}
