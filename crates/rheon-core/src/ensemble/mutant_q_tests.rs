//! The shared parts of the wrappers: what a member adapter hands to its
//! model, the class label and probabilities read from a row and a member,
//! the pooled lean, the shared settings, and the drift and clock helpers.

use super::probe::Probe;
use super::*;
use crate::model::OnlineModel;
use crate::{
    Decay, EwRidge, EwRidgeCfg, HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg,
    HoeffdingTreeRegressor, HoeffdingTreeRegressorCfg, Isotonic, IsotonicCfg, IsotonicOutOfBounds,
    RegLeafPrediction, TargetGaps, WindowClosed,
};

/// Every method but Oza's watches its members' errors.
#[test]
fn a_method_watches_errors_unless_it_is_ozas() {
    assert!(!BaggingMethod::Oza.uses_adwin());
    assert!(BaggingMethod::Adwin.uses_adwin());
    assert!(BaggingMethod::Leveraging(LeveragingRule::Half).uses_adwin());
}

fn ridge() -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 3,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        ridge: vec![0.1],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        solve_share: None,
        max_rows_between_solves: 1,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    })
    .unwrap()
}

fn row(i: usize) -> ([f64; 3], [Option<f64>; 2]) {
    let t = i as f64;
    let x = [(0.3 * t).sin(), (0.7 * t).cos(), (0.11 * t).sin()];
    let y = [Some(x[0] + 2.0 * x[1]), Some(x[2] - x[0])];
    (x, y)
}

/// The adapter over an [`OnlineModel`] is the model: its counts, its read
/// and its learning, to the bit.
#[test]
fn a_wrapped_model_is_the_model() {
    let mut a = OnlineModelMember(ridge());
    let mut b = ridge();
    assert_eq!(a.member_n_features(), 3);
    assert_eq!(a.member_n_targets(), 2);
    assert_eq!(a.member_n_outputs(), 2);
    for i in 0..30 {
        let (x, y) = row(i);
        let (mut got, mut want) = (Step::default(), Step::default());
        a.member_predict_into(&x, 1.0, &mut got);
        b.predict_with_into(&x, &[], 1.0, &mut want);
        assert_eq!(got.pred.len(), 2, "row {i}");
        for (p, q) in got.pred.iter().zip(&want.pred) {
            assert_eq!(p.to_bits(), q.to_bits(), "row {i}");
        }
        a.member_step_into(&x, &y, 1.0, 1.0, &mut got);
        b.step_into(&x, &y, 1.0, 1.0, &mut want);
    }
    assert_eq!(a.0.n_eff(), b.n_eff());
    assert!(a.0.n_eff() > 1.0);
}

/// A learner with no rule of its own for a repeated row takes it as one row
/// at the count times its weight, and a weight past the range as one row.
#[test]
fn a_repeated_row_is_one_row_at_the_count_times_the_weight() {
    let (mut a, mut b) = (ridge(), ridge());
    let mut s = Step::default();
    let (x, y) = row(1);
    a.member_step_repeated_into(&x, &y, 1.0, 2.0, 3, &mut s);
    b.step_into(&x, &y, 1.0, 6.0, &mut s);
    assert_eq!(a.n_eff(), 6.0);
    assert_eq!(a.n_eff(), b.n_eff());
    a.member_step_repeated_into(&x, &y, 1.0, f64::MAX, 3, &mut s);
    b.step_into(&x, &y, 1.0, f64::MAX, &mut s);
    assert_eq!(a.n_eff(), b.n_eff());
}

/// The adapter gives its model the cap it is given.
#[test]
fn a_wrapped_models_cap_reaches_the_model() {
    let iso = Isotonic::new(IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: IsotonicOutOfBounds::Nan,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    })
    .unwrap();
    let mut a = OnlineModelMember(iso);
    a.member_set_state_cap(Some(1)).unwrap();
    for i in 0..10 {
        a.member_step_into(
            &[i as f64],
            &[Some(i as f64)],
            1.0,
            1.0,
            &mut Step::default(),
        );
    }
    assert!(
        a.0.state_over_cap().is_some(),
        "the cap of one byte was not set"
    );
}

fn clf_tree() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 3,
        ..Default::default()
    })
    .unwrap()
}

fn reg_tree() -> HoeffdingTreeRegressor {
    HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
        n_features: 3,
        n_targets: 2,
        leaf_prediction: RegLeafPrediction::Mean,
        ..Default::default()
    })
    .unwrap()
}

/// A tree member's counts, bytes, read and learning are its tree's.
#[test]
fn a_tree_member_is_its_tree() {
    let mut c = clf_tree();
    assert_eq!(c.member_n_features(), 3);
    assert_eq!(c.member_n_targets(), 1);
    assert_eq!(c.member_n_outputs(), 4);
    assert_eq!(c.member_state_bytes(), c.state_bytes());
    assert!(c.member_state_bytes() > 1);
    let mut r = reg_tree();
    assert_eq!(r.member_n_features(), 3);
    assert_eq!(r.member_n_targets(), 2);
    assert_eq!(r.member_n_outputs(), 2);
    assert_eq!(r.member_state_bytes(), r.state_bytes());
    assert!(r.member_state_bytes() > 1);

    let (mut cw, mut rw) = (c.clone(), r.clone());
    for i in 0..40 {
        let (x, y) = row(i);
        let class = [Some((i % 3) as f64)];
        let mut s = Step::default();
        c.member_step_into(&x, &class, 1.0, 1.0, &mut s);
        cw.step_into(&x, &class, 1.0, 1.0, &mut s);
        r.member_step_into(&x, &y, 1.0, 1.0, &mut s);
        rw.step_into(&x, &y, 1.0, 1.0, &mut s);
    }
    assert_eq!(c.n_eff(), cw.n_eff());
    assert_eq!(c.n_eff(), 40.0);
    assert_eq!(r.n_eff(), rw.n_eff());
    assert_eq!(r.n_eff(), 40.0);
    let (x, y) = row(41);
    let (mut got, mut want) = (Step::default(), Step::default());
    c.member_predict_into(&x, 1.0, &mut got);
    cw.predict_with_into(&x, &[], 1.0, &mut want);
    assert!(!got.pred.is_empty());
    assert_eq!(got.pred, want.pred);
    r.member_predict_into(&x, 1.0, &mut got);
    rw.predict_with_into(&x, &[], 1.0, &mut want);
    assert!(!got.pred.is_empty());
    assert_eq!(got.pred, want.pred);

    // A count of three is three rows of weight 1.
    r.member_step_repeated_into(&x, &y, 1.0, 1.0, 3, &mut Step::default());
    assert_eq!(r.n_eff(), 43.0);
    c.member_step_repeated_into(&x, &[Some(1.0)], 1.0, 1.0, 3, &mut Step::default());
    assert_eq!(c.n_eff(), 43.0);
}

/// A tree member refuses a cap its structure cannot fit and takes one it
/// can.
#[test]
fn a_tree_member_refuses_a_cap_below_its_structure() {
    let mut c = clf_tree();
    let held = c.reserved_bytes();
    assert!(c.member_set_state_cap(Some(1)).is_err());
    assert_eq!(c.reserved_bytes(), held);
    assert_eq!(c.member_set_state_cap(Some(1 << 20)), Ok(()));
    let mut r = reg_tree();
    let held = r.reserved_bytes();
    assert!(r.member_set_state_cap(Some(1)).is_err());
    assert_eq!(r.reserved_bytes(), held);
    assert_eq!(r.member_set_state_cap(Some(1 << 20)), Ok(()));
}

/// The state of `m` with its configuration's `n_features` set to 0, as a
/// damaged file would hold it.
pub(crate) fn without_features<T: serde::Serialize + serde::de::DeserializeOwned>(m: &T) -> T {
    let bytes = rmp_serde::to_vec_named(m).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut edited = 0;
    if let rmpv::Value::Map(fields) = &mut v {
        for (k, val) in fields.iter_mut() {
            if k.as_str() == Some("cfg")
                && let rmpv::Value::Map(cfg) = val
            {
                for (k, val) in cfg.iter_mut() {
                    if k.as_str() == Some("n_features") {
                        *val = rmpv::Value::from(0);
                        edited += 1;
                    }
                }
            }
        }
    }
    assert_eq!(edited, 1);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rmp_serde::from_slice(&out).unwrap()
}

/// A tree member whose configuration could not have built it is unsound.
#[test]
fn a_damaged_tree_member_is_told() {
    let c = clf_tree();
    let r = reg_tree();
    assert!(c.member_sound());
    assert!(r.member_sound());
    assert!(!without_features(&c).member_sound());
    assert!(!without_features(&r).member_sound());
}

/// The lean is `A / B` clamped to `[0, 1]`.
#[test]
fn the_lean_is_the_clamped_ratio() {
    let lean = |cov, var| PoolLean { cov, var }.lean();
    assert_eq!(lean(0.4, 1.6), 0.25);
    assert_eq!(lean(3.0, 1.0), 1.0);
    assert_eq!(lean(-1.0, 2.0), 0.0);
    assert_eq!(lean(0.0, 2.0), 0.0);
}

/// Both sums age by the factor, and a factor of 1 leaves them.
#[test]
fn the_leans_sums_age_by_the_factor() {
    let mut l = PoolLean { cov: 0.4, var: 1.6 };
    l.age(0.5);
    assert_eq!((l.cov, l.var), (0.2, 0.8));
    l.age(1.0);
    assert_eq!((l.cov, l.var), (0.2, 0.8));
}

/// A row whose terms would carry either sum past the largest number adds to
/// neither, whichever it is that would.
#[test]
fn a_row_that_overflows_one_sum_adds_to_neither() {
    // Class 0 with these pools moves `A` by 0.2 and `B` by 0.02.
    let pools = [0.0, 1.0, 0.1, 0.9];
    for (cov, var) in [(f64::MAX, 0.0), (0.0, f64::MAX)] {
        let mut l = PoolLean { cov, var };
        l.learn(&pools, 0, f64::MAX);
        assert_eq!((l.cov, l.var), (cov, var));
    }
}

/// A class label is a whole number from 0 to the classes' count less one.
#[test]
fn a_class_label_is_a_whole_number_of_a_class() {
    let label = |v: f64| parse_class_label(&[Some(v)], 3);
    for k in 0..3 {
        assert_eq!(label(k as f64), Some(k));
    }
    for bad in [-1.0, 0.5, 2.5, 3.0, 4.0, f64::NAN, f64::INFINITY] {
        assert_eq!(label(bad), None, "{bad}");
    }
    assert_eq!(parse_class_label(&[None], 3), None);
    assert_eq!(parse_class_label(&[], 3), None);
}

fn probs(n: usize, pred: &[f64]) -> (Option<usize>, Vec<f64>) {
    let step = Step {
        pred: pred.to_vec(),
        ..Step::default()
    };
    let mut p = vec![-7.0; n];
    let class = extract_clf_probs(&step, n, &mut p);
    (class, p)
}

/// A member's `[class, p_0, ..]` is read as its probabilities, normalized,
/// and the class of the largest, the first of a tie.
#[test]
fn a_multiclass_read_is_normalized_and_its_argmax() {
    let (class, p) = probs(3, &[9.0, 1.0, 2.0, 1.0]);
    assert_eq!(class, Some(1));
    assert_eq!(p, [0.25, 0.5, 0.25]);
    assert_eq!(probs(3, &[0.0, 0.2, 0.4, 0.4]).0, Some(1));
    assert_eq!(probs(3, &[0.0, 0.1, 0.2, 0.7]).0, Some(2));
    assert_eq!(probs(2, &[0.0, 0.25, 0.25]), (Some(0), vec![0.5, 0.5]));
    // Not a distribution: a value below 0 or not finite, or no mass.
    assert_eq!(probs(3, &[0.0, 0.5, -0.25, 0.5]).0, None);
    assert_eq!(probs(3, &[0.0, 0.5, f64::INFINITY, 0.5]).0, None);
    assert_eq!(probs(3, &[0.0, 0.5, f64::NAN, 0.5]).0, None);
    assert_eq!(probs(3, &[0.0, 0.0, 0.0, 0.0]).0, None);
    assert_eq!(probs(2, &[0.0, f64::MAX, f64::MAX]).0, None);
    // Too short for the classes, and not a binary learner's one number.
    assert_eq!(probs(3, &[0.2, 0.3, 0.5]).0, None);
    assert_eq!(probs(3, &[0.7]).0, None);
}

/// A binary learner's one number is the second class's probability, clamped
/// to the unit interval, the first class at a tie.
#[test]
fn a_binary_probability_is_split_between_the_classes() {
    assert_eq!(probs(2, &[0.25]), (Some(0), vec![0.75, 0.25]));
    assert_eq!(probs(2, &[0.8]), (Some(1), vec![1.0 - 0.8, 0.8]));
    assert_eq!(probs(2, &[0.5]), (Some(0), vec![0.5, 0.5]));
    assert_eq!(probs(2, &[1.7]), (Some(1), vec![0.0, 1.0]));
    assert_eq!(probs(2, &[-0.7]), (Some(0), vec![1.0, 0.0]));
    assert_eq!(probs(2, &[f64::NAN]).0, None);
    assert_eq!(probs(2, &[]).0, None);
}

fn shared(width: u64, buckets: usize, min_weight: f64) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    validate_shared_ensemble_cfg("bag", 1, width, buckets, min_weight, None, &mut no);
    no.finish()
}

/// The window is at least its least, the buckets at least 2, and
/// `min_weight` finite and not below 0.
#[test]
fn the_shared_settings_are_refused_outside_their_ranges() {
    assert_eq!(shared(MIN_ENSEMBLE_ADWIN_MAX_WIDTH, 2, 0.0), Ok(()));
    assert_eq!(shared(1000, 9, 2.5), Ok(()));
    for bad in [0, MIN_ENSEMBLE_ADWIN_MAX_WIDTH - 1] {
        let err = shared(bad, 5, 0.0).unwrap_err();
        assert!(err.contains("adwin_max_width"), "{bad}: {err}");
    }
    for bad in [0, 1] {
        let err = shared(2048, bad, 0.0).unwrap_err();
        assert!(err.contains("adwin_max_buckets"), "{bad}: {err}");
    }
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let err = shared(2048, 5, bad).unwrap_err();
        assert!(err.contains("min_weight"), "{bad}: {err}");
    }
}

/// A wrapper's decay is its base's, refused where that is no decay.
#[test]
fn a_decay_that_is_none_is_refused() {
    let check = |d| {
        let mut no = crate::Refusals::new();
        validate_ensemble_decay("bag", d, &mut no);
        no.finish()
    };
    assert_eq!(check(Decay::Halflife(3.0)), Ok(()));
    assert!(check(Decay::Halflife(0.0)).is_err());
}

/// A classifier's template emits its class and every class's probability, or,
/// for two classes, one probability.
#[test]
fn a_template_emits_its_classes_probabilities() {
    let take = |classes: usize, outputs: usize, features: usize| {
        let mut p = Probe::classifier(classes, &vec![0.0; classes]);
        p.n_outputs = outputs;
        p.n_features = features;
        validate_clf_template("bag", &p, classes)
    };
    assert_eq!(take(3, 4, 1), Ok(()));
    assert_eq!(take(2, 3, 1), Ok(()));
    assert_eq!(take(2, 1, 1), Ok(()));
    assert!(take(3, 4, 0).is_err());
    assert!(take(3, 1, 1).is_err());
    assert!(take(3, 3, 1).is_err());
    assert!(take(2, 5, 1).is_err());
}

/// The member a drift replaces is the one of the highest estimated error, the
/// first of a tie.
#[test]
fn the_worst_member_is_the_first_of_the_highest_errors() {
    let dets = |errs: &[usize]| -> Vec<Adwin> {
        errs.iter()
            .map(|&ones| {
                let mut d = new_clf_adwin(0.002, 2048, 5);
                for i in 0..8 {
                    d.update(if i < ones { 1.0 } else { 0.0 });
                }
                assert_eq!(d.estimation(), ones as f64 / 8.0);
                d
            })
            .collect()
    };
    assert_eq!(worst_adwin_idx(&dets(&[1, 4, 2])), 1);
    assert_eq!(worst_adwin_idx(&dets(&[5, 1])), 0);
    assert_eq!(worst_adwin_idx(&dets(&[1, 2, 6])), 2);
    assert_eq!(worst_adwin_idx(&dets(&[4, 4, 1])), 0);
    assert_eq!(worst_adwin_idx(&[]), 0);
}

/// A skipped row's clock is added to each pending step, one that would
/// overflow it left out.
#[test]
fn a_skipped_rows_clock_is_added_to_each_pending_step() {
    let mut pending = [1.0, 2.0, f64::MAX];
    carry_d_clock(&mut pending, 3.0);
    assert_eq!(pending, [4.0, 5.0, f64::MAX]);
    carry_d_clock(&mut pending, f64::MAX);
    assert_eq!(pending, [f64::MAX, f64::MAX, f64::MAX]);
}
