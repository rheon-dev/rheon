//! The classifier's accessors, label rule, floor, explicit-stamp reads and
//! the byte-cap bookkeeping of a clock window.

use super::*;
use crate::Stamp;

fn clock_cfg(max_state_bytes: Option<u64>) -> KnnClassifierCfg {
    KnnClassifierCfg {
        knn: KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: None,
            window_clock: Some(1000.0),
            max_state_bytes,
            ..KnnCfg::default()
        },
        n_classes: 3,
    }
}

fn rows_cfg() -> KnnClassifierCfg {
    KnnClassifierCfg {
        knn: KnnCfg {
            n_features: 1,
            n_neighbors: 1,
            window_rows: Some(8),
            ..KnnCfg::default()
        },
        n_classes: 3,
    }
}

#[test]
fn the_accessors_report_the_settings_rows_and_bytes() {
    let cfg = rows_cfg();
    let mut m = KnnClassifier::new(cfg.clone()).unwrap();
    assert_eq!(m.cfg(), &cfg);
    assert_eq!(m.window_len(), 0);
    for i in 0..3 {
        m.step(&[f64::from(i)], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.window_len(), 3);
    assert_eq!(m.bytes(), cfg.knn.fixed_bytes(1));
    let c = clock_cfg(None);
    let mut t = KnnClassifier::new(c.clone()).unwrap();
    assert_eq!(t.last_stamp(), None);
    for i in 0..2 {
        t.stamp_next(Stamp::from(5.0 + f64::from(i)));
        t.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(t.last_stamp(), Some(Stamp::from(6.0)));
    assert_eq!(t.bytes(), c.knn.fixed_bytes(1) + 2 * c.knn.row_bytes(1));
}

/// Only an index of a class is a label.
#[test]
fn a_value_that_is_no_class_index_labels_nothing() {
    let mut m = KnnClassifier::new(rows_cfg()).unwrap();
    for y in [f64::NAN, -1.0, 1.5, 3.0, 5.0] {
        m.step(&[0.0], &[Some(y)], 1.0, 1.0);
        assert_eq!(m.labeled_weight(), 0.0, "{y}");
    }
    m.step(&[0.0], &[Some(2.0)], 1.0, 1.0);
    assert_eq!(m.labeled_weight(), 1.0);
}

#[test]
fn a_floor_is_reached_at_equality_and_a_class_tops_the_others() {
    let mut cfg = rows_cfg();
    cfg.knn.min_weight = 2.0;
    cfg.knn.n_neighbors = 3;
    let mut m = KnnClassifier::new(cfg).unwrap();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    m.step(&[0.1], &[Some(2.0)], 1.0, 1.0);
    assert!(m.predict(&[0.0], 1.0).pred.iter().all(|v| v.is_nan()));
    m.step(&[0.2], &[Some(2.0)], 1.0, 1.0);
    // Three neighbors: one of class 1, two of class 2.
    let p = m.predict(&[0.0], 1.0);
    assert_eq!(p.pred.len(), 4);
    assert_eq!(p.pred[0], 2.0);
    assert!((p.pred[3] - 2.0 / 3.0).abs() < 1e-15);
    let mut eq = KnnClassifier::new(KnnClassifierCfg {
        knn: KnnCfg {
            min_weight: 1.0,
            ..rows_cfg().knn
        },
        n_classes: 3,
    })
    .unwrap();
    eq.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(eq.predict(&[0.0], 1.0).pred[0], 0.0, "a floor met exactly");
}

/// A floor handed to the read stands in for the model's own, which it leaves
/// as it was.
#[test]
fn a_floor_passed_at_the_read_stands_in_for_the_models_own() {
    let mut cfg = rows_cfg();
    cfg.knn.min_weight = 100.0;
    let mut m = KnnClassifier::new(cfg).unwrap();
    m.step(&[0.0], &[Some(2.0)], 1.0, 1.0);
    let free = m.predict_with_floor(&[0.0], &[None], 1.0, 0.0);
    assert_eq!(free.pred, vec![2.0, 0.0, 0.0, 1.0]);
    assert_eq!(m.cfg().knn.min_weight, 100.0);
}

/// A read at a stamp sees the window as it stands there.
#[test]
fn a_read_at_a_stamp_drops_what_has_left_by_then() {
    let mut cfg = clock_cfg(None);
    cfg.knn.window_clock = Some(10.0);
    let mut m = KnnClassifier::new(cfg).unwrap();
    for (t, c) in [(1.0, 1.0), (2.0, 2.0)] {
        m.stamp_next(Stamp::from(t));
        m.step(&[t], &[Some(c)], 1.0, 1.0);
    }
    let near = m.predict_at(&[2.0], 1.0, Stamp::from(3.0));
    assert_eq!(near.pred, vec![2.0, 0.0, 0.0, 1.0]);
    let later = m.predict_at(&[2.0], 1.0, Stamp::from(500.0));
    assert!(later.pred.iter().all(|v| v.is_nan()) && later.pred.len() == 4);
    assert_eq!(later.n_eff, 0.0);
    let floored = m.predict_with_floor_at(&[2.0], 1.0, Stamp::from(3.0), 5.0);
    assert!(floored.pred.iter().all(|v| v.is_nan()) && floored.pred.len() == 4);
    assert_eq!(floored.n_eff, 2.0);
    // The accessor reads at the stamp handed for the next row.
    m.stamp_next(Stamp::from(500.0));
    assert_eq!(m.n_eff(), 0.0);
}

/// Half the cap warns once, naming the bytes held; a row that would pass the
/// cap is not learned and is remembered.
#[test]
fn a_clock_window_warns_at_half_the_cap_and_stops_at_it() {
    let base = clock_cfg(None);
    let (fixed, row) = (base.knn.fixed_bytes(1), base.knn.row_bytes(1));
    let cap = fixed + 4 * row;
    let cfg = clock_cfg(Some(cap));
    let mut m = KnnClassifier::new(cfg.clone()).unwrap();
    assert!(!m.state_warned());
    assert_eq!(m.take_state_warning(), None);
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.state_row_bytes(), Some(row));
    assert_eq!(m.held_state(), Some((fixed, cap)));
    let mut warned = None;
    for i in 1..=6u32 {
        m.stamp_next(Stamp::from(f64::from(i)));
        m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
        if warned.is_none() && m.state_warned() {
            warned = Some(u64::from(i));
        }
    }
    // The first row past half: fixed + k rows > cap / 2.
    let k = (1..).find(|k| 2 * (fixed + k * row) > cap).unwrap();
    assert_eq!(warned, Some(k));
    assert_eq!(m.take_state_warning(), Some((fixed + k * row, cap)));
    assert_eq!(m.take_state_warning(), None, "once");
    assert_eq!(m.window_len(), 4);
    assert_eq!(m.state_over_cap(), Some((fixed + 5 * row, cap)));
    assert_eq!(m.held_state(), Some((fixed + 4 * row, cap)));
    let mut said = KnnClassifier::new(cfg).unwrap();
    said.mark_state_warned();
    assert!(said.state_warned());
    for i in 1..=4u32 {
        said.stamp_next(Stamp::from(f64::from(i)));
        said.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(said.take_state_warning(), None, "marked, so not said again");
    m.set_state_cap(Some(cap + row));
    assert_eq!(m.state_over_cap(), Some((fixed + 5 * row, cap + row)));
    // A row window holds no bytes the data sizes.
    let r = KnnClassifier::new(rows_cfg()).unwrap();
    assert_eq!(r.held_state(), None);
    assert_eq!(r.state_row_bytes(), None);
}

#[test]
fn a_model_counts_its_features_targets_and_outputs() {
    let mut cfg = rows_cfg();
    cfg.knn.n_features = 3;
    let m = KnnClassifier::new(cfg).unwrap();
    assert_eq!(OnlineModel::n_targets(&m), 1);
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_outputs(&m), 4);
}

/// A restored row's label must be a class of the restored settings: the
/// largest index is, the class count is not.
#[test]
fn a_restored_label_must_be_below_the_class_count() {
    let mut m = KnnClassifier::new(rows_cfg()).unwrap();
    m.step(&[0.0], &[Some(2.0)], 1.0, 1.0);
    let state = m.state();
    assert!(KnnClassifier::restore(&state).is_ok());
    let mut fewer = m.clone();
    fewer.cfg.n_classes = 2;
    assert!(KnnClassifier::restore(&fewer.state()).is_err());
}

/// A clock window bounds the clock it holds, closed only under `both`; a
/// row window bounds none. Every row writes the weights it gated on, which
/// the accessor reads.
#[test]
fn the_window_says_what_clock_it_holds_and_what_weights_a_row_gates_on() {
    for closed in [crate::WindowClosed::Right, crate::WindowClosed::Both] {
        let mut c = clock_cfg(None);
        c.knn.closed = closed;
        let m = KnnClassifier::new(c).unwrap();
        let b = m.state_clock_span().expect("a clock window");
        assert_eq!((b.span, b.span_ns, b.clears_on_gap), (1000.0, None, false));
        assert_eq!(b.inclusive, closed == crate::WindowClosed::Both);
    }
    let mut m = KnnClassifier::new(rows_cfg()).unwrap();
    assert!(m.state_clock_span().is_none());
    assert!(m.row_writes_weights());
    m.step(&[0.0], &[Some(1.0)], 1.0, 2.0);
    let mut w = vec![9.0, 9.0];
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![2.0]);
}
