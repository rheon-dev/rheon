use super::*;

/// Three classes over two features, with no row yet.
fn model() -> Ordinal {
    Ordinal::new(OrdinalCfg {
        n_features: 2,
        ..OrdinalCfg::default()
    })
    .unwrap()
}

/// The thresholds are `a_1`, then each `a_j`'s exponential on the last; the
/// coefficients are the slopes, then the thresholds.
#[test]
fn the_coefficients_are_the_slopes_and_the_thresholds() {
    let mut m = model();
    m.params = vec![-0.5, 0.25_f64.ln(), 3.0, -2.0];
    let t = [-0.5, -0.5 + 0.25];
    assert_eq!(m.thresholds(), t);
    assert_eq!(m.slopes(), [3.0, -2.0]);
    assert_eq!(m.params(), [-0.5, 0.25_f64.ln(), 3.0, -2.0]);
    assert_eq!(m.coefficients(), vec![vec![3.0, -2.0, t[0], t[1]]]);
    let mut dst = [0.0; 4];
    assert!(m.coefficient_row_into(0, &mut dst));
    assert_eq!(dst, [3.0, -2.0, t[0], t[1]]);
    assert!(!m.coefficient_row_into(1, &mut dst));
    assert!(!m.coefficient_row_into(0, &mut [0.0; 3]));
}

/// The counts a model reports are those it holds: the weights, the start's
/// rows and bytes, its passes, its failures, its latches.
#[test]
fn the_reported_counts_are_the_states() {
    let mut m = model();
    assert_eq!(m.cfg().n_features, 2);
    // Frozen rows take the room of their sums, `m (m + 3) / 2 = 14` numbers
    // in rows of 5, and none where none is frozen.
    assert_eq!(m.frozen_room(), 0);
    m.start.frozen = 9;
    assert_eq!(m.frozen_room(), 3);
    m.start.frozen = 0;
    assert_eq!((m.n_features(), m.n_outputs()), (2, 4));
    assert_eq!(m.n_targets(), 1);
    assert_eq!((m.n_eff(), m.labeled_weight()), (0.0, 0.0));
    assert!(!m.started());
    m.w_sum = 7.0;
    m.w_label = 5.0;
    m.start.rows = vec![0.0; 10];
    m.start.frozen_gram = vec![0.0; 3];
    m.start.frozen_score = vec![0.0; 2];
    m.start.passes = 4;
    m.solve_failures = 3;
    assert_eq!((m.n_eff(), m.labeled_weight()), (7.0, 5.0));
    // Rows of 5 numbers: two of them.
    assert_eq!((m.held_rows(), m.buffered()), (2, 2));
    assert_eq!(m.buffer_bytes(), 8 * 15);
    assert_eq!(m.grown_bytes(), Some(8 * 15));
    assert_eq!(m.solve_failures(), 3);
    let status = m.refit_status();
    assert_eq!(status.len(), 1);
    let s = status[0];
    assert_eq!(
        (
            s.learned,
            s.done,
            s.passes,
            s.abandoned,
            s.failed,
            s.at_room
        ),
        (2, false, 4, false, false, false)
    );
    m.start.done = true;
    assert!(m.started() && m.refit_status()[0].done);
}

/// Reaching the room latches once and is said once.
#[test]
fn the_room_is_said_once() {
    let mut m = model();
    assert_eq!(m.take_room_notice(), None);
    m.reach_room();
    assert!(m.start.at_room && m.refit_status()[0].at_room);
    assert_eq!(m.take_room_notice(), Some(0));
    assert_eq!(m.take_room_notice(), None);
    m.reach_room();
    assert_eq!(m.take_room_notice(), None);
}

/// The class no row took is said once, and none where all were taken.
#[test]
fn a_class_no_row_took_is_said_once() {
    let mut m = model();
    assert_eq!(m.take_class_notice(), None);
    m.class_w = vec![1.0, 0.0, 2.0];
    m.class_notice = true;
    assert_eq!(m.take_class_notice(), Some(1));
    assert_eq!(m.take_class_notice(), None);
    m.class_w = vec![1.0, 1.0, 2.0];
    m.class_notice = true;
    assert_eq!(m.take_class_notice(), None);
}

/// The coefficients are reported with a fit installed whose levels the rows
/// place.
#[test]
fn coefficients_are_reported_with_a_fit_and_placed_levels() {
    let mut m = model();
    m.class_w = vec![40.0, 40.0, 40.0];
    m.class_w2 = 120.0;
    assert!(!m.reports());
    m.start.installed = true;
    assert!(m.reports());
    m.class_w = vec![119.0, 0.0, 1.0];
    assert!(!m.reports());
}

/// A label is a class index below the count; anything else is none.
#[test]
fn a_label_is_a_class_index() {
    let m = model();
    for (y, want) in [
        (Some(0.0), Some(0)),
        (Some(2.0), Some(2)),
        (Some(3.0), None),
        (Some(-1.0), None),
        (Some(0.5), None),
        (Some(f64::NAN), None),
        (None, None),
    ] {
        assert_eq!(m.label(&[y]), want, "{y:?}");
    }
    assert_eq!(m.label(&[]), None);
}

/// A buffered row weighs its weight times the decay since it came.
#[test]
fn a_buffered_row_weighs_its_decayed_weight() {
    let mut m = model();
    m.start.decay = 0.25;
    m.start.rows = vec![0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 3.0, 0.5];
    assert_eq!(m.buffer_weights(), [0.5, 1.5]);
}

/// A fit is dead where its thresholds are not strictly increasing, its
/// predictor at the mean row is not finite, or a class has no probability
/// there.
#[test]
fn a_dead_fit_gives_a_class_no_probability() {
    let mut m = model();
    m.params = vec![0.0, 0.0, 1.0, -1.0];
    assert!(!m.dead());
    // The gap `exp(-800)` underflows to 0: two thresholds meet.
    m.params = vec![0.0, -800.0, 1.0, -1.0];
    assert!(m.dead());
    m.params = vec![f64::NEG_INFINITY, 0.0, 1.0, -1.0];
    assert!(m.dead());
    m.params = vec![0.0, f64::INFINITY, 1.0, -1.0];
    assert!(m.dead());
    m.params = vec![0.0, 0.0, f64::INFINITY, -1.0];
    m.mean = vec![1.0, 0.0, 0.0];
    assert!(m.dead());
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 2,
        link: OrdinalLink::Cloglog,
        ..OrdinalCfg::default()
    })
    .unwrap();
    m.params = vec![0.0, 0.0, 1.0, 0.0];
    assert!(!m.dead());
    // `η = 2 · -360`: `e^(θ + 720)` overflows, and the top class is
    // unscored.
    m.params = vec![0.0, 0.0, 2.0, 0.0];
    m.mean = vec![-360.0, 0.0, 0.0];
    assert!(m.dead());
    // At `η = 720` every class still has a probability in the doubles.
    m.mean = vec![360.0, 0.0, 0.0];
    assert!(!m.dead());
}

/// A fit starts again on a row that outweighs what the decay has left of the
/// rows before it, once those weigh less than one row and a try has run.
#[test]
fn a_history_of_less_than_one_row_is_forgotten() {
    let mut m = model();
    m.w_label = 2.0;
    m.start.learned = 2;
    m.start.tried = 1;
    // 0.25 · 2 = 0.5 of a row left, less than the row of 1.
    assert!(m.forgets(0.25, 1.0));
    assert!(!m.forgets(0.25, 0.5), "not less than the row");
    assert!(!m.forgets(0.5, 2.0), "a whole row left");
    m.start.tried = 0;
    assert!(!m.forgets(0.25, 1.0), "no try has run");
    m.start.done = true;
    assert!(m.forgets(0.25, 1.0), "committed");
    let mut fresh = model();
    fresh.start.tried = 1;
    assert!(!fresh.forgets(0.25, 1.0), "nothing to forget");
}

/// A fit is as new with no labeled weight, no curvature and no row learned,
/// all three.
#[test]
fn a_new_fit_has_no_weight_curvature_or_row() {
    let mut m = model();
    assert!(m.fresh());
    m.w_label = 1.0;
    assert!(!m.fresh());
    m.w_label = 0.0;
    m.gram[2] = 1.0;
    assert!(!m.fresh());
    m.gram[2] = 0.0;
    m.start.learned = 1;
    assert!(!m.fresh());
}

/// The one target's weight is the labeled weight; under a floor read by
/// Kish's size it reports that size, and otherwise none.
#[test]
fn the_targets_weight_and_kish_size_are_reported() {
    let mut m = model();
    m.w_label = 4.0;
    let mut out = vec![9.0, 9.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [4.0]);
    assert!(!m.min_weight_kish());
    let mut kish = Vec::new();
    assert!(!m.target_kish_into(&mut kish));
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    assert!(m.target_kish_into(&mut kish));
    // Taken up with 4 rows' weight already learned: read as 4 rows.
    assert_eq!(kish, [4.0]);
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
}
