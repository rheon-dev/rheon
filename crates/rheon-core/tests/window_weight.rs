//! One window weight convention (hard rule 8; review 584, M16-5 and M22-3):
//! the weight a row reports, and every floor it is held to, is the weight
//! of the rows its reported fit is read from. Under a window of clock units
//! that is the window at the row's own stamp, the rows that have left by
//! then out, in the step and in a read without one. And a model's null
//! names its own reason, decided at the read that writes it (review 584,
//! P4a-5 and M21-2).

use rheon_core::*;

/// Six rows in `(0, 5]`, then a row at 14.9 under a window of 10 clock
/// units: only the rows after 4.9 are in its window, the one at 5.
const STAMPS: [f64; 7] = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 14.9];

fn expectile(min_weight: f64) -> Expectile {
    Expectile::new(ExpectileCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        expectile: 0.6,
        ridge: 1e-6,
        min_weight,
        refit_rows: 0,
        refit_clock: None,
        window_rows: None,
        window_clock: Some(10.0),
        closed: WindowClosed::Right,
        max_state_bytes: None,
        adaptive_refit: false,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    })
    .unwrap()
}

fn hawkes(min_weight: f64) -> Hawkes {
    Hawkes::new(HawkesCfg {
        n_targets: 1,
        kernel_decays: vec![1.0],
        decay: Decay::Halflife(f64::INFINITY),
        min_weight,
        window_events: None,
        window_clock: Some(10.0),
        closed: WindowClosed::Right,
        max_state_bytes: None,
    })
    .unwrap()
}

/// Feed the six rows, then step the row at 14.9: the step's report, which
/// the contract's parity holds a read without the step to.
fn last_row<M: OnlineModel>(mut m: M) -> Step {
    let mut prev = 0.0;
    for (i, &t) in STAMPS[..6].iter().enumerate() {
        m.stamp_next(Stamp::from(t));
        let y = 0.25 * i as f64;
        m.step(&[0.1 * i as f64], &[Some(y)], t - prev, 1.0);
        prev = t;
    }
    let t = STAMPS[6];
    m.stamp_next(Stamp::from(t));
    m.step(&[0.3], &[Some(1.0)], t - prev, 1.0)
}

/// Failure (1) of M22-3 on `expectile`: the row at 14.9 reads the fit of
/// the one row left in its window and reports that weight, 1, so a floor of
/// 5 withholds it and the weight says why; it reported 6, passed the floor
/// and served the fit of one row. A floor of 1 serves it.
#[test]
fn expectile_reports_and_gates_on_the_window_at_the_row() {
    for floor in [5.0, 1.0] {
        let s = last_row(expectile(floor));
        assert_eq!(s.n_eff, 1.0, "floor {floor}: one row in the window at 14.9");
        assert_eq!(s.target_weight(0), 1.0, "floor {floor}");
        assert_eq!(
            s.pred[0].is_nan(),
            floor > 1.0,
            "floor {floor}: {:?}",
            s.pred
        );
    }
}

/// Failure (1) on `hawkes`: the same rows, each an event.
#[test]
fn hawkes_reports_and_gates_on_the_window_at_the_row() {
    let s = last_row(hawkes(5.0));
    assert_eq!(s.n_eff, 1.0, "the window at 14.9 holds one event");
    assert!(s.pred.iter().all(|p| p.is_nan()), "the floor withholds it");
    // Not named for its events: the floor's, which the weight says.
    assert_eq!(s.withheld, Reason::None);
}

/// Both sides of the floor on `hawkes`, inside the window: at 6.0 every
/// row of the six is in, the weight 6 meets a floor of 6 and the row
/// reads; a floor of 7 withholds it.
#[test]
fn hawkes_inside_the_window_meets_its_floor_on_its_weight() {
    for (floor, reads) in [(6.0, true), (7.0, false)] {
        let mut m = hawkes(floor);
        let mut prev = 0.0;
        for &t in &STAMPS[..6] {
            m.stamp_next(Stamp::from(t));
            m.step(&[], &[Some(1.0)], t - prev, 1.0);
            prev = t;
        }
        m.stamp_next(Stamp::from(6.0));
        let s = m.step(&[], &[Some(1.0)], 6.0 - prev, 1.0);
        assert_eq!(s.n_eff, 6.0);
        assert_eq!(
            s.pred.iter().any(|p| !p.is_nan()),
            reads,
            "floor {floor}: {:?}",
            s.pred
        );
    }
}

/// M21-2: a clock-windowed `ddsketch`, rows 13 apart under a window of 25.
/// Before each step the window holds the two rows before; at the row's
/// stamp the older has left, the read is of one row, and a level of 0.4 is
/// past what one row identifies (`0.4·2 < 1`): withheld, and named so,
/// where the state before the row identified it and the row said nothing.
#[test]
fn a_clock_windowed_ddsketch_names_the_level_its_read_does_not_identify() {
    let mut m = DdSketchModel::new(DdSketchModelCfg {
        n_targets: 1,
        relative_accuracy: 0.02,
        levels: vec![0.4],
        window_rows: None,
        window_clock: Some(25.0),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    })
    .unwrap();
    let mut named = 0;
    for i in 0..12 {
        let t = 13.0 * i as f64;
        m.stamp_next(Stamp::from(t));
        let ahead = m.predict_at(&[], if i == 0 { 0.0 } else { 13.0 }, Stamp::from(t));
        let s = m.step(
            &[],
            &[Some(1.0 + i as f64)],
            if i == 0 { 0.0 } else { 13.0 },
            1.0,
        );
        if i >= 2 {
            assert_eq!(s.n_eff, 1.0, "row {i}: one row in the window at its stamp");
            assert!(
                s.pred[0].is_nan(),
                "row {i}: 0.4 of one row is not identified"
            );
            assert_eq!(s.withheld, Reason::LevelBeyondSample, "row {i}");
            assert_eq!(
                ahead.withheld, s.withheld,
                "row {i}: the read without the step"
            );
            assert_eq!(ahead.target_weight(0), s.target_weight(0), "row {i}");
            named += 1;
        }
    }
    assert_eq!(named, 10);
}

/// Failure (2) of M22-3 on `isotonic` and `krls`: the six rows, then the row
/// at 14.9. Each model withholds on its trimmed weight, 1, and reports that
/// weight, per target, so the stream's floor reads the same number and
/// names `below_min_weight` -- where it read the six stored and, finding
/// nothing below the floor, named the null `not_identified`.
#[test]
fn isotonic_and_krls_report_the_weight_they_withheld_on() {
    let iso = Isotonic::new(IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: IsotonicOutOfBounds::Clip,
        min_weight: 5.0,
        window_rows: None,
        window_clock: Some(10.0),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    })
    .unwrap();
    let s = last_row(iso);
    assert_eq!(s.target_weight(0), 1.0);
    assert!(s.pred[0].is_nan());
    let krls = Krls::new(KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        kernel: KernelKind::Rbf,
        gamma: None,
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 0.5,
        max_atoms: None,
        ald_threshold: None,
        window_rows: None,
        window_clock: Some(10.0),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 5.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    })
    .unwrap();
    let s = last_row(krls);
    assert_eq!(s.target_weight(0), 1.0);
    assert!(s.pred[0].is_nan());
}

/// Failure (3) of M22-3 on `realized`: a window of 5 units and a halt of
/// 60. The row the halt ends on reads the window at its stamp, empty, with
/// a weight of 0, where it reported the variance of the rows before the
/// halt with a full weight, a row no floor could tell from a live one.
#[test]
fn realized_reads_an_empty_window_after_a_halt() {
    let mut m = Realized::new(RealizedCfg {
        window_clock: Some(5.0),
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 1.0,
        window_rows: None,
        closed: WindowClosed::Right,
        lm_window_rows: None,
        lm_alpha: REALIZED_LM_ALPHA,
        max_state_bytes: None,
    })
    .unwrap();
    let mut t = 0.0;
    let mut last = None;
    for i in 0..20 {
        let d = if i == 0 { 0.0 } else { 0.5 };
        t += d;
        m.stamp_next(Stamp::from(t));
        last = Some(m.step(&[], &[Some(0.01 * ((i % 3) as f64 - 1.0))], d, 1.0));
    }
    assert!(last.unwrap().n_eff > 5.0);
    t += 60.0;
    m.stamp_next(Stamp::from(t));
    let s = m.step(&[], &[Some(0.01)], 60.0, 1.0);
    assert_eq!(s.n_eff, 0.0, "the halt emptied the window at the row");
    assert_eq!(s.target_weight(0), 0.0);
    assert!(s.pred[0].is_nan(), "a floor of 1 withholds an empty window");
}
