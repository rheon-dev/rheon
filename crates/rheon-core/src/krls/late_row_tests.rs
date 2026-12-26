//! A row learned late, behind rows already learned: its weight is its own
//! times `age`, the decay it has taken, and it counts as `age` of a row.

use super::*;

/// The rows' mean weight is `Σλ^a w / Σλ^a` of their own weights `w`: after
/// ten rows of weight 1, a row of its own weight 2 learned at age 1/4 (a
/// weight of 1/2) gives `(10 + 2/4) / (10 + 1/4)`, where the row read as one
/// in its place would be a light one, at `(10 + 1/2) / 11`. The age is held
/// for one row.
#[test]
fn a_late_row_counts_as_its_age_of_a_row_in_the_mean_weight() {
    let cfg = KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: false,
        kernel: KernelKind::Rbf,
        gamma: Some(1.0),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 1.0,
        max_atoms: Some(100),
        ald_threshold: Some(1e-3),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(2.5),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: Some(64 << 20),
    };
    let mut m = Krls::new(cfg).unwrap();
    let unit = |m: &Krls| match &m.mode {
        Mode::Ald(a) => a.unit,
        Mode::Window(_) => unreachable!(),
    };
    for i in 0..10 {
        let x = f64::from(i) * 0.3;
        m.step(&[x], &[Some(x.sin())], 0.0, 1.0);
    }
    m.hold_row_age(0.25, 5.0);
    m.step(&[0.4], &[Some(1.0)], 0.0, 0.5);
    let want = 10.5 / 10.25;
    assert!((unit(&m) - want).abs() < 1e-15, "{} {want}", unit(&m));
    m.step(&[-0.4], &[Some(0.0)], 0.0, 1.0);
    let want = 11.5 / 11.25;
    assert!((unit(&m) - want).abs() < 1e-15, "{} {want}", unit(&m));
}

/// An out-of-order late stamp on a clock-windowed KRLS keeps `clock.last`
/// monotone so subsequent `predict(d_clock)` advances from the frontier, and
/// restoring a pre-76 state whose `clock.last` regressed behind a window row
/// lifts `clock.last` while a schema-76 state is loaded verbatim.
#[test]
fn clock_window_late_stamp_keeps_frontier_monotone_and_pre76_restore_lifts_last() {
    let cfg = KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: false,
        kernel: KernelKind::Rbf,
        gamma: Some(1.0),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 1.0,
        max_atoms: None,
        ald_threshold: None,
        window_rows: None,
        window_clock: Some(10.0),
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: Some(64 << 20),
    };
    let mut m = Krls::new(cfg).unwrap();
    m.stamp_next(Stamp::from(14.0));
    m.step(&[1.0], &[Some(10.0)], 1.0, 1.0);
    assert_eq!(m.clock.last(), Some(Stamp::from(14.0)));

    // Late row at t = 6.0 must not pull the frontier back from 14.0.
    m.stamp_next(Stamp::from(6.0));
    m.step(&[0.0], &[Some(20.0)], 0.0, 1.0);
    assert_eq!(m.clock.last(), Some(Stamp::from(14.0)));

    // Predicting d_clock = 2.0 ahead reads at t = 16.0 (window (6, 16]),
    // where t = 6.0 has left a right-closed window of width 10.
    let pred = m.predict(&[0.0], 2.0);
    assert!((pred.n_eff - 1.0).abs() < 1e-12, "n_eff={}", pred.n_eff);

    // Pre-76 restore lifts a regressed `clock.last` to the window's max stamp;
    // schema-76 restore leaves `clock.last` untouched.
    let mut s75 = State {
        schema_version: 75,
        model: ModelState::Krls(Box::new(m.clone())),
    };
    if let ModelState::Krls(ref mut inner) = s75.model {
        inner.clock = crate::clock_span::Place::default();
        inner.clock.hand(Stamp::from(6.0));
        inner.clock.step(0.0);
        assert_eq!(inner.clock.last(), Some(Stamp::from(6.0)));
    }
    let lifted = Krls::restore(&s75).unwrap();
    assert_eq!(lifted.clock.last(), Some(Stamp::from(14.0)));

    let mut s76 = s75.clone();
    s76.schema_version = 76;
    let unlifted = Krls::restore(&s76).unwrap();
    assert_eq!(unlifted.clock.last(), Some(Stamp::from(6.0)));
}
