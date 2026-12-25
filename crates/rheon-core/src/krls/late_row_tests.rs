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
        decay: Decay::Halflife(f64::INFINITY),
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
        m.step(&[x], &[Some(x.sin())], 1.0, 1.0);
    }
    m.hold_row_age(0.25, 5.0);
    m.step(&[0.4], &[Some(1.0)], 1.0, 0.5);
    let want = 10.5 / 10.25;
    assert!((unit(&m) - want).abs() < 1e-15, "{} {want}", unit(&m));
    m.step(&[-0.4], &[Some(0.0)], 1.0, 1.0);
    let want = 11.5 / 11.25;
    assert!((unit(&m) - want).abs() < 1e-15, "{} {want}", unit(&m));
}
