//! The bytes a dictionary holds, and the reason named for a system a
//! factorization refuses whose sums are not finite.

use super::*;
use crate::{Decay, OnlineModel as _, Reason, WindowClosed};

fn cfg(kernel: KernelKind) -> KrlsCfg {
    KrlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: false,
        kernel,
        gamma: None,
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 0.25,
        max_atoms: Some(8),
        ald_threshold: Some(1e-6),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(100.0),
        min_weight: 0.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    }
}

/// The bytes grown are the bytes held: at least each atom and the triangle
/// of its sums, more with more atoms.
#[test]
fn the_grown_bytes_are_those_held() {
    let mut m = Krls::new(cfg(KernelKind::Rbf)).unwrap();
    let mut before = m.grown_bytes().expect("the state grows");
    for t in 0..4 {
        m.step(&[3.0 * f64::from(t)], &[Some(1.0)], 1.0, 1.0);
        let now = m.grown_bytes().expect("the state grows");
        assert!(now > before, "atom {t}: {now} after {before}");
        before = now;
    }
    let atoms = m.n_atoms() as u64;
    assert_eq!(atoms, 4);
    assert!(before >= 8 * (atoms + atoms * (atoms + 1) / 2), "{before}");
}

/// Sums past any number do not factorize; that is no condition of the
/// system, so the rows are named as not identifying a fit.
#[test]
fn sums_past_any_number_are_not_an_ill_conditioned_system() {
    // `k(x, x) = x^4`, so an atom's coordinate squared is 1e304: a row of
    // weight 1.5e4 adds 1.5e308, and two of them pass any number.
    let mut c = cfg(KernelKind::Poly);
    c.gamma = Some(1.0);
    c.degree = Some(2);
    c.coef0 = Some(0.0);
    let mut m = Krls::new(c).unwrap();
    for _ in 0..3 {
        m.step(&[1e76], &[Some(1.0)], 1.0, 1.5e4);
    }
    assert_eq!(m.n_atoms(), 1, "the rows are learned");
    let mut out = m.predict(&[1e76], 1.0);
    assert!(out.pred[0].is_nan(), "{:?}", out.pred);
    m.name_nulls(&mut out);
    assert_eq!(out.withheld, Reason::NotIdentified);
}

/// A window of rows of two features under a linear kernel, and the bound its
/// certificate keeps on the least `r / (k(x, x) + r)` of its rows (`r` the
/// ridge, the rows all of weight 1).
fn window_ratio(rows: &[[f64; 2]]) -> f64 {
    let mut c = cfg(KernelKind::Linear);
    c.n_features = 2;
    c.max_atoms = None;
    c.ald_threshold = None;
    c.window_rows = Some(8);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = Krls::new(c).unwrap();
    for x in rows {
        m.step(x, &[Some(1.0)], 1.0, 1.0);
    }
    match &m.mode {
        Mode::Window(w) => w.ratio.0,
        Mode::Ald(_) => panic!("a window"),
    }
}

/// The certificate's ratio of a pushed row is the ridge over the row's own
/// diagonal, `k(x, x) + r`.
#[test]
fn a_pushed_row_has_the_ratio_of_its_diagonal() {
    let ratio = window_ratio(&[[1.0, 2.0]]);
    let exact = 0.25 / (5.0 + 0.25);
    assert!((ratio / exact - 1.0).abs() < 1e-14, "{ratio} for {exact}");
}

/// Where kernel values dwarf the ridge the certificate does not decide, and
/// the ratio is made exact: each row's own features and no other's.
#[test]
fn the_exact_ratio_reads_each_rows_own_features() {
    let ratio = window_ratio(&[[1e7, 0.0], [0.0, 1e7], [1e6, 1e6]]);
    let exact = 0.25 / (1e14 + 0.25);
    assert!((ratio / exact - 1.0).abs() < 1e-14, "{ratio} for {exact}");
}
