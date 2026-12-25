use super::*;

fn row(i: usize) -> ([f64; 1], f64) {
    let x = ((i * 7) % 11) as f64 / 5.0 - 1.0;
    ([x], ((i * 3) % 4 % 3) as f64)
}

/// A model under a half-life of one clock unit, so each unit halves.
fn halving() -> Ordinal {
    Ordinal::new(OrdinalCfg {
        decay: Decay::Halflife(1.0),
        ..OrdinalCfg::default()
    })
    .unwrap()
}

/// The shared weight is the decayed sum of the rows' weights.
#[test]
fn the_shared_weight_decays_and_adds_each_row() {
    let mut m = halving();
    m.step(&[0.5], &[Some(0.0)], 1.0, 2.0);
    assert_eq!(m.n_eff(), 2.0);
    m.step(&[-0.5], &[Some(1.0)], 1.0, 3.0);
    assert_eq!(m.n_eff(), 4.0);
    m.step(&[0.0], &[None], 2.0, 1.0);
    assert_eq!(m.n_eff(), 2.0);
}

/// The frozen rows' sums decay with the rows while the start runs.
#[test]
fn the_frozen_sums_decay_with_the_rows() {
    let mut m = halving();
    m.start.frozen = 1;
    m.start.learned = 1;
    m.start.frozen_gram = vec![4.0, 8.0, 12.0, 16.0, 20.0, 24.0];
    m.start.frozen_score = vec![2.0, -6.0, 10.0];
    m.step(&[0.5], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.start.frozen_gram, [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
    assert_eq!(m.start.frozen_score, [1.0, -3.0, 5.0]);
}

/// The plateau's midway product is that of the row midway from the last try
/// to the next: after the first try at 16 learned rows, the row that brings
/// them to 25.
#[test]
fn the_midway_product_is_the_midway_rows() {
    let mut m = Ordinal::new(OrdinalCfg {
        decay: Decay::Halflife(64.0),
        ..OrdinalCfg::default()
    })
    .unwrap();
    for i in 0..28 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.start.done, "the start still holds its rows");
    assert_eq!(m.start.tried, 16);
    let wd = m.cfg.buffer_width();
    assert_eq!(m.start.decay_mid, m.start.rows[24 * wd + wd - 1]);
    assert_ne!(m.start.decay_mid, m.start.decay);
}

/// A prediction under another floor reads that floor alone, leaving the
/// settings' own; the state's cap is the run's.
#[test]
fn a_floor_and_a_cap_given_for_a_call_are_read() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    for i in 0..60 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let out = m.predict_with_floor(&[0.2], &[None], 1.0, 0.0);
    assert_eq!(out.n_eff, 60.0);
    assert!(out.pred.iter().all(|p| !p.is_nan()), "{:?}", out.pred);
    assert_eq!(out.pred.len(), 4);
    let out = m.predict_with_floor(&[0.2], &[None], 1.0, 61.0);
    assert!(out.pred.iter().all(|p| p.is_nan()));
    assert_eq!(m.cfg.min_weight, 0.0);
    m.set_state_cap(Some(12_345));
    assert_eq!(m.cfg.max_state_bytes, Some(12_345));
    m.set_state_cap(None);
    assert_eq!(m.cfg.max_state_bytes, None);
}
