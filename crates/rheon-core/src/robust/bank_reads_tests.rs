//! What a bank reads and sets on a robust model: the bytes its refit's buffers
//! take, the cap they are held to, the flag that its warning was given, the
//! switch to Kish's size for the default floor, and each target's Kish size.

use super::*;
use crate::OnlineModel;

const CAP: u64 = 1_000_000;

fn cfg(nf: usize, huber_scale: HuberScale, refit_clock: Option<f64>) -> RobustCfg {
    RobustCfg {
        n_features: nf,
        n_targets: 3,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Huber { delta: 1.3 },
        ridge: 1e-6,
        standardize: false,
        min_weight: 1.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock,
        max_state_bytes: refit_clock.map(|_| CAP),
        norm: crate::HuberNorm::Huber,
    }
}

/// Under a span of the clock, a row a refit still open holds its features,
/// target, weight and two decay factors as doubles, and under the MAD the
/// residual sketch's 48 bytes more; a finished refit holds none.
#[test]
fn a_rows_bytes_are_its_doubles_in_each_open_refit() {
    for nf in [1_usize, 2, 7] {
        for (huber_scale, extra) in [(HuberScale::Rms, 0_u64), (HuberScale::Mad, 48)] {
            let mut m = Robust::new(cfg(nf, huber_scale, Some(50.0))).unwrap();
            let per = 8 * (nf as u64 + 4) + extra;
            assert_eq!(
                m.state_row_bytes(),
                Some(3 * per),
                "nf {nf} {huber_scale:?}"
            );
            assert!(m.refit.iter().all(RefitBuf::open));
            let held = |m: &Robust| m.refit.iter().map(RefitBuf::held_bytes).sum::<u64>();
            let before = held(&m);
            let x = vec![0.5; nf];
            m.step(&x, &[Some(1.0), Some(2.0), Some(3.0)], 1.0, 1.0);
            assert_eq!(held(&m) - before, 3 * per, "nf {nf} {huber_scale:?}");
            m.refit_give_up();
            assert_eq!(m.state_row_bytes(), Some(0), "nf {nf} {huber_scale:?}");
        }
    }
    // Without a span of the clock a row's bytes are not counted here.
    let m = Robust::new(cfg(2, HuberScale::Rms, None)).unwrap();
    assert_eq!(m.state_row_bytes(), None);
}

#[test]
fn the_cap_of_a_spans_buffers_is_the_one_set() {
    let mut m = Robust::new(cfg(2, HuberScale::Rms, Some(50.0))).unwrap();
    let held: u64 = m.refit.iter().map(RefitBuf::held_bytes).sum();
    assert_eq!(m.held_state(), Some((held, CAP)));
    m.set_state_cap(Some(4321));
    assert_eq!(m.held_state(), Some((held, 4321)));
    m.set_state_cap(None);
    assert_eq!(
        m.held_state(),
        Some((held, crate::clock_span::DEFAULT_STATE_BYTES))
    );
    let off = Robust::new(cfg(2, HuberScale::Rms, None)).unwrap();
    assert_eq!(off.held_state(), None);
}

#[test]
fn a_warning_once_given_is_remembered() {
    let mut m = Robust::new(cfg(2, HuberScale::Rms, Some(50.0))).unwrap();
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
}

/// With the switch off a bank reads no Kish size; on, it reads one for each
/// target, from the rows the target was present on.
#[test]
fn kishs_size_is_read_only_where_the_floor_asks_for_it() {
    let mut c = cfg(2, HuberScale::Rms, None);
    // No residual reaches the cut, so every row keeps its own weight.
    c.loss = RobustLoss::Huber { delta: 1e6 };
    let mut m = Robust::new(c).unwrap();
    // Unequal weights, and the second target missing on every third row, so
    // each target's size is its own.
    for i in 0..12_u32 {
        let t = f64::from(i);
        let x = [(t * 0.7).sin(), (t * 1.3).cos()];
        let w = 1.0 + f64::from(i % 4);
        let y1 = (i % 3 != 0).then(|| x[0] - x[1]);
        m.step(&x, &[Some(x[0]), y1, Some(x[1])], 1.0, w);
    }
    // (Σw)²/Σw² of the weights 1, 2, 3, 4 three times over: 30²/90; without
    // every third row, 20²/60.
    let want = [10.0, 20.0 / 3.0, 10.0];
    let near =
        |got: &[f64]| got.len() == 3 && got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12);

    assert!(!m.min_weight_kish());
    let mut out = vec![9.0];
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty());

    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    assert!(m.target_kish_into(&mut out));
    assert!(near(&out), "{out:?}");

    let mut n_eff = vec![9.0];
    assert!(m.target_n_eff_into(&mut n_eff));
    assert_eq!(n_eff, m.wobs);

    let support = m.support_kish().expect("a size a target");
    let support: Vec<f64> = support.into_iter().map(|s| s.expect("rows")).collect();
    assert!(near(&support), "{support:?}");
}

/// Before the first solve there are no data shares to report; after it, one
/// row of them a target.
#[test]
fn data_shares_are_reported_from_the_first_solve() {
    let mut m = Robust::new(cfg(2, HuberScale::Rms, None)).unwrap();
    assert!(m.support_coef().is_none());
    for i in 0..12_u32 {
        let t = f64::from(i);
        let x = [(t * 0.7).sin(), (t * 1.3).cos()];
        m.step(&x, &[Some(x[0]), Some(x[1]), Some(1.0)], 1.0, 1.0);
    }
    let shares = m.support_coef().expect("solved");
    assert_eq!(shares.len(), 3);
    assert!(shares.iter().all(|s| s.len() == 3));
}
