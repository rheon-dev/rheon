//! The state checks, the small reads, the fast paths that give the same
//! bits (held by counts), and the window hooks `ew_cov` answers through the
//! model trait.

use super::*;
use crate::{Decay, OnlineModel, Stamp};

/// A state's weights are sound where every one is finite and not negative,
/// those of a held block among them; a held block's decays lie in `[0, 1]`.
#[test]
fn a_held_blocks_weights_are_checked_where_rows_are_held() {
    let mut base = EwCov::new(1);
    base.update(&[1.0], 1.0, 1.0);
    assert!(base.has_valid_weights());
    // With no row held, what the block last opened at is not read.
    let mut idle = base.clone();
    idle.pending.w_open = -1.0;
    assert!(idle.has_valid_weights());
    let mut held = base.clone();
    held.pending.x.push(1.0);
    held.pending.lam.push(0.5);
    held.pending.w.push(1.0);
    held.pending.w_open = 1.0;
    assert!(held.has_valid_weights());
    let breaks: [fn(&mut EwCov); 3] = [
        |c| c.pending.w_open = -1.0,
        |c| c.pending.w[0] = -1.0,
        |c| c.pending.lam[0] = 2.0,
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = held.clone();
        change(&mut bad);
        assert!(!bad.has_valid_weights(), "{i}");
    }
}

/// The unbiasing factor `W² / (W² − Q)` is withheld where one row holds all
/// the weight to rounding, at any scale of the weights, and is 2 for two
/// rows of equal weight.
#[test]
fn one_row_holding_the_weight_has_no_unbiasing() {
    for w in [1.0, 1000.0] {
        let mut c = EwCov::new(1);
        c.update(&[1.0], 1.0, w);
        c.update(&[2.0], 1.0, w * (-48.0f64).exp2());
        assert!(c.unbiased_factor().is_nan(), "{w}: {}", c.unbiased_factor());
        let mut two = EwCov::new(1);
        two.update(&[1.0], 1.0, w);
        two.update(&[2.0], 1.0, w);
        assert_eq!(two.unbiased_factor(), 2.0);
    }
}

/// The mixing factors are those of the row's step, and none where there is
/// no step: no weight in the history and none on the row. A weight that has
/// decayed but not gone still steps.
#[test]
fn the_mixing_factors_are_the_steps() {
    let empty = EwCov::new(1);
    assert_eq!(empty.mixing(1.0, 0.0), None);
    assert_eq!(empty.mixing(1.0, 2.0), Some((0.0, 1.0)));
    let mut c = EwCov::new(1);
    c.update(&[1.0], 1.0, 3.0);
    assert_eq!(c.mixing(1.0, 0.0), Some((1.0, 0.0)));
    assert_eq!(c.mixing(1.0, 1.0), Some((0.75, 0.25)));
    assert_eq!(c.mixing(0.0, 0.0), None);
    // `1e100 · 1e-300 = 1e-200` of weight is left, though `1e-300 / 1e100`
    // is no number a double holds.
    let mut heavy = EwCov::new(1);
    heavy.update(&[1.0], 1.0, 1e100);
    assert_eq!(heavy.mixing(1e-300, 0.0), Some((1.0, 0.0)));
}

/// The total weight is rescaled by a finite positive factor and by nothing
/// else.
#[test]
fn only_a_finite_positive_factor_rescales_the_weight() {
    let mut c = EwCov::new(1);
    c.update(&[1.0], 1.0, 2.0);
    c.update(&[3.0], 1.0, 2.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut d = c.clone();
        d.scale_weight(bad);
        assert_eq!(d, c, "{bad}");
    }
    c.scale_weight(0.5);
    assert_eq!(c.n_eff(), 2.0);
}

/// Kish's size of one target's weights is `W² / Q`.
#[test]
fn a_targets_kish_size_is_read_from_its_weight() {
    let mut t = TargetMoments::new(1);
    t.learn(0, 1.0, 0.0, 1.0, 1.0, 3.0);
    t.learn(0, 2.0, 0.75, 0.25, 1.0, 1.0);
    assert_eq!(t.n_kish_of(0, 4.0), Some(16.0 / 10.0));
}

/// The rank-one step splits its rows across threads only for a matrix of
/// `2^19` entries or more, and with more than one thread to give.
#[test]
fn a_rank_one_step_is_split_for_a_large_matrix_alone() {
    for (k, threads, large) in [
        (8, 4, false),
        (724, 4, false),
        (725, 1, false),
        (725, 4, true),
    ] {
        let mut c = EwCov::new(k);
        c.set_threads(threads);
        let x: Vec<f64> = (0..k).map(|i| i as f64).collect();
        let before = PAR_ROWS_TAKEN.with(std::cell::Cell::get);
        c.update(&x, 1.0, 1.0);
        let taken = PAR_ROWS_TAKEN.with(std::cell::Cell::get) - before;
        let split = large && crate::pieces::degree() > 1;
        assert_eq!(taken, u64::from(split), "k {k}, {threads} threads");
    }
}

/// A shrunk copy is written over the buffers of the last one where they are
/// of the accumulator's shape.
#[test]
fn a_shrunk_copy_reuses_the_last_ones_buffers() {
    let mut c = EwCov::new(3);
    for t in 0..5 {
        let x = [f64::from(t), 1.0, f64::from(t * t)];
        c.update(&x, 1.0, 1.0);
    }
    let mut dst = None;
    c.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    let first = dst.as_ref().unwrap().c.packed().to_vec();
    let at = dst.as_ref().unwrap().m.as_ptr();
    c.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    assert_eq!(dst.as_ref().unwrap().m.as_ptr(), at);
    assert_eq!(dst.as_ref().unwrap().c.packed(), first);
}

/// The window's hooks: a read far past the window finds it empty, and says
/// which window it reads; a read at the model's own place reads the model.
#[test]
fn a_read_past_the_window_is_keyed_and_empty() {
    let mut cfg = model_cfg(1);
    cfg.window = Some(3.0);
    let mut m = EwCovModel::new(cfg).unwrap();
    for t in 0..5 {
        m.stamp_next(Stamp::from(f64::from(t)));
        m.step(&[1.0], &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let (near, far) = (Stamp::from(4.0), Stamp::from(100.0));
    assert!(!m.window_emptied());
    assert!(m.read_key_at(near).is_none());
    let key = m.read_key_at(far).expect("the window moves");
    assert!(m.read_key_holds(far, &key));
    assert!(!m.read_key_holds(near, &key));
    let copy = m.read_copy_at(far).expect("a read that differs");
    assert!(copy.window_emptied());
}

/// The settled read writes the model's read.
#[test]
fn the_settled_read_is_the_models_read() {
    let mut m = EwCovModel::new(model_cfg(1)).unwrap();
    for x in [1.0, 2.0, 6.0] {
        m.step(&[x], &[], 1.0, 1.0);
    }
    let mut out = crate::Step::default();
    m.predict_settled_into(&[0.0], &[], 1.0, &mut out);
    assert_eq!(out.pred, [3.0]);
}

/// The thread count reaches the co-moments.
#[test]
fn the_thread_count_reaches_the_co_moments() {
    let mut m = EwCovModel::new(model_cfg(2)).unwrap();
    assert_eq!(m.cov.threads(), 1);
    m.set_gram_threads(3);
    assert_eq!(m.cov.threads(), 3);
}

/// A row that comes late is in the window while its own stamp is, at the
/// weight it was given when it came, and leaves whole when its stamp does.
#[test]
fn a_late_row_leaves_the_window_whole() {
    let mut cfg = model_cfg(1);
    cfg.window = Some(3.0);
    cfg.decay = Decay::Halflife(1.0);
    let mut m = EwCovModel::new(cfg).unwrap();
    let feed = |m: &mut EwCovModel, stamp: f64, x: f64, d: f64| {
        m.stamp_next(Stamp::from(stamp));
        m.step(&[x], &[], d, 1.0).pred[0]
    };
    for t in 1..=6 {
        feed(
            &mut m,
            f64::from(t),
            f64::from(t),
            if t == 1 { 0.0 } else { 1.0 },
        );
    }
    // Stamped 4.5, learned at clock 6, so weighted as a row of clock 6.
    feed(&mut m, 4.5, 100.0, 0.0);
    // Read at 7: the rows stamped after 4, the late one among them.
    let got = feed(&mut m, 7.0, 7.0, 1.0);
    let want = (0.5 * 5.0 + 6.0 + 100.0) / 2.5;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    feed(&mut m, 8.0, 8.0, 1.0);
    // Read at 9: the rows stamped after 6.
    let got = feed(&mut m, 9.0, 9.0, 1.0);
    let want = (0.5 * 7.0 + 8.0) / 1.5;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
}

/// A packed triangle with no entry is one of no feature, and a kept matrix
/// is sized once, its upper triangle then left as it is.
#[test]
fn the_ridged_lower_triangle_sizes_a_kept_matrix_once() {
    assert!(LowerTriangle::zeros(0).is_empty());
    assert!(!LowerTriangle::zeros(2).is_empty());
    let mut c = EwCov::new(3);
    c.update(&[1.0, 2.0, 3.0], 1.0, 1.0);
    let mut m = Vec::new();
    c.c.ridged_lower_into(&mut m, 1.0);
    m[1] = 7.0;
    c.c.ridged_lower_into(&mut m, 1.0);
    assert_eq!(m[1], 7.0);
}

/// Switched off, a diagonal accumulator keeps no runs.
#[test]
fn a_diagonal_accumulator_can_be_told_to_keep_no_runs() {
    let mut d = EwCovDiag::with_precision_prior(2, 1.0).unwrap();
    assert!(d.keeps_runs());
    d.set_runs_off();
    assert!(!d.keeps_runs());
}

fn model_cfg(k: usize) -> EwCovCfg {
    EwCovCfg {
        bias: true,
        n_features: k,
        decay: Decay::Halflife(f64::INFINITY),
        stats: vec![EwCovStat::Mean],
        min_weight: 0.0,
        precision_prior: None,
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}
