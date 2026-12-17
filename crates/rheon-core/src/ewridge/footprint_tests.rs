//! Compact per-group footprint tests for `EwRidge` and `Acc`: shared
//! `Arc<EwRidgeCfg>` parity and copy-on-write isolation, settled scratch
//! return to the thread-local pool, exact initial vector capacities, and
//! `!keep_factor` allocation avoidance.

use super::*;

fn plain_cfg(n_features: usize, n_targets: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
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
    }
}

/// Models built with `EwRidge::new_shared` share one `Arc<EwRidgeCfg>` across
/// instances and clones, keep copy-on-write isolation on `set_solve_share`,
/// and produce bit-identical steps, floor reads, and serialized state bytes
/// relative to `EwRidge::new`.
#[test]
fn new_shared_shares_cfg_and_matches_new_to_the_bit() {
    let mut c = plain_cfg(5, 1);
    c.min_weight = 10.0;
    let shared = Arc::new(c.clone());
    let mut a = EwRidge::new_shared(Arc::clone(&shared)).unwrap();
    let mut b = EwRidge::new_shared(Arc::clone(&shared)).unwrap();
    let mut owned = EwRidge::new(c).unwrap();
    a.set_min_weight_output_only(true);
    owned.set_min_weight_output_only(true);
    assert_eq!(Arc::strong_count(&shared), 3);
    let cloned = a.clone();
    assert_eq!(Arc::strong_count(&shared), 4);
    assert!(Arc::ptr_eq(&a.cfg, &cloned.cfg));
    drop(cloned);

    // Mutating solve_share on `b` copies on write without affecting `a` or `shared`.
    b.set_solve_share(Some(0.05));
    assert_eq!(b.solve_share(), Some(0.05));
    assert_eq!(a.solve_share(), None);
    assert_eq!(shared.solve_share, None);
    assert_eq!(Arc::strong_count(&shared), 2);

    let mut s = 91u64;
    let mut lcg = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    for i in 0..30 {
        let x: [f64; 5] = std::array::from_fn(|_| lcg());
        let y = [Some(1.0 + 0.5 * x[0] - 0.3 * x[1] + 0.1 * lcg())];
        let d = if i == 0 { 0.0 } else { 1.0 };
        let fa = a.predict_with_floor(&x, &y, d, 0.0);
        let fo = owned.predict_with_floor(&x, &y, d, 0.0);
        assert_eq!(fa.pred[0].to_bits(), fo.pred[0].to_bits(), "floor row {i}");
        let sa = a.predict_settled_with_floor(&x, &y, d, 0.0);
        let so = owned.predict_settled_with_floor(&x, &y, d, 0.0);
        assert_eq!(
            sa.pred[0].to_bits(),
            so.pred[0].to_bits(),
            "settled row {i}"
        );
        let ra = a.step(&x, &y, d, 1.0);
        let ro = owned.step(&x, &y, d, 1.0);
        assert_eq!(ra.pred[0].to_bits(), ro.pred[0].to_bits(), "step row {i}");
    }
    let bytes_a = rmp_serde::to_vec_named(&a.state()).unwrap();
    let bytes_o = rmp_serde::to_vec_named(&owned.state()).unwrap();
    assert_eq!(bytes_a, bytes_o);
    let back = EwRidge::restore(&rmp_serde::from_slice(&bytes_a).unwrap()).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.zbuf.capacity(), 0);

    // Wide model (`k_total > STACK_Z`) exercises the heap `zbuf` path cleanly.
    let mut wide_cfg = plain_cfg(35, 1);
    wide_cfg.ridge = vec![1e-8];
    let mut wide = EwRidge::new(wide_cfg).unwrap();
    assert_eq!(wide.zbuf.len(), 36);
    for i in 0..120 {
        let x: Vec<f64> = (0..35).map(|_| lcg()).collect();
        let y = 2.0 + x[0] - 0.5 * x[34];
        wide.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let coef = wide.coefficients().expect("wide fit");
    assert!((coef[0][0] - 2.0).abs() < 1e-6, "{:?}", coef[0]);
    assert!((coef[0][1] - 1.0).abs() < 1e-6, "{:?}", coef[0]);
    assert!((coef[0][35] + 0.5).abs() < 1e-6, "{:?}", coef[0]);
}

/// Settled plain `EwRidge` instances release idle solve scratch back to the
/// thread-local pool, avoid allocating `keep_factor` buffers when disabled,
/// use exact initial vector capacities for single-slot fits, and keep struct
/// footprints bounded.
#[test]
fn settled_plain_model_keeps_compact_footprint_and_reuses_thread_scratch() {
    // 1,744 B at PLAN 665; 670's `Snapshots::newest_learned` stamp, the
    // row-time window's late-row boundary, adds 16 B inline, and the
    // estimability rule's `identify_limit` (PLAN 538 Q6) 16 B more. The
    // window's ring boxed (PLAN 665's bank-side part): 1,792 -> 912 B, the
    // ring's 848 B held only by a fit with a window. The low part of each
    // Kish sum a window without decay subtracts (PLAN 778): 16 B in each
    // Gram's accumulator, 912 -> 944 B (`Acc`, 440 -> 456 B).
    assert!(
        std::mem::size_of::<EwRidge>() <= 944,
        "EwRidge grew past compact cap: {} B",
        std::mem::size_of::<EwRidge>()
    );
    assert!(
        std::mem::size_of::<Acc>() <= 456,
        "Acc grew past compact cap: {} B",
        std::mem::size_of::<Acc>()
    );
    let c = plain_cfg(5, 1);
    let mut settled = EwRidge::new(c.clone()).unwrap();
    let mut continuous = EwRidge::new(c).unwrap();
    let mut s = 17u64;
    let mut lcg = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    for i in 0..40 {
        let x: [f64; 5] = std::array::from_fn(|_| lcg());
        let y = [Some(0.5 + x[0] - 0.4 * x[2] + 0.05 * lcg())];
        let d = if i == 0 { 0.0 } else { 1.0 };
        let a = settled.step(&x, &y, d, 1.0);
        let b = continuous.step(&x, &y, d, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
        if i == 19 || i == 39 {
            settled.settle_readiness();
            assert!(settled.ready.systems.0.is_none());
            assert!(settled.factors.kept.is_none());
            assert!(settled.factors.work.is_none());
            assert!(!settled.ready.spare.is_some());
            assert_eq!(settled.zbuf.capacity(), 0);
            assert_eq!(settled.beta.as_ref().unwrap().0.capacity(), 1);
            assert_eq!(settled.ready.edf.capacity(), 1);
            assert_eq!(settled.ready.support.capacity(), 1);
            assert_eq!(settled.ready.system_of.capacity(), 1);
            assert_eq!(settled.ready.pending.capacity(), 1);
        }
    }
    assert_eq!(settled, continuous);

    // Turning `keep_factor` off frees previously allocated system/factor boxes.
    settled.set_keep_factor(true);
    settled.solve();
    assert!(settled.ready.systems.0.is_some());
    assert!(settled.factors.kept.is_some());
    settled.set_keep_factor(false);
    assert!(settled.ready.systems.0.is_none());
    assert!(settled.factors.kept.is_none());
}
