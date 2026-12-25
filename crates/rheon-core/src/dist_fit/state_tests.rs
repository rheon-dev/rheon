//! A likelihood family's held state, and the cap it is held to: each
//! target's fixed bytes and its start's buffered rows, in a group of three.

use super::*;

fn fam_cfg(family: DistFamily, cap: Option<u64>) -> DistFitCfg {
    DistFitCfg {
        n_targets: 3,
        family,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        quantiles: vec![0.05, 0.5],
        es_levels: vec![0.05],
        floc: None,
        max_state_bytes: cap,
        resolution: None,
    }
}

const FITTED: [DistFamily; 6] = [
    DistFamily::StudentT,
    DistFamily::SkewT,
    DistFamily::Ged,
    DistFamily::JohnsonSu,
    DistFamily::Nig,
    DistFamily::Weibull,
];

/// A start's rows, one a row a target, before it has found a fit: what the
/// group holds is each target's fixed bytes, 16 for the model, and 16 a
/// buffered row; the cap it is held to is the group's.
#[test]
fn the_held_state_is_the_fixed_bytes_and_the_buffered_rows() {
    for family in FITTED {
        let cfg = fam_cfg(family, None);
        let fixed = 3 * cfg.target_bytes() + 16;
        let mut m = DistFit::new(cfg.clone()).unwrap();
        assert_eq!(m.held_state(), Some((fixed, cfg.cap())), "{family:?} fresh");
        assert_eq!(m.start_rows_held(), 0);
        // A constant series has no shape: its start keeps every row.
        for n in 1..=7u64 {
            m.step(&[], &[Some(2.0), Some(2.0), Some(2.0)], 1.0, 1.0);
            assert_eq!(m.start_rows_held() as u64, 3 * n, "{family:?} row {n}");
            assert_eq!(
                m.held_state(),
                Some((fixed + 16 * 3 * n, cfg.cap())),
                "{family:?} row {n}"
            );
        }
    }
    // Exact one-pass families (normal, lognormal, gamma without resolution) hold no start buffer.
    for family in [DistFamily::Normal, DistFamily::Lognormal, DistFamily::Gamma] {
        let m = DistFit::new(fam_cfg(family, None)).unwrap();
        assert_eq!(m.held_state(), None, "{family:?}");
        // Adding lattice `resolution` turns them into likelihood-fitted models.
        let mut rcfg = fam_cfg(family, None);
        rcfg.resolution = Some(0.1);
        let fixed = 3 * rcfg.target_bytes() + 16;
        let rm = DistFit::new(rcfg.clone()).unwrap();
        assert_eq!(rm.held_state(), Some((fixed, rcfg.cap())), "{family:?}+res");
    }
    // Student's t under lattice `resolution` caches its 3x3 symmetric expected
    // Fisher information (+48 B a target over continuous t's 192 B).
    let t_cont = fam_cfg(DistFamily::StudentT, None);
    let mut t_lat = fam_cfg(DistFamily::StudentT, None);
    t_lat.resolution = Some(1.0);
    assert_eq!(t_cont.target_bytes(), 192);
    assert_eq!(t_lat.target_bytes(), 240);
    let tm = DistFit::new(t_lat.clone()).unwrap();
    assert_eq!(tm.held_state(), Some((3 * 240 + 16, t_lat.cap())));
}

/// The start's rows are counted by family and by target: each target's own
/// buffer is read, and a target that is absent adds none.
#[test]
fn the_start_rows_held_sum_each_targets_buffer() {
    for family in FITTED {
        let mut m = DistFit::new(fam_cfg(family, None)).unwrap();
        for _ in 0..4 {
            m.step(&[], &[Some(1.0), None, Some(1.0)], 1.0, 1.0);
        }
        m.step(&[], &[None, Some(1.0), None], 1.0, 1.0);
        assert_eq!(m.start_rows_held(), 4 + 4 + 1, "{family:?}");
    }
}

/// A cap given to a group already running is its cap from then on: the
/// start buffers are cut to the rows it allows, the oldest going first, and
/// the held state is read against it.
#[test]
fn a_cap_set_on_a_running_group_trims_every_start_buffer() {
    for family in FITTED {
        let mut m = DistFit::new(fam_cfg(family, None)).unwrap();
        // A constant stream, which no start can fit, so every row stays
        // held (half-tied 0/1 rows start a fit since the start reads their
        // mean absolute deviation where the median one is 0).
        for _ in 0..40 {
            let v = Some(1.0);
            m.step(&[], &[v, v, v], 1.0, 1.0);
        }
        assert_eq!(m.start_rows_held(), 3 * 40, "{family:?}");
        // Room for exactly five rows a target.
        let cap = 3 * m.cfg.target_bytes() + 16 + 3 * 5 * 16;
        m.set_state_cap(Some(cap));
        assert_eq!(m.cfg.start_rows(), 5);
        assert_eq!(m.start_rows_held(), 3 * 5, "{family:?}");
        assert_eq!(m.held_state(), Some((cap, cap)), "{family:?}");
        // The weight the buffer keeps beside its rows leaves with them.
        let mut kept = Vec::new();
        kept.extend(m.t.iter_mut().map(|f| f.start_mut().total));
        kept.extend(m.skewt.iter_mut().map(|f| f.start_mut().total));
        kept.extend(m.ged.iter_mut().map(|f| f.start_mut().total));
        kept.extend(m.jsu.iter_mut().map(|f| f.start_mut().total));
        kept.extend(m.nig.iter_mut().map(|f| f.start_mut().total));
        kept.extend(m.fit2.iter_mut().map(|f| f.start_mut().total));
        assert_eq!(kept, vec![Some(5.0); 3], "{family:?}");
    }
}

/// A level that does not converge is not a number, and so are the levels
/// beside it that the solve left: with one quantile and one shortfall the
/// check on computed slots leaves out exactly the two.
#[test]
fn an_unconverged_level_leaves_exactly_the_level_slots_unchecked() {
    crate::dist_fit::tests::assert_nig_quadrature();
    let mut cfg = fam_cfg(DistFamily::Nig, None);
    (cfg.n_targets, cfg.quantiles, cfg.es_levels) = (1, vec![0.05], vec![0.05]);
    let mut m = DistFit::new(cfg).unwrap();
    let truth = [1.0, libm::log(2.0), 0.5, 0.5 * libm::log(1.5 * 1.5 - 0.25)];
    let mut s = 21u64;
    for _ in 0..3_000 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        m.step(&[], &[Some(nig::ppf(u, &truth))], 1.0, 1.0);
    }
    nig::STEPS_CAP.with(|c| c.set(1));
    let mut reasons = Vec::new();
    let cut = m.predict_reasons(&[Some(0.3)], &mut reasons);
    nig::STEPS_CAP.with(|c| c.set(200));
    assert_eq!(reasons, vec![Some(DistWithheld::LevelNotConverged)]);
    assert!(
        cut.pred[4].is_nan() && cut.pred[5].is_nan(),
        "{:?}",
        cut.pred
    );
    assert!(cut.pred[6].is_finite() && cut.pred[7].is_finite());
}
