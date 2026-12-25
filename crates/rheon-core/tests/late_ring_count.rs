//! The bytes a window's budget counts are those its ring holds, after every
//! row, whatever the row did to the snapshots: a late row joins those after
//! it, where a target it lacks parts a Gram, and its weight gives a fit with
//! a `prior_weight` a mean weight to keep. And no snapshot outgrows what the
//! model says one can reach.

use rheon_core::*;

const K: usize = 2;
const M: usize = 3;

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn ewridge(decay: Decay, gaps: TargetGaps, prior: bool) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: K,
        n_targets: M,
        fit_intercept: true,
        decay,
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        session_shrink: None,
        long_half_life: None,
        coef_prior: prior.then(|| vec![vec![0.0; K + 1]; M]),
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: gaps,
        window: Some(20.0),
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: prior.then_some(2.0),
        prior_include_intercept: true,
    })
    .unwrap()
}

fn lasso(decay: Decay, gaps: TargetGaps) -> Lasso {
    Lasso::new(LassoCfg {
        min_weight_holds_learning: false,
        n_features: K,
        n_targets: M,
        fit_intercept: true,
        decay,
        lasso_path: vec![0.1, 0.0],
        l1_ratio: 1.0,
        select_half_life: None,
        min_weight: 0.0,
        target_min_weight: Vec::new(),
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        window: Some(20.0),
        window_every: None,
        max_rows_between_snapshots: None,
        max_iter: 100,
        tol: 1e-10,
        target_gaps: gaps,
        positive: false,
    })
    .unwrap()
}

/// 80 rows, a third of them up to 8 units late, each target null on 1 in 5,
/// of weights 1 and, where `weighs`, others. Returns how often a row grew
/// the ring by more than its newest snapshot.
fn check<S: OnlineModel>(name: &str, mut m: S, decays: bool, weighs: bool) -> usize {
    m.set_window_budget(Some(WindowBudget::Refuse(1.0)));
    let any = WindowGrowth {
        parts: true,
        weighs,
    };
    let mut r = Draw(7);
    let mut grew = 0;
    let mut now = 0.0;
    for i in 0..80 {
        let most = m.window_could_outgrow(1 << 40, any);
        let before = m.window_shadow().unwrap();
        let late = i > 10 && r.unit() < 0.33;
        let back = if late { 8.0 * r.unit() } else { 0.0 };
        if !late {
            now += 1.0;
        }
        let x: Vec<f64> = (0..K).map(|_| r.unit() - 0.5).collect();
        let y: Vec<Option<f64>> = (0..M)
            .map(|_| {
                let v = r.unit();
                (!(late || i > 30) || r.unit() > 0.2).then_some(v)
            })
            .collect();
        m.stamp_next(Stamp::from(now - back));
        let mut w = if weighs { 0.5 + r.unit() } else { 1.0 };
        if late && decays {
            let age = 0.5f64.powf(back / 30.0);
            m.hold_row_age(age, back);
            w *= age;
        }
        m.step(&x, &y, if late || i == 0 { 0.0 } else { 1.0 }, w);
        let after = m.window_shadow().unwrap();
        assert_eq!(after.counted(), after.bytes(), "{name}, row {i}");
        assert_eq!(after.bytes() as u64, m.window_bytes(), "{name}, row {i}");
        let largest = after.bytes() / after.snapshots();
        assert!(
            most.is_none_or(|most| largest <= most),
            "{name}, row {i}: {largest} bytes a snapshot, past {most:?}"
        );
        // Every snapshot was one size until the first null came late.
        let own = (after.snapshots() - before.snapshots().min(after.snapshots())) * before.bytes()
            / before.snapshots().max(1);
        grew += usize::from(late && after.bytes() > before.bytes() + own);
    }
    grew
}

#[test]
fn the_bytes_counted_are_the_rings_after_every_row() {
    for (decay, decays) in [
        (Decay::Halflife(30.0), true),
        (Decay::Halflife(f64::INFINITY), false),
    ] {
        for weighs in [false, true] {
            let own = TargetGaps::OwnRows;
            let tag = |k: &str| format!("{k} {decay:?} weighs {weighs}");
            let mut grew = check(&tag("ewridge"), ewridge(decay, own, false), decays, weighs);
            grew += check(&tag("prior"), ewridge(decay, own, true), decays, weighs);
            grew += check(&tag("lasso"), lasso(decay, own), decays, weighs);
            assert!(grew > 0, "{decay:?}: no late row grew a snapshot");
            let pair = TargetGaps::Pairwise;
            check(
                &tag("pairwise"),
                ewridge(decay, pair, false),
                decays,
                weighs,
            );
            check(&tag("pairwise lasso"), lasso(decay, pair), decays, weighs);
        }
    }
}

/// Rows that part no targets and weigh 1 grow nothing, so a ring near its
/// budget is asked for no copy of its model.
#[test]
fn a_model_whose_rows_part_no_targets_outgrows_nothing() {
    let plain = WindowGrowth {
        parts: false,
        weighs: false,
    };
    let parts = WindowGrowth {
        parts: true,
        ..plain
    };
    let mut e = ewridge(Decay::Halflife(30.0), TargetGaps::OwnRows, true);
    let mut l = lasso(Decay::Halflife(30.0), TargetGaps::OwnRows);
    let mut p = ewridge(Decay::Halflife(30.0), TargetGaps::Pairwise, false);
    let budget = Some(WindowBudget::Refuse(0.01));
    e.set_window_budget(budget);
    l.set_window_budget(budget);
    p.set_window_budget(budget);
    for i in 0..3 {
        let (x, y) = ([f64::from(i), 1.0], [Some(1.0); M]);
        e.step(&x, &y, 1.0, 1.0);
        l.step(&x, &y, 1.0, 1.0);
        p.step(&x, &y, 1.0, 1.0);
    }
    assert_eq!(e.window_could_outgrow(1 << 30, plain), None);
    assert_eq!(l.window_could_outgrow(1 << 30, plain), None);
    assert_eq!(p.window_could_outgrow(1 << 30, parts), None);
    assert!(e.window_could_outgrow(1 << 30, parts).is_some());
    assert!(l.window_could_outgrow(1 << 30, parts).is_some());
    let weighs = WindowGrowth {
        weighs: true,
        ..plain
    };
    assert!(e.window_could_outgrow(1 << 30, weighs).is_some());
    // And none where the ring fits every snapshot at its largest.
    assert_eq!(e.window_could_outgrow(1, parts), None);
}
