//! The solve's bookkeeping: what a windowed system reads, what a solve
//! keeps of its working space, and which slots it leaves with no fit.

use super::readiness::Pending;
use super::sweep_af_support_tests::*;
use super::*;
use crate::OnlineModel;

/// Under a window the system a row reads is the window's: the sums of its
/// last rows alone, as a model fed only those has them. Before any row has
/// left, it is every row's.
#[test]
fn a_windowed_system_is_the_rows_inside_it() {
    let mut c = cfg(2, 1);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.window = Some(6.0);
    let mut m = EwRidge::new(c.clone()).unwrap();
    let data = rows(20, 2, 1, 1);
    let mut kept = SystemKept::default();
    for (i, r) in data.iter().enumerate() {
        m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), 1.0);
        if i == 2 {
            assert_eq!(m.system(0, &mut kept).unwrap().wj, 3.0);
        }
    }
    let got = m.system(0, &mut kept).unwrap();
    let n = got.wj.round() as usize;
    assert!(n < 20 && (got.wj - n as f64).abs() < 1e-9, "{}", got.wj);
    c.window = None;
    let mut last = EwRidge::new(c).unwrap();
    for r in &data[20 - n..] {
        last.step(&r.x, &r.y, 1.0, 1.0);
    }
    let mut kept_last = SystemKept::default();
    let want = last.system(0, &mut kept_last).unwrap();
    for (a, b) in got.cross_c.iter().zip(want.cross_c) {
        assert_close(*a, *b, 1e-9, "cross");
    }
    for (a, b) in got.mj.iter().zip(want.mj) {
        assert_close(*a, *b, 1e-9, "mean");
    }
    assert_close(got.my, want.my, 1e-9, "target mean");
}

/// A model of more columns than the row's stack holds builds its row on the
/// heap, and fits it: a noiseless target gives its coefficients back.
#[test]
fn a_wide_model_recovers_a_noiseless_targets_coefficients() {
    let k = STACK_Z + 4;
    let mut c = cfg(k, 1);
    c.ridge = vec![0.0];
    c.decay = Decay::Halflife(f64::INFINITY);
    c.solve_every = 1e9;
    c.max_rows_between_solves = 100;
    let mut m = EwRidge::new(c).unwrap();
    let mut s = 9u64;
    let beta: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
    for _ in 0..400 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let y = 0.5 + x.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>();
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let got = &m.coefficients().unwrap()[0];
    assert_close(got[0], 0.5, 1e-8, "intercept");
    for (g, b) in got[1..].iter().zip(&beta) {
        assert_close(*g, *b, 1e-8, "slope");
    }
}

/// A fit's coefficient lists are exactly the columns long, and the outer
/// list the slots: a model keeps no more than [`EwRidge::unsolved_fit_bytes`]
/// counts.
#[test]
fn a_first_fit_holds_exactly_its_slots_and_columns() {
    let mut m = EwRidge::new(cfg(2, 2)).unwrap();
    feed(&mut m, &rows(10, 2, 2, 2));
    let beta = &m.beta.as_ref().unwrap().0;
    assert_eq!(beta.capacity(), 2);
    for slot in beta {
        assert_eq!(slot.capacity(), 3);
    }
}

/// The coefficient list a first solve takes from the thread is dropped where
/// it is larger than a small model needs; a model of more slots, or a list
/// of just its slots, is reused.
#[test]
fn an_oversized_parked_list_is_dropped_only_for_a_small_model() {
    let park = |capacity: usize| {
        let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
        bufs.spare_fit = Default::default();
        bufs.spare_fit.get().reserve_exact(capacity);
        SOLVE_BUFS.set(Some(bufs));
    };
    for (targets, parked, kept_capacity, dropped) in
        [(2, 10, 2, 1), (2, 2, 2, 0), (4, 10, 4, 1), (5, 10, 10, 0)]
    {
        park(parked);
        OVERSIZE_DROPPED.set(0);
        let mut m = EwRidge::new(cfg(2, targets)).unwrap();
        m.step(&[0.1, 0.2], &vec![Some(1.0); targets], 0.0, 1.0);
        let got = m.beta.as_ref().unwrap().0.capacity();
        assert_eq!(got, kept_capacity, "{targets} {parked}");
        assert_eq!(OVERSIZE_DROPPED.get(), dropped, "{targets} {parked}");
    }
}

/// A model with no pending shells of its own takes the thread's, and one
/// with its own keeps them.
#[test]
fn a_solve_takes_the_threads_pending_shells_only_where_it_has_none() {
    let shells = |n: usize| {
        let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
        bufs.spare_pending = KeptSpare(Some(Box::new(Spare(
            (0..n).map(|_| Arc::new(Pending::hollow())).collect(),
        ))));
        SOLVE_BUFS.set(Some(bufs));
    };
    let held = |m: &EwRidge| m.ready.spare.0.as_ref().map_or(0, |s| s.0.len());
    shells(5);
    let mut m = EwRidge::new(cfg(2, 1)).unwrap();
    m.step(&[0.1, 0.2], &[Some(1.0)], 0.0, 1.0);
    // The thread's five, one written over for this solve.
    assert_eq!(held(&m), 4);
    let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
    bufs.spare_pending = KeptSpare(None);
    SOLVE_BUFS.set(Some(bufs));
    shells(3);
    m.step(&[0.3, -0.2], &[Some(0.5)], 1.0, 1.0);
    assert!(
        held(&m) >= 4,
        "its own, not the thread's three: {}",
        held(&m)
    );
}

/// Settling hands a model's pending shells to the thread's pool, which keeps
/// no more than [`Spare::KEPT`].
#[test]
fn the_pool_of_pending_shells_is_bounded() {
    let kept = |n: usize| {
        KeptSpare(Some(Box::new(Spare(
            (0..n).map(|_| Arc::new(Pending::hollow())).collect(),
        ))))
    };
    let count = |b: &SolveBufs| b.spare_pending.0.as_ref().map(|s| s.0.len());
    let mut bufs = SolveBufs::default();
    bufs.return_pending(KeptSpare(None));
    assert_eq!(count(&bufs), None);
    bufs.return_pending(kept(0));
    assert_eq!(count(&bufs), Some(0), "an empty pool is taken");
    bufs.return_pending(kept(Spare::KEPT + 6));
    assert_eq!(count(&bufs), Some(Spare::KEPT));
    let mut bufs = SolveBufs::default();
    bufs.return_pending(kept(Spare::KEPT + 6));
    assert_eq!(count(&bufs), Some(Spare::KEPT), "the first is cut too");
    let mut bufs = SolveBufs::default();
    bufs.return_pending(kept(60));
    bufs.return_pending(kept(0));
    assert_eq!(count(&bufs), Some(60), "an empty list adds none");
    bufs.return_pending(kept(10));
    assert_eq!(count(&bufs), Some(Spare::KEPT), "room for four");
}

/// Under the bound a plain model's first solve waits for Kish's size of a
/// row per coefficient, whatever weight one row carries; a model with a
/// prior does not wait.
#[test]
fn a_first_solve_under_the_bound_waits_for_kish_unless_it_has_a_prior() {
    for prior in [false, true] {
        let mut c = cfg(2, 1);
        c.decay = Decay::Halflife(f64::INFINITY);
        c.prior_weight = prior.then_some(3.0);
        let mut m = EwRidge::new(c).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        if prior {
            m.set_dynamic_prior_flat(Some(&[0.1, 0.5, 0.5]));
        }
        let data = rows(3, 2, 1, 3);
        for (i, (r, w)) in data.iter().zip([1e6, 1.0, 1.0]).enumerate() {
            m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), w);
        }
        // Three rows of weight 1e6, 1 and 1: Kish's size just above 1.
        let fit = m.coefficients().map(|b| b[0].iter().all(|v| v.is_finite()));
        assert_eq!(fit == Some(true), prior, "{fit:?}");
    }
}

/// A shut first solve leaves every reader's slots with no fit and no shares,
/// each at its own index.
#[test]
fn a_shut_solve_clears_each_readers_own_slots() {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(1.0);
    c.ridge = vec![0.1, 1.0];
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let data = rows(20, 2, 2, 4);
    feed(&mut m, &data[..12]);
    assert!(
        m.coefficients()
            .unwrap()
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );
    // The fit set aside and a row learned whose weight leaves Kish's size
    // near 1, then a solve.
    m.forget_coefficients();
    m.step(&data[12].x, &[Some(1.0), Some(2.0)], 1.0, 1e9);
    m.solve_fit();
    for (slot, coef) in m.coefficients().unwrap().iter().enumerate() {
        assert!(coef.iter().all(|v| v.is_nan()), "slot {slot}: {coef:?}");
    }
    assert!(m.ready.pending.iter().all(Option::is_none));
    assert!(m.ready.edf.iter().all(|v| v.is_nan()), "{:?}", m.ready.edf);
    assert!(m.ready.system_of.iter().all(|&s| s == usize::MAX));
}

/// The uncentred right-hand sides are formed only for the solves that read
/// them: a centred fit, and one under `evidence`, forms none.
#[test]
fn only_an_uncentred_solve_forms_the_raw_cross_moments() {
    let formed = |c: EwRidgeCfg| {
        UNCENTRED_FORMED.set(0);
        let mut m = EwRidge::new(c).unwrap();
        feed(&mut m, &rows(10, 2, 2, 5));
        UNCENTRED_FORMED.get()
    };
    assert_eq!(formed(cfg(2, 2)), 0);
    let mut origin = cfg(2, 2);
    origin.fit_intercept = false;
    assert!(formed(origin.clone()) > 0);
    origin.ridge = vec![0.0];
    origin.evidence = Some(EvidenceCfg::ml2());
    assert_eq!(formed(origin), 0);
}

/// A kept constraint projection is one per kept system, rewritten with them
/// at every solve.
#[test]
fn a_priors_constraint_projections_are_one_per_system() {
    let mut c = cfg(2, 2);
    c.prior_weight = Some(2.0);
    c.constraints = Some(crate::LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    });
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    m.set_dynamic_prior_flat(Some(&[0.0, 0.5, 0.5, 0.0, 0.5, 0.5]));
    let data = rows(12, 2, 2, 6);
    for (i, r) in data.iter().enumerate() {
        m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), r.w);
        if let Some(kf) = m.factors.kept.as_ref() {
            assert!(!m.ready.systems.is_empty());
            assert_eq!(kf.projs.len(), m.ready.systems.len(), "row {i}");
        }
    }
}

/// A target with no row has no fit unless a prior it is solved with covers
/// every coefficient: not without a dynamic prior, and not where the
/// intercept is left out of it.
#[test]
fn an_unseen_target_keeps_a_fit_only_from_a_whole_prior() {
    for (include, dynamic, fit) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let mut c = cfg(2, 2);
        c.prior_weight = Some(2.0);
        c.prior_include_intercept = include;
        let mut m = EwRidge::new(c).unwrap();
        m.set_min_weight_output_only(true);
        if dynamic {
            m.set_dynamic_prior_flat(Some(&[0.1, 0.5, 0.5, 0.2, 0.3, -0.3]));
        }
        for (i, r) in rows(10, 2, 2, 7).iter().enumerate() {
            m.step(&r.x, &[r.y[0], None], f64::from(u8::from(i > 0)), r.w);
        }
        let coef = &m.coefficients().unwrap()[1];
        assert_eq!(
            coef.iter().all(|v| v.is_finite()),
            fit,
            "include {include} dynamic {dynamic}: {coef:?}"
        );
    }
}
