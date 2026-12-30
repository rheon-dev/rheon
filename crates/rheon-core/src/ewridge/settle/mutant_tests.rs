//! A prior's read-time rules under decay: the decay from the newest learned
//! row to a read, the data share's threshold, when a moved share solves again
//! and what a learned row leaves.

use super::*;
use crate::{FitAge, OnlineModel, Stamp};

const HALF_LIFE: f64 = 20.0;

fn cfg() -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 1,
        n_targets: 3,
        fit_intercept: true,
        decay: Decay::Halflife(HALF_LIFE),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 5.0,
        max_rows_between_solves: 1000,
        solve_share: Some(0.05),
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: Some(4.0),
        prior_include_intercept: true,
    }
}

/// Targets 0 and 1 learn 12 rows; target 2 none, and has a prior.
fn model(c: EwRidgeCfg) -> EwRidge {
    let mut m = EwRidge::new(c).unwrap();
    if m.cfg.prior_weight.is_some() {
        m.set_dynamic_prior(Some(vec![vec![0.5, 1.0]; 3])).unwrap();
    }
    for i in 0..12i32 {
        let x = f64::from(i % 4) - 1.5;
        let d = if i == 0 { 0.0 } else { 1.0 };
        // Stamped as the bank stamps each row, on the row clock.
        m.stamp_next(Stamp::Raw(f64::from(i), 0.0));
        m.step(&[x], &[Some(1.0 + x), Some(2.0 - x), None], d, 1.0);
    }
    m
}

/// The decay from the newest row to a read is `λ(dt)` for `dt > 0` and
/// finite, else 1; 1 where no prior decays at reads.
#[test]
fn a_read_decays_the_weight_from_the_newest_row() {
    let m = model(cfg());
    let lam = |d: f64| Decay::Halflife(HALF_LIFE).factor_at_run_time(d);
    assert_eq!(m.read_lam_step(3.0), lam(3.0));
    for d in [0.0, -3.0, f64::INFINITY, f64::NAN] {
        assert_eq!(m.read_lam_step(d), 1.0, "d {d}");
    }
    let mut empty = EwRidge::new(cfg()).unwrap();
    empty
        .set_dynamic_prior(Some(vec![vec![0.5, 1.0]; 3]))
        .unwrap();
    assert_eq!(empty.read_lam_step(3.0), 1.0, "no weight yet");
    let mut flat = cfg();
    flat.decay = Decay::Halflife(f64::INFINITY);
    assert_eq!(model(flat).read_lam_step(3.0), 1.0, "no decay");
    let mut plain = cfg();
    plain.prior_weight = None;
    assert_eq!(model(plain).read_lam_step(3.0), 1.0, "no prior");

    let mut m = model(cfg());
    let newest = |m: &EwRidge| m.prior_clock.as_deref().and_then(|p| p.newest);
    let at = Stamp::Raw(100.0, 0.0);
    m.prior_clock.get_or_insert_default().newest = Some(at);
    assert_eq!(m.read_lam_at(Stamp::Raw(103.0, 0.0)), lam(3.0));
    for t in [100.0, 97.0, f64::INFINITY] {
        assert_eq!(m.read_lam_at(Stamp::Raw(t, 0.0)), 1.0, "t {t}");
    }
    assert_eq!(newest(&m), Some(at));
}

/// The newest learned stamp is kept, and an older one does not lower it.
#[test]
fn a_learned_row_keeps_the_newest_stamp() {
    let mut m = model(cfg());
    let newest = |m: &EwRidge| m.prior_clock.as_deref().and_then(|p| p.newest);
    let now = m.since_solve.last_stamp().expect("stamped");
    assert_eq!(newest(&m), Some(now));
    let later = Stamp::Raw(1e3, 0.0);
    m.prior_clock.get_or_insert_default().newest = Some(later);
    m.note_prior_learned_stamp();
    assert_eq!(newest(&m), Some(later), "an older row leaves it");
    m.prior_clock.get_or_insert_default().newest = Some(Stamp::Raw(-1e3, 0.0));
    m.note_prior_learned_stamp();
    assert_eq!(newest(&m), Some(now), "a newer row takes it");
    let mut fresh = model(cfg());
    fresh.prior_clock = None;
    fresh.note_prior_learned_stamp();
    assert_eq!(newest(&fresh), Some(now));
}

/// The threshold is the solve share where given, 0 where every row solves or
/// the clock cadence is off, and `1 − λ(solve_every)` otherwise, held under
/// the first period's share.
#[test]
fn the_share_threshold_follows_the_schedule() {
    let mut c = cfg();
    c.solve_share = Some(0.2);
    assert_eq!(model(c).prior_share_threshold(), 0.2);
    let mut c = cfg();
    c.solve_share = None;
    let m = model(c);
    assert!(!m.in_first_period());
    let want = 1.0 - Decay::Halflife(HALF_LIFE).factor_at_run_time(5.0);
    assert_eq!(m.prior_share_threshold(), want);
    let mut first = model({
        let mut c = cfg();
        c.solve_share = None;
        c.solve_every = 40.0;
        c
    });
    first.first_period_by_share = true;
    let wide = 1.0 - (-(40.0 / HALF_LIFE)).exp2();
    assert!(wide > crate::DEFAULT_SOLVE_SHARE);
    assert_eq!(first.prior_share_threshold(), crate::DEFAULT_SOLVE_SHARE);
    let mut c = cfg();
    c.max_rows_between_solves = 1;
    assert_eq!(model(c).prior_share_threshold(), 0.0);
    let mut c = cfg();
    c.solve_share = None;
    c.solve_every = 0.0;
    assert_eq!(model(c).prior_share_threshold(), 0.0);
}

/// The share by its definition: target `j` moved where `W/(W+τ)` at the read
/// is more than the threshold from the share at the last solve, both ways for
/// a current fit, and down from the larger of the solved and held weight
/// otherwise; a target without weight, without a valid prior or solved
/// without one does not count.
#[test]
fn a_moved_share_is_the_definitions() {
    let m0 = model(cfg());
    let wj = m0.acc.wj.clone();
    assert!(wj[0] > 0.0 && wj[2] == 0.0);
    let taus: Vec<f64> = (0..3).map(|j| m0.prior_tau(j).unwrap()).collect();
    let share = |w: f64, tau: f64| w / (w + tau);
    for current in [true, false] {
        for solved in [
            vec![wj[0], wj[1], 0.0],
            vec![wj[0] * 0.5, wj[1], 0.0],
            vec![wj[0] * 2.0, wj[1], 0.0],
            vec![-1.0, wj[1], 0.0],
            vec![wj[0], 0.0, 0.0],
            vec![-1.0, -1.0, 5.0],
            vec![wj[0], wj[1], 5.0],
            vec![],
        ] {
            for read_lam in [1.0, 0.97, 0.9, 0.5, 0.01] {
                let mut m = m0.clone();
                m.fit_age = current.then_some(FitAge::Current);
                m.prior_clock.get_or_insert_default().solved_w = solved.clone();
                let want = (0..2).any(|j| {
                    let prev = match solved.get(j).copied() {
                        Some(w) if w < 0.0 => return false,
                        Some(w) => w,
                        None => wj[j],
                    };
                    let now = share(wj[j] * read_lam, taus[j]);
                    let moved = if current {
                        (share(prev, taus[j]) - now).abs()
                    } else {
                        share(prev.max(wj[j]), taus[j]) - now
                    };
                    moved > 0.05
                });
                assert_eq!(
                    m.prior_share_moved(read_lam),
                    want,
                    "current {current} solved {solved:?} read {read_lam}"
                );
            }
        }
    }
    // Where the prior does not decay, or there is no fit, nothing moves.
    let mut flat = cfg();
    flat.decay = Decay::Halflife(f64::INFINITY);
    let mut m = model(flat);
    m.prior_clock.get_or_insert_default().solved_w = vec![1e6; 3];
    assert!(!m.prior_share_moved(0.01));
    let mut m = m0.clone();
    m.beta = None;
    assert!(!m.prior_share_moved(0.01));
}

/// A read solves a fit whose share moved, whether it was current or behind,
/// and not otherwise; a learned row without a solve leaves a current fit
/// behind; a first solve marked due waits for its read.
#[test]
fn a_read_settles_the_fit_by_its_age() {
    let m0 = model(cfg());
    for age in [None, Some(FitAge::Current)] {
        let mut m = m0.clone();
        m.fit_age = age;
        m.prior_clock.get_or_insert_default().solved_w = m.acc.wj.clone();
        assert!(!m.settle_fit(false, 1.0), "{age:?} unmoved");
        assert!(m.settle_fit(false, 0.01), "{age:?} moved");
        assert_eq!(m.fit_age, Some(FitAge::Current));
    }
    let mut m = m0.clone();
    m.fit_age = Some(FitAge::Current);
    m.learned_without_solve();
    assert_eq!(m.fit_age, None);
    m.fit_age = Some(FitAge::Due);
    m.learned_without_solve();
    assert_eq!(m.fit_age, Some(FitAge::Due));
    assert!(m.first_solve_waits());
    m.fit_age = Some(FitAge::Current);
    assert!(!m.first_solve_waits());
}

/// A state whose prior clock holds a solved weight of 0 restores; a negative
/// one other than -1, or a stamp that is not finite, does not.
#[test]
fn a_restored_prior_clock_is_checked() {
    let check = |w: f64| {
        let mut m = model(cfg());
        m.prior_clock.get_or_insert_default().solved_w = vec![w, 1.0, -1.0];
        m.check_and_norm_prior_clock()
    };
    assert!(check(0.0) && check(2.0) && check(-1.0));
    assert!(!check(-0.5) && !check(f64::NAN) && !check(f64::INFINITY));
    let mut m = model(cfg());
    let pc = m.prior_clock.get_or_insert_default();
    pc.newest = Some(Stamp::Raw(f64::NAN, 0.0));
    assert!(!m.check_and_norm_prior_clock());
    let mut m = model(cfg());
    m.prior_clock = Some(Box::default());
    assert!(m.check_and_norm_prior_clock());
    assert!(m.prior_clock.is_none(), "an empty clock is none");
}

/// A clock holding no stamp and no solved weight is empty.
#[test]
fn a_prior_clock_is_empty_only_with_nothing_kept() {
    assert!(PriorClock::default().is_empty());
    let stamped = PriorClock {
        newest: Some(Stamp::Ns(0)),
        ..PriorClock::default()
    };
    assert!(!stamped.is_empty());
    let solved = PriorClock {
        solved_w: vec![1.0],
        ..PriorClock::default()
    };
    assert!(!solved.is_empty());
}

/// Each target's decayed weight at its solve is kept, and -1 where no valid
/// prior applied.
#[test]
fn the_solved_weight_is_kept_where_a_prior_applied() {
    let priors = vec![vec![0.5, 1.0], vec![f64::NAN, 1.0]];
    let mut pc = PriorClock::default();
    fill_prior_solved_w(&mut pc, Some(&priors), &[8.0, 4.0, 2.0], 0.5, 2);
    assert_eq!(pc.solved_w, vec![4.0, -1.0, -1.0]);
    fill_prior_solved_w(&mut pc, None, &[8.0, 4.0], 1.0, 2);
    assert_eq!(pc.solved_w, vec![-1.0, -1.0]);
}

/// A read differs from the model only where the solve defers and one is due
/// or the clock has moved the share.
#[test]
fn a_read_differs_only_where_something_waits() {
    let mut plain = cfg();
    plain.prior_weight = None;
    let mut m = model(plain);
    m.fit_age = Some(FitAge::Due);
    assert!(!m.read_differs_at(Stamp::Raw(100.0, 0.0)), "nothing defers");
    assert!(m.cut_copy(Stamp::Raw(100.0, 0.0)).is_none());
    let mut m = model(cfg());
    let now = m.since_solve.last_stamp().expect("stamped");
    m.fit_age = Some(FitAge::Current);
    m.prior_clock.get_or_insert_default().solved_w = m.acc.wj.clone();
    assert!(!m.read_differs_at(now), "current and unmoved");
    assert!(m.read_differs_at(Stamp::Raw(200.0, 0.0)), "the share moved");
    m.fit_age = Some(FitAge::Due);
    assert!(m.read_differs_at(now), "due");
}

/// The copy a read reads is the model settled there, made into an earlier
/// copy's buffers where one is handed, windowed or not.
#[test]
fn a_read_copy_is_the_model_settled_there_and_reuses_the_last() {
    for window in [None, Some(6.0)] {
        let mut c = cfg();
        c.window = window;
        if window.is_some() {
            c.prior_weight = None;
        }
        let m = model(c);
        let now = Stamp::Raw(20.0, 0.0);
        let copy = m.cut_copy(now).expect("a deferring model has a read copy");
        let mut settled = m.clone();
        settled.settle_at(now);
        assert_eq!(
            format!("{:?}", copy.coefficients()),
            format!("{:?}", settled.coefficients()),
            "window {window:?}"
        );
        REUSED_COPIES.with(|n| n.set(0));
        let again = m.cut_copy_reusing(now, Some(copy)).expect("a copy");
        assert_eq!(REUSED_COPIES.with(|n| n.get()), 1, "window {window:?}");
        assert_eq!(
            format!("{:?}", again.coefficients()),
            format!("{:?}", settled.coefficients())
        );
    }
}

/// A model stepped with no stamps settles a read all the same: far enough
/// on, the data's share is gone and the fit is the prior's.
#[test]
fn an_unstamped_read_solves_a_moved_share() {
    let mut m = EwRidge::new(cfg()).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.5, 1.0]; 3])).unwrap();
    for i in 0..12i32 {
        let x = f64::from(i % 4) - 1.5;
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[x], &[Some(1.0 + x), Some(2.0 - x), None], d, 1.0);
    }
    assert!(m.next_stamp(1.0).is_none());
    // A fit solved as of the last row: only the moved share can solve it again.
    m.fit_age = Some(FitAge::Current);
    let read = |d_clock: f64| {
        let mut out = crate::Step::default();
        m.read_into(&[2.0], d_clock, &mut out);
        out.pred
    };
    // The prior at x = 2: 0.5 + 1.0 · 2.
    let (near, far) = (read(0.0), read(1e4));
    assert!((far[0] - 2.5).abs() < 1e-6, "{far:?}");
    assert!((far[1] - 2.5).abs() < 1e-6, "{far:?}");
    assert!((near[1] - 2.5).abs() > 0.1, "{near:?}");
}

/// A read at a floor of 0 is the read of the same model with no `min_weight`,
/// to the bit, where `min_weight` holds learning back too: neither the solve a
/// moved share brings nor the identification rule reads the model's own.
#[test]
fn a_floored_read_keeps_the_learning_floor() {
    let read = |min_weight: f64| {
        let mut c = cfg();
        c.min_weight = min_weight;
        let mut m = model(c);
        m.set_identify_limit(Some(1e12));
        let step = m.predict_with_floor(&[2.0], &[None, None, None], HALF_LIFE, 0.0);
        assert_eq!(m.cfg.min_weight, min_weight, "the model's own is put back");
        step.pred
    };
    let (free, held) = (read(0.0), read(1e9));
    // The prior at x = 2 is 0.5 + 1.0 · 2; the rows say 3 and 0.
    assert!(free[0] > 2.5 && free[0] < 3.0, "{free:?}");
    assert!(free[1] > 0.0 && free[1] < 2.5, "{free:?}");
    assert_eq!(free[..2], held[..2]);
}
