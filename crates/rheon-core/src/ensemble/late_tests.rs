//! A row learned late, behind rows already learned: every wrapper hands its
//! members the row's age, and a row that is refused takes the age with it.

use super::*;
use crate::{
    Decay, Ftrl, FtrlCfg, FtrlLoss, OnlineBaggingClassifierCfg, OnlineBaggingRegressorCfg,
    OnlineBoostingClassifierCfg, OnlineModel, Robust, RobustCfg, RobustLoss, Stamp,
};

const HALF_LIFE: f64 = 20.0;

fn ftrl(loss: FtrlLoss) -> Ftrl {
    Ftrl::new(FtrlCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(HALF_LIFE),
        alpha: 0.1,
        beta: 1.0,
        l1: 0.0,
        l2: 1.0,
        min_weight: 0.0,
        strict_binary: false,
        loss,
        standardize: false,
        max_step: None,
    })
    .unwrap()
}

fn base(loss: FtrlLoss) -> EnsembleBase {
    EnsembleBase::Ftrl(Box::new(ftrl(loss)))
}

fn row(i: usize) -> ([f64; 2], f64) {
    let a = ((i * 37) % 17) as f64 / 8.0 - 1.0;
    let b = ((i * 11) % 13) as f64 / 6.0 - 1.0;
    ([a, b], f64::from(a + b > 0.0))
}

fn bytes<T: serde::Serialize>(t: &T) -> Vec<u8> {
    rmp_serde::to_vec_named(t).unwrap()
}

/// Forty rows, then five more at weight 0.5 and no clock step, each told where
/// `late` that it is learned a half-life behind rows already learned (the
/// decay over that gap is the 0.5 of its weight), then a row refused for its
/// NaN feature, told an age too where `spent`, then ten more.
fn run<M: OnlineModel>(mut m: M, late: bool, spent: bool) -> M {
    for i in 0..40 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    for i in 40..45 {
        let (x, y) = row(i);
        if late {
            m.hold_row_age(0.5, HALF_LIFE);
        }
        m.step(&x, &[Some(y)], 0.0, 0.5);
    }
    if spent {
        m.hold_row_age(0.5, HALF_LIFE);
    }
    m.step(&[f64::NAN, 0.0], &[Some(1.0)], 0.0, 0.5);
    for i in 45..55 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m
}

/// The wrapper's members learn a late row at its age: they are not the
/// members that learned it in its place. A held age that meets a refused row
/// is gone with it.
fn holds<M: OnlineModel>(what: &str, build: impl Fn() -> M, members: impl Fn(&M) -> Vec<u8>) {
    let (plain, late) = (run(build(), false, false), run(build(), true, false));
    assert_ne!(members(&plain), members(&late), "{what}: the age");
    let spent = run(build(), false, true);
    assert_eq!(
        bytes(&spent.state()),
        bytes(&plain.state()),
        "{what}: spent"
    );
    let mut fresh = build();
    let before = members(&fresh);
    let (x, y) = row(1);
    for _ in 0..5 {
        fresh.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert_ne!(members(&fresh), before, "{what}: learns");
}

#[test]
fn a_late_row_reaches_every_wrappers_members_at_its_age() {
    holds(
        "bagging classifier",
        || {
            let cfg = OnlineBaggingClassifierCfg {
                n_models: 8,
                decay: Decay::Halflife(HALF_LIFE),
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            };
            BaggingClassifierModel::over(cfg, base(FtrlLoss::Logistic)).unwrap()
        },
        |m| bytes(&m.inner().members()),
    );
    holds(
        "bagging regressor",
        || {
            let cfg = OnlineBaggingRegressorCfg {
                n_targets: 1,
                n_models: 8,
                decay: Decay::Halflife(HALF_LIFE),
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            };
            BaggingRegressorModel::over(cfg, base(FtrlLoss::Squared)).unwrap()
        },
        |m| bytes(&m.inner().members()),
    );
    holds(
        "boosting classifier",
        || {
            let cfg = OnlineBoostingClassifierCfg {
                n_models: 8,
                decay: Decay::Halflife(HALF_LIFE),
                max_state_bytes: Some(4 << 20),
                ..Default::default()
            };
            BoostingClassifierModel::over(cfg, base(FtrlLoss::Logistic)).unwrap()
        },
        |m| bytes(&m.inner().members()),
    );
}

/// Thirty rows and a thirty-first, late where `late`.
fn member_step<M: EnsembleMember>(m: &mut M, late: bool) {
    let (x, y) = row(3);
    let mut out = Step::default();
    for i in 0..30 {
        let (x, y) = row(i);
        m.member_step_into(&x, &[Some(y)], 1.0, 1.0, &mut out);
    }
    if late {
        m.member_hold_row_age(0.5, HALF_LIFE);
    }
    m.member_step_into(&x, &[Some(y)], 0.0, 0.5, &mut out);
}

/// A member holds the age for the model under it, as a plain model or as one
/// of the bases.
#[test]
fn a_member_passes_the_age_to_its_model() {
    let (x, y) = row(3);
    let mut own = ftrl(FtrlLoss::Logistic);
    for i in 0..30 {
        let (x, y) = row(i);
        own.step(&x, &[Some(y)], 1.0, 1.0);
    }
    own.hold_row_age(0.5, HALF_LIFE);
    own.step(&x, &[Some(y)], 0.0, 0.5);
    let mut wrapped = crate::OnlineModelMember(ftrl(FtrlLoss::Logistic));
    member_step(&mut wrapped, true);
    assert_eq!(bytes(&wrapped.0), bytes(&own));
    let mut listed = base(FtrlLoss::Logistic);
    member_step(&mut listed, true);
    assert_eq!(
        bytes(&listed),
        bytes(&EnsembleBase::Ftrl(Box::new(own.clone())))
    );
    let mut unheld = base(FtrlLoss::Logistic);
    member_step(&mut unheld, false);
    assert_ne!(bytes(&listed), bytes(&unheld));
}

fn quantile() -> Robust {
    Robust::new(RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(500.0),
        loss: RobustLoss::Quantile { tau: 0.8 },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: crate::HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    })
    .unwrap()
}

/// 200 rows in blocks of 20, those of a block predicted before the first of
/// them is learned and off by one amount: `step` is given each with where it was
/// predicted and is learned.
fn blocks(mut step: impl FnMut(&[f64], f64, Stamp, Stamp)) {
    for i in 0..200 {
        let (x, _) = row(i);
        let off = [0.0, 3.0, -3.0, 1.0, -1.0][(i / 20) % 5];
        let own = ((i * 7) % 10) as f64 / 10.0;
        let (at, learned) = (i as i128, (i / 20 + 1) as i128 * 20);
        step(&x, x[0] + off + own, Stamp::Ns(at), Stamp::Ns(learned));
    }
}

/// A member told where a row was predicted and is learned is the model told it:
/// as a plain model, as one of the bases, and as each member of a bag, which
/// learns the row at the weight of its Poisson draw. One not told is another.
#[test]
fn a_rows_places_reach_the_model_under_every_member() {
    let mut out = Step::default();
    let (mut own, mut untold) = (quantile(), quantile());
    let mut wrapped = crate::OnlineModelMember(quantile());
    let mut listed = EnsembleBase::Robust(Box::new(quantile()));
    let cfg = OnlineBaggingRegressorCfg {
        n_targets: 1,
        n_models: 2,
        decay: Decay::Halflife(500.0),
        max_state_bytes: Some(4 << 20),
        ..Default::default()
    };
    let draws = crate::DrawStream::new(cfg.seed, cfg.group_id, cfg.slot_id);
    let mut bag = BaggingRegressorModel::over(cfg, listed.clone()).unwrap();
    // The bag's members by hand, each with the clock since its last row.
    let mut drawn = [(quantile(), 0.0), (quantile(), 0.0)];
    let mut row_of = 0..;
    blocks(|x, y, at, learned| {
        let y = [Some(y)];
        untold.step_into(x, &y, 1.0, 1.0, &mut out);
        own.hold_places(at, learned);
        own.step_into(x, &y, 1.0, 1.0, &mut out);
        wrapped.member_hold_places(at, learned);
        wrapped.member_step_into(x, &y, 1.0, 1.0, &mut out);
        listed.member_hold_places(at, learned);
        listed.member_step_into(x, &y, 1.0, 1.0, &mut out);
        bag.hold_places(at, learned);
        bag.step_into(x, &y, 1.0, 1.0, &mut out);
        let i = row_of.next().expect("a row");
        let mut draw = draws.reader(crate::LANE_ENSEMBLE_DRAW, i, 0);
        for (m, since) in &mut drawn {
            *since += 1.0;
            let k = draw.next_poisson(1.0) as f64;
            if k > 0.0 {
                m.hold_places(at, learned);
                m.step_into(x, &y, *since, k, &mut out);
                *since = 0.0;
            }
        }
    });
    let (x, _) = row(200);
    let pred = |m: &Robust| m.predict(&x, 1.0).pred[0];
    assert_ne!(pred(&own), pred(&untold), "the premise: they are read");
    assert_eq!(bytes(&wrapped.0), bytes(&own));
    let base = |m: Robust| bytes(&EnsembleBase::Robust(Box::new(m)));
    assert_eq!(bytes(&listed), base(own));
    let members = bag.inner().members().iter().map(bytes);
    assert!(members.eq(drawn.into_iter().map(|(m, _)| base(m))));
}
