//! Two robust models are equal exactly when every field of their state is, so a
//! model a save and a load would change is never reported as unchanged: each
//! compared field alone makes two models unequal, a copy stays equal, and the
//! fields that are working space (a solve's scratch, the row's buffer) do not.

use super::*;
use crate::OnlineModel;

fn cfg(loss: RobustLoss) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        loss,
        ridge: 1e-6,
        standardize: true,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 20,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

fn fitted(loss: RobustLoss) -> Robust {
    let mut m = Robust::new(cfg(loss)).expect("a valid configuration");
    for i in 0..60_u32 {
        let t = f64::from(i);
        let x = [(t * 0.7).sin(), (t * 1.3).cos()];
        let y = [
            Some(1.0 + 2.0 * x[0] - x[1] + 0.1 * (t * 2.9).sin()),
            Some(x[1] - 0.2 * (t * 3.7).cos()),
        ];
        m.step(&x, &y, 1.0, 1.0);
    }
    m
}

fn models() -> [Robust; 2] {
    [
        fitted(RobustLoss::Huber { delta: 1.345 }),
        fitted(RobustLoss::Quantile { tau: 0.3 }),
    ]
}

/// Drops the last element, or says there was none to drop.
fn drop_last<T>(v: &mut Vec<T>) -> bool {
    v.pop().is_some()
}

type Change = (&'static str, fn(&mut Robust) -> bool);

/// One change to each field `eq` compares, each saying whether it changed the
/// model (a field one loss leaves empty is changed by the other).
fn changes() -> Vec<Change> {
    vec![
        ("cfg", |m| {
            m.cfg.ridge += 1.0;
            true
        }),
        ("cov", |m| drop_last(&mut m.cov)),
        ("wj", |m| drop_last(&mut m.wj)),
        ("wobs", |m| drop_last(&mut m.wobs)),
        ("nobs", |m| drop_last(&mut m.nobs)),
        ("cross", |m| drop_last(&mut m.cross)),
        ("ybar", |m| drop_last(&mut m.ybar)),
        ("sig2", |m| drop_last(&mut m.sig2)),
        ("wsig", |m| drop_last(&mut m.wsig)),
        ("w_raw", |m| {
            m.w_raw += 1.0;
            true
        }),
        ("beta", |m| {
            m.beta = None;
            true
        }),
        ("since_solve", |m| {
            m.since_solve.step(1.0);
            true
        }),
        ("rows_since_solve", |m| {
            m.rows_since_solve += 1;
            true
        }),
        ("weight_since_solve", |m| {
            m.weight_since_solve += 1.0;
            true
        }),
        ("solve_failures", |m| {
            m.solve_failures += 1;
            true
        }),
        ("ybar_lo", |m| drop_last(&mut m.ybar_lo)),
        ("systems", |m| drop_last(&mut m.systems.0)),
        ("target_min_weight", |m| {
            m.target_min_weight.push(5.0);
            true
        }),
        ("support", |m| drop_last(&mut m.support.stored)),
        ("mad", |m| drop_last(&mut m.mad)),
        ("refit", |m| drop_last(&mut m.refit)),
        ("seen", |m| drop_last(&mut m.seen)),
        ("first_period_by_share", |m| {
            m.first_period_by_share = !m.first_period_by_share;
            true
        }),
        ("spread", |m| drop_last(&mut m.spread)),
        ("spread_scale", |m| {
            m.spread_scale.push(vec![1.0]);
            true
        }),
        ("warm_by_variance", |m| {
            m.warm_by_variance = !m.warm_by_variance;
            true
        }),
        ("wsq", |m| drop_last(&mut m.wsq)),
        ("place", |m| {
            m.place = match m.place {
                Some(_) => None,
                None => Some(Default::default()),
            };
            true
        }),
        ("over", |m| {
            m.over = match m.over {
                Some(_) => None,
                None => Some(1),
            };
            true
        }),
        ("warned", |m| {
            m.warned = !m.warned;
            true
        }),
        ("ridge_relative", |m| {
            m.ridge_relative = !m.ridge_relative;
            true
        }),
        ("ridge_by_curvature", |m| {
            m.ridge_by_curvature = !m.ridge_by_curvature;
            true
        }),
        ("iqr", |m| drop_last(&mut m.iqr)),
        ("vsq", |m| drop_last(&mut m.vsq)),
        ("wband", |m| drop_last(&mut m.wband)),
    ]
}

#[test]
fn a_model_equals_its_copy() {
    for m in models() {
        assert!(m == m.clone());
    }
}

#[test]
fn each_compared_field_alone_makes_two_models_unequal() {
    let models = models();
    for (name, change) in changes() {
        let mut changed = 0;
        for m in &models {
            let mut other = m.clone();
            if !change(&mut other) {
                continue;
            }
            changed += 1;
            assert!(*m != other, "{name}: a changed model still compares equal");
            assert!(other != *m, "{name}: a changed model still compares equal");
        }
        assert!(changed > 0, "{name}: neither loss gives the field anything");
    }
}

/// The row's buffer is working space: two models that differ only in it are
/// equal, and what is written into it through the slice is read back.
#[test]
fn the_rows_buffer_holds_what_is_written_and_compares_equal() {
    let [m, _] = models();
    let mut other = m.clone();
    other.zbuf.clear();
    other.zbuf.push(7.0);
    other.zbuf.push(9.0);
    assert_eq!(other.zbuf.len(), 2);
    assert_eq!(other.zbuf[1], 9.0);
    assert!(m == other);
}

/// Data shares are equal by their values, the intercept's NaN included, and
/// unequal where one value differs.
#[test]
fn data_shares_are_equal_by_value() {
    let [m, _] = models();
    let a = m.support.clone();
    assert!(a == a.clone());
    let mut b = a.clone();
    b.settle();
    assert!(b == a);
    let k = b.stored[0].len();
    b.stored[0][k - 1] = if b.stored[0][k - 1] == 0.5 { 0.25 } else { 0.5 };
    assert!(b != a);
}
