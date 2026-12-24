//! A windowed read's key, the settled read, the warned flag and the widths a
//! state must have.

use super::*;
use crate::{Decay, OnlineModel, Reason, State, Step};

fn cfg(p: usize) -> MarginalCfg {
    MarginalCfg {
        n_features: p,
        n_targets: 1,
        decay: Decay::Halflife(3.0),
        min_weight: vec![0.0],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

fn given_bins(p: usize, stat: crate::BinStat) -> MarginalCfg {
    let mut c = cfg(p);
    c.bins = Some(Box::new(crate::BinCfg {
        n_bins: 3,
        edges: Some(vec![vec![-0.3, 0.3]; p]),
        rule: crate::BinRule::Quantile,
        warm_rows: 2,
        stat,
        refit_rows: 0,
        budget_mib: None,
        warm_clock: None,
        refit_clock: None,
        mad_anchor: false,
    }));
    c
}

fn windowed() -> Marginal {
    let mut c = cfg(1);
    c.window = Some(5.0);
    let mut m = Marginal::new(c).unwrap();
    for i in 0..12 {
        let f = f64::from(i);
        let x = (f * 0.7).sin();
        m.step(&[x], &[Some(2.0 * x + 0.1 * f)], 1.0, 1.0);
    }
    m
}

/// A read's key holds at its own stamp, and not at a later one by which more
/// rows have left the window.
#[test]
fn a_read_key_does_not_hold_once_more_rows_have_left() {
    let m = windowed();
    let near = m.next_stamp(1.0).unwrap();
    let far = m.next_stamp(3.0).unwrap();
    let key = m.read_key_at(near).expect("the window moves");
    assert!(m.read_key_holds(near, &key));
    assert!(!m.read_key_holds(far, &key));
}

/// The settled read writes the whole step: nothing of what it held before.
#[test]
fn a_settled_read_leaves_nothing_of_the_step_before() {
    let m = windowed();
    let want = m.predict(&[0.3], 1.0);
    let mut out = Step {
        withheld: Reason::IllConditioned,
        pred: vec![7.0],
        target_n_eff: vec![3.0],
        ..Step::default()
    };
    m.predict_settled_into(&[0.3], &[], 1.0, &mut out);
    assert_eq!(out.withheld, want.withheld);
    assert_eq!(out.pred, want.pred);
    assert_eq!(out.target_n_eff, want.target_n_eff);
}

/// The warning of a state over its cap is given once: a model that can be
/// over one starts unwarned and remembers being marked; one that cannot is
/// never warned.
#[test]
fn a_marginal_is_warned_only_once_marked() {
    let mut spanned = given_bins(1, crate::BinStat::Huber { delta: 1.0 });
    if let Some(b) = spanned.bins.as_mut() {
        b.edges = None;
        b.warm_rows = 0;
        b.warm_clock = Some(100.0);
        b.refit_clock = Some(100.0);
    }
    let mut m = Marginal::new(spanned).unwrap();
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());

    let mut plain = Marginal::new(given_bins(1, crate::BinStat::Mean)).unwrap();
    plain.mark_state_warned();
    assert!(!plain.state_warned());
}

/// A state whose pair vectors or floors are not the model's widths is
/// refused.
#[test]
fn a_state_of_other_widths_is_refused() {
    let mut m = Marginal::new(cfg(2)).unwrap();
    m.step(&[0.1, 0.2], &[Some(1.0)], 1.0, 1.0);
    assert!(Marginal::restore(&m.state()).is_ok());
    let spoiled = |spoil: fn(&mut Marginal)| {
        let State {
            schema_version,
            model,
        } = m.state();
        let crate::ModelState::Marginal(mut inner) = model else {
            panic!("a marginal state");
        };
        spoil(&mut inner);
        Marginal::restore(&State {
            schema_version,
            model: crate::ModelState::Marginal(inner),
        })
    };
    assert!(spoiled(|_| {}).is_ok());
    assert!(spoiled(|m| m.sxy.push(0.0)).is_err());
    assert!(spoiled(|m| m.cfg.min_weight.push(0.0)).is_err());
    assert!(spoiled(|m| m.rows_t.push(0)).is_err());
}

/// A row whose share of the weight underflows to 0 moves no mean, to the bit:
/// the pair a mean is kept in is left as it was, not rounded afresh. Such a
/// row takes a weight far under the plumbing's floor, which the core accepts.
#[test]
fn a_share_of_the_weight_that_underflows_moves_no_mean() {
    for layout in [FeatureMomentLayout::PerTarget, FeatureMomentLayout::Shared] {
        let mut c = cfg(1);
        c.decay = Decay::Lam(1.0);
        c.feature_moments = layout;
        let mut m = Marginal::new(c).unwrap();
        m.step(&[0.6], &[Some(0.6)], 1.0, 1e20);
        m.step(&[3.3], &[Some(3.3)], 1.0, 1e20);
        let means = |m: &Marginal| {
            [&m.mx, &m.mx_lo, &m.my, &m.my_lo]
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>())
        };
        let before = means(&m);
        assert_ne!(m.my_lo[0], 0.0, "the pair holds a low part");
        assert_ne!(m.mx_lo[0], 0.0, "the pair holds a low part");
        m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
        assert_eq!(means(&m), before, "{layout:?}");
    }
}
