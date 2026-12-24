//! The histogram's clock under the split path, a windowed read's key, the
//! settled read, the warned flag and the widths a state must have.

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

fn in_order(shards: &mut [MarginalShard<'_>]) {
    for shard in shards.iter_mut() {
        shard.run();
    }
}

fn bytes(m: &Marginal) -> Vec<u8> {
    rmp_serde::to_vec(&m.state()).unwrap()
}

/// Rows whose features are all missing write no cell, so the empty histogram
/// is not aged after them: split or not, to the bit.
#[test]
fn rows_of_no_feature_leave_an_empty_histogram_as_it_was_under_the_split() {
    let shards = Shards {
        count: 2,
        run: &in_order,
    };
    for stat in [crate::BinStat::Mean, crate::BinStat::Huber { delta: 1.0 }] {
        let c = given_bins(4, stat);
        let mut plain = Marginal::new(c.clone()).unwrap();
        let mut split = Marginal::new(c).unwrap();
        for i in 0..12 {
            let f = f64::from(i);
            let x = if i < 4 {
                [f64::NAN; 4]
            } else {
                [(f * 0.7).sin(), (f * 1.3).cos(), (f * 2.1).sin(), 0.1]
            };
            let y = [Some((f * 0.4).sin())];
            plain.step(&x, &y, 1.0, 1.0);
            split.step_sharded(&x, &y, 1.0, 1.0, &shards);
        }
        split.flush(&shards);
        assert!(bytes(&split) == bytes(&plain), "{stat:?}");
    }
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
