//! What a shard merge takes and refuses, the rows a span of the clock holds
//! against its cap, and the Kish gate.

use super::*;
use crate::{OnlineModel, Stamp};

fn cfg() -> MarginalCfg {
    MarginalCfg {
        n_features: 2,
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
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

fn plain() -> MarginalCfg {
    cfg()
}

fn bins(edges: bool, warm: usize, warm_clock: Option<f64>) -> Box<crate::BinCfg> {
    Box::new(crate::BinCfg {
        n_bins: 4,
        edges: edges.then(|| vec![vec![-0.5, 0.0, 0.5]; 2]),
        rule: crate::BinRule::Quantile,
        warm_rows: warm,
        stat: crate::BinStat::Mean,
        refit_rows: 0,
        mad_anchor: true,
        budget_mib: None,
        warm_clock,
        refit_clock: None,
    })
}

fn row(i: usize) -> ([f64; 2], f64) {
    let mut g = crate::SplitMix64::new(7 + i as u64);
    let x = [g.uniform() - 0.5, g.uniform() * 2.0];
    (x, x[0] + g.uniform())
}

fn fed(c: MarginalCfg, n: usize) -> Marginal {
    let mut m = Marginal::new(c).unwrap();
    for i in 0..n {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

/// An undecayed model without a window or lags merges, with fixed bin edges
/// or without bins; every other is refused, and says why.
#[test]
fn a_shard_merge_takes_only_undecayed_unwindowed_states_without_lags() {
    let with = |f: fn(&mut MarginalCfg)| {
        let mut c = cfg();
        f(&mut c);
        c
    };
    for (what, c) in [
        ("plain", cfg()),
        ("fixed edges", with(|c| c.bins = Some(bins(true, 0, None)))),
    ] {
        assert!(fed(c, 10).merge_parts().is_ok(), "{what}");
    }
    for (what, c, why) in [
        (
            "decay",
            with(|c| c.decay = Decay::Halflife(20.0)),
            "with decay",
        ),
        ("window", with(|c| c.window = Some(100.0)), "windowed"),
        ("lags", with(|c| c.lags = vec![1]), "lagged"),
        (
            "cross lags",
            with(|c| {
                c.lags = vec![1];
                c.cross_lags = Some(vec![1]);
            }),
            "lagged",
        ),
        (
            "edges still learned",
            with(|c| c.bins = Some(bins(false, 100, None))),
            "held",
        ),
    ] {
        let err = fed(c, 10).merge_parts().err().expect(what);
        assert!(err.contains(why), "{what}: {err}");
    }
    let empty = fed(with(|c| c.bins = Some(bins(false, 100, None))), 0);
    let err = empty.merge_parts().err().expect("no edges");
    assert!(err.contains("bin edges are fixed"), "{err}");
    // Rows held for a sharded flush are not in the pairs yet.
    let mut deferred = fed(cfg(), 10);
    let shards = Shards {
        count: 2,
        run: &run_in_order,
    };
    let (x, y) = row(11);
    deferred.step_sharded(&x, &[Some(y)], 1.0, 1.0, &shards);
    assert!(deferred.held_rows() > 0);
    let err = deferred.merge_parts().err().expect("held rows");
    assert!(err.contains("flushed"), "{err}");
    deferred.flush(&shards);
    assert!(deferred.merge_parts().is_ok());
}

/// Under a span of the clock the rows held for the edges are checked against
/// the cap: a row that would pass it is not learned, and the read reported is
/// the model's read as it stands. Edges fixed by rows are not checked: their
/// bytes are bounded by the rows the settings name.
#[test]
fn only_a_span_of_the_clock_checks_the_rows_held_against_the_cap() {
    let mut c = cfg();
    c.bins = Some(bins(false, 100, None));
    let mut counted = fed(c.clone(), 3);
    counted.bins.as_mut().unwrap().state_cap = Some(1);
    let (x, y) = row(20);
    let step = counted.step(&x, &[Some(y)], 1.0, 1.0);
    assert_eq!(counted.bins.as_ref().unwrap().held.len(), 4);
    assert_eq!(step.n_eff, 3.0);

    c.bins = Some(bins(false, 0, Some(1000.0)));
    let mut spanned = fed_on_clock(c, 3);
    spanned.bins.as_mut().unwrap().state_cap = Some(1);
    spanned.stamp_next(Stamp::from(3.0));
    let step = spanned.step(&x, &[Some(y)], 1.0, 1.0);
    assert_eq!(spanned.bins.as_ref().unwrap().held.len(), 3, "not learned");
    assert_eq!(step.n_eff, 3.0, "the read as it stands");
    assert_eq!(step.n_eff, spanned.n_eff());
}

fn fed_on_clock(c: MarginalCfg, n: usize) -> Marginal {
    let mut m = Marginal::new(c).unwrap();
    for i in 0..n {
        let (x, y) = row(i);
        m.stamp_next(Stamp::from(i as f64));
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m
}

/// Once the edges are fixed nothing is held, and no cap stops a row.
#[test]
fn a_fixed_histogram_holds_no_rows_to_check() {
    let mut c = cfg();
    c.bins = Some(bins(false, 0, Some(2.0)));
    let mut m = fed_on_clock(c, 6);
    assert!(
        m.bins.as_ref().unwrap().hist.is_some(),
        "the span has passed"
    );
    assert!(m.bins.as_ref().unwrap().held.is_empty());
    m.bins.as_mut().unwrap().state_cap = Some(1);
    let (x, y) = row(20);
    m.stamp_next(Stamp::from(6.0));
    let step = m.step(&x, &[Some(y)], 1.0, 1.0);
    assert_eq!(step.n_eff, 6.0);
    assert_eq!(m.n_eff(), 7.0);
}

/// The bytes the rows held would take, with more of them: the bytes of that
/// many rows.
#[test]
fn a_span_counts_the_rows_it_would_hold() {
    let mut c = cfg();
    c.bins = Some(bins(false, 0, Some(1000.0)));
    let m = fed_on_clock(c, 3);
    let b = m.bins.as_deref().unwrap();
    let cfg = m.cfg.bins.as_deref().unwrap();
    for extra in [0, 1, 2] {
        let want = b.held_bytes(cfg, 3 + extra, 2, 1);
        assert_eq!(
            m.span_held(extra),
            Some((want, b.cap(cfg))),
            "extra {extra}"
        );
    }
    assert!(fed(plain(), 3).span_held(0).is_none());
}

/// A floor on Kish's size withholds the correlation until the size reaches it,
/// and no more: a floor of 0 withholds none.
#[test]
fn a_kish_floor_withholds_the_correlation_below_it() {
    for floor in [0.0, 3.0] {
        let mut c = cfg();
        c.min_weight = vec![floor];
        let mut m = Marginal::new(c).unwrap();
        m.set_min_weight_kish(true);
        for i in 0..8 {
            let (x, y) = row(i);
            m.step(&x, &[Some(y)], 1.0, 1.0);
            if i < 1 {
                continue;
            }
            let got = m.pair(0, 0).corr;
            let size = (i + 1) as f64;
            assert_eq!(
                got.is_finite(),
                size >= floor,
                "floor {floor} row {i}: {got}"
            );
        }
    }
}

/// A target that has had no row has a Kish size of 0, inside a window and
/// without one.
#[test]
fn a_target_without_rows_has_no_kish_size() {
    for window in [None, Some(100.0)] {
        let mut c = cfg();
        c.n_targets = 2;
        c.min_weight = vec![0.0; 2];
        c.window = window;
        let mut m = Marginal::new(c).unwrap();
        for i in 0..5 {
            let (x, y) = row(i);
            m.step(&x, &[Some(y), None], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(m.target_kish(1), 0.0, "{window:?}");
        assert_eq!(m.target_kish(0), 5.0, "{window:?}");
    }
}
