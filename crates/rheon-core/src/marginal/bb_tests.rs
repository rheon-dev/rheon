//! Rows pooled into a window's sums, and what the bins hold while
//! their edges or a refit wait.

use super::window::MarginalMoments;
use super::*;
use crate::window::Aggregate;

fn cfg(p: usize, t: usize) -> MarginalCfg {
    MarginalCfg {
        n_features: p,
        n_targets: t,
        decay: Decay::Halflife(20.0),
        min_weight: vec![0.0; t],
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

const P: usize = 3;
const T: usize = 2;

/// Features, targets and a weight.
type Row = ([f64; P], [Option<f64>; T], f64);

fn empty() -> MarginalMoments {
    MarginalMoments {
        w_sum: 0.0,
        wt: vec![0.0; T],
        qt: vec![0.0; T],
        my: vec![0.0; T],
        syy: vec![0.0; T],
        mx: vec![0.0; P * T],
        sxx: vec![0.0; P * T],
        sxy: vec![0.0; P * T],
        rows: Some(vec![0; T]),
        lag: None,
        qt_lo: Vec::new(),
        my_lo: vec![0.0; T],
        mx_lo: vec![0.0; P * T],
    }
}

/// Features, targets (some missing) and a weight of 1 to 3 per row.
fn rows() -> Vec<Row> {
    let mut g = crate::SplitMix64::new(29);
    (0..40)
        .map(|i| {
            let x = [g.uniform() * 4.0 - 1.0, 10.0 + g.uniform(), g.uniform()];
            let y = [
                (i % 3 != 0).then(|| 2.0 * x[0] + g.uniform()),
                (i % 5 != 0).then(|| x[1] - g.uniform()),
            ];
            (x, y, 1.0 + g.uniform() * 2.0)
        })
        .collect()
}

/// The moments the definition gives over the rows: `W` the weight of every
/// row, per target the weight, squared weight and count of the rows with the
/// target, and over them the weighted means and the weighted mean-form
/// (co)variances about those means.
fn definition(rows: &[Row]) -> MarginalMoments {
    let mut m = empty();
    m.w_sum = rows.iter().map(|r| r.2).sum();
    for t in 0..T {
        let held: Vec<_> = rows.iter().filter(|r| r.1[t].is_some()).collect();
        let w: f64 = held.iter().map(|r| r.2).sum();
        let mean = |f: &dyn Fn(&Row) -> f64| held.iter().map(|r| r.2 * f(r)).sum::<f64>() / w;
        let y = |r: &Row| r.1[t].unwrap();
        m.wt[t] = w;
        m.qt[t] = held.iter().map(|r| r.2 * r.2).sum();
        m.rows.as_mut().unwrap()[t] = held.len() as u64;
        m.my[t] = mean(&y);
        m.syy[t] = mean(&|r| (y(r) - m.my[t]).powi(2));
        for j in 0..P {
            let c = t * P + j;
            m.mx[c] = mean(&|r| r.0[j]);
            m.sxx[c] = mean(&|r| (r.0[j] - m.mx[c]).powi(2));
            m.sxy[c] = mean(&|r| (r.0[j] - m.mx[c]) * (y(r) - m.my[t]));
        }
    }
    m
}

fn close(a: &MarginalMoments, b: &MarginalMoments, what: &str) {
    let near = |x: &[f64], y: &[f64], name: &str| {
        for (i, (x, y)) in x.iter().zip(y).enumerate() {
            assert!(
                (x - y).abs() <= 1e-9 * y.abs().max(1.0),
                "{what}: {name}[{i}] {x} against {y}"
            );
        }
    };
    near(&[a.w_sum], &[b.w_sum], "w_sum");
    for (x, y, name) in [
        (&a.wt, &b.wt, "wt"),
        (&a.qt, &b.qt, "qt"),
        (&a.my, &b.my, "my"),
        (&a.syy, &b.syy, "syy"),
        (&a.mx, &b.mx, "mx"),
        (&a.sxx, &b.sxx, "sxx"),
        (&a.sxy, &b.sxy, "sxy"),
    ] {
        near(x, y, name);
    }
    assert_eq!(a.rows, b.rows, "{what}: rows");
}

/// One row as a window's block, held short.
fn row((x, y, w): &Row) -> MarginalMoments {
    MarginalMoments {
        w_sum: *w,
        wt: y
            .iter()
            .map(|y| if y.is_some() { *w } else { 0.0 })
            .collect(),
        qt: Vec::new(),
        my: y.iter().map(|y| y.unwrap_or(0.0)).collect(),
        syy: Vec::new(),
        mx: x.to_vec(),
        sxx: Vec::new(),
        sxy: Vec::new(),
        rows: None,
        lag: None,
        qt_lo: Vec::new(),
        my_lo: Vec::new(),
        mx_lo: Vec::new(),
    }
}

/// Rows pooled one by one, and two halves of them pooled, are the moments of
/// the definition over them, on every count of rows.
#[test]
fn pooling_rows_is_the_definition_over_them() {
    let data = rows();
    let sums = |rows: &[Row]| {
        let mut m = empty();
        for r in rows {
            m.pool_in(&row(r), &[1.0], false);
        }
        m
    };
    for i in 2..data.len() {
        let want = definition(&data[..=i]);
        close(&sums(&data[..=i]), &want, &format!("row {i}"));
        let mut halves = sums(&data[i / 2..=i]);
        halves.pool_in(&sums(&data[..i / 2]), &[1.0], true);
        close(&halves, &want, &format!("halves of {i}"));
        // A row other rows join.
        let mut from_row = row(&data[i]);
        from_row.pool_in(&sums(&data[..i]), &[1.0], true);
        close(&from_row, &want, &format!("onto row {i}"));
    }
}

fn binned(warm: usize, refit: u32, stat: crate::BinStat) -> Marginal {
    let mut c = cfg(3, 2);
    c.bins = Some(Box::new(crate::BinCfg {
        n_bins: 4,
        edges: (warm == 0).then(|| vec![vec![-0.5, 0.0, 0.5]; 3]),
        rule: crate::BinRule::Quantile,
        warm_rows: warm,
        stat,
        refit_rows: refit,
        mad_anchor: true,
        budget_mib: None,
        warm_clock: None,
        refit_clock: None,
    }));
    Marginal::new(c).unwrap()
}

const HUBER: crate::BinStat = crate::BinStat::Huber { delta: 1.345 };

/// A row is held while the edges are learned or a refit waits, and only a
/// row of weight above 0 that is a number.
#[test]
fn a_row_is_held_while_edges_or_a_refit_wait_for_it() {
    for (warm, refit, waits) in [(100, 0, true), (0, 0, false), (0, 500, true)] {
        let m = binned(warm, refit, HUBER);
        let bins = m.bins.as_deref().unwrap();
        let cfg = m.cfg.bins.as_deref().unwrap();
        assert_eq!(bins.holds(cfg, 1.0), waits, "warm {warm} refit {refit}");
        for w in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(!bins.holds(cfg, w), "warm {warm} refit {refit} weight {w}");
        }
    }
}

/// The bytes of the held rows add the deviations only where a Huber histogram
/// exists and its refit waits for them.
#[test]
fn held_rows_take_their_deviations_only_while_a_refit_waits() {
    let rows = 7;
    let bytes = |warm: usize, refit: u32, stat: crate::BinStat| {
        let m = binned(warm, refit, stat);
        let bins = m.bins.as_deref().unwrap();
        bins.held_bytes(m.cfg.bins.as_deref().unwrap(), rows, 3, 2)
    };
    let held = crate::margbins::hold_bytes(rows, 3, 2) as u64;
    let devs = crate::margbins::held_devs_bytes(rows, 2) as u64;
    assert!(devs > 0);
    assert_eq!(bytes(0, 500, HUBER), held + devs, "a histogram and a refit");
    assert_eq!(bytes(100, 500, HUBER), held, "no histogram yet");
    assert_eq!(bytes(0, 0, HUBER), held, "no refit");
}
