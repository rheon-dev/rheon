//! What the rows `ordinal`'s default gate serves cost where a rare class is
//! likely, far out along the slope, read at fixed rows
//! (`class_risk/probe.rs`).
//!
//! At two classes the slope is learned from the rare class alone, and at a
//! true probability of 0.18 the statistic reads low (`class_risk.rs`): the
//! bounds below state how many reads are served there and at what. At four
//! the common classes place the slope.

use super::*;
use crate::class_risk::probe::{Low, Read, hold, line, probe};

const LIMIT: f64 = 0.125;

/// Reads at the first feature 0, 3, 4 and 5 and the others 0, the slope
/// `slope` on the first alone.
fn read(
    link: OrdinalLink,
    cuts: &[f64],
    (k, slope, h): (usize, f64, f64),
    streams: u64,
    span: (usize, usize),
) -> Vec<Read> {
    let truth = |x: &[f64]| {
        let mut c = Cats::default();
        c.eval(link, cuts, slope * x[0]);
        c.p
    };
    let at: Vec<Vec<f64>> = [0.0, 3.0, 4.0, 5.0]
        .iter()
        .map(|v| {
            let mut x = vec![0.0; k];
            x[0] = *v;
            x
        })
        .collect();
    let new = || {
        Ordinal::new(OrdinalCfg {
            n_features: k,
            n_classes: cuts.len() + 1,
            link,
            decay: Decay::Halflife(h),
            ..OrdinalCfg::default()
        })
        .unwrap()
    };
    probe(new, truth, k, streams, span, &at)
}

fn low(at: usize, share: f64, cost: f64) -> Low {
    Low { at, share, cost }
}

/// The upper of two classes has 1% of the rows, and probabilities of 0.18,
/// 0.5 and 0.82 at the far rows.
fn two_classes(k: usize, own: [f64; 3]) {
    let name = |h: &str| format!("two classes, {k} features, {h}");
    let at = |h: f64| read(OrdinalLink::Logit, &[6.0], (k, 1.5, h), 80, (400, 1200));
    let far = [low(1, 0.55, 0.37), low(2, 0.03, 3.0), low(3, 0.02, 4.6)];
    hold(&name("half-life 100"), &at(100.0), LIMIT, &far, own[0]);
    let far = [low(1, 0.03, 0.65), low(3, 0.01, 1.2)];
    hold(&name("half-life 30"), &at(30.0), LIMIT, &far, own[1]);
    let got = at(f64::INFINITY);
    let far = [low(2, 0.28, 0.9)];
    hold(&name("no half-life"), &got, LIMIT, &far, own[2]);
    // Withheld for want of rows, not for good.
    assert!(got[1].share > 0.65, "{:?}", got[1]);
}

#[test]
fn rows_where_a_rare_class_is_likely_are_not_served_at_its_share() {
    two_classes(2, [0.97, 0.92, 0.98]);
}

#[test]
#[ignore = "extended: 80 streams of 1,200 rows at 5 and at 10 features"]
fn rows_where_a_rare_class_is_likely_hold_on_more_features() {
    two_classes(5, [0.92, 0.67, 0.97]);
    two_classes(10, [0.70, 0.23, 0.92]);
}

#[test]
#[ignore = "extended: 80 streams of 1,200 rows under each link"]
fn rows_where_a_rare_class_is_likely_hold_past_the_logit() {
    for (link, own) in [(OrdinalLink::Probit, 0.93), (OrdinalLink::Cloglog, 0.82)] {
        let got = read(link, &[3.2], (2, 0.8, 100.0), 80, (400, 1200));
        hold(&format!("{link:?}"), &got, LIMIT, &[], own);
    }
}

/// Four classes, the top one 0.5% of the rows: its far rows are served, and
/// at a cost within the limit.
#[test]
#[ignore = "extended: 30 streams of 1,600 rows at 2 and at 10 features"]
fn four_classes_serve_the_far_rows_within_the_limit() {
    let cuts = [-1.0, 1.0, 6.5];
    for k in [2, 10] {
        for h in [100.0, f64::INFINITY] {
            let got = read(OrdinalLink::Logit, &cuts, (k, 1.5, h), 30, (400, 1600));
            hold(
                &format!("four classes, {k} features, {h}"),
                &got,
                LIMIT,
                &[],
                0.99,
            );
            assert!(got[2].share > 0.7, "{:?}", got[2]);
        }
    }
}

/// `"probability"` serves far rows along a direction the rows barely place
/// confidently, at whole nats, where the default serves none: three even
/// classes, read across the slope, where the truth is the classes' odds at
/// the mean.
#[test]
fn far_rows_across_the_slope_are_served_by_probability_alone() {
    let cuts = [-0.8, 0.8];
    let truth = |x: &[f64]| {
        let mut c = Cats::default();
        c.eval(OrdinalLink::Logit, &cuts, x[0] - 0.8 * x[1]);
        c.p
    };
    let norm = 1.64f64.sqrt();
    let at: Vec<Vec<f64>> = [6.0, 10.0, 20.0, 40.0]
        .iter()
        .map(|d| vec![0.8 * d / norm, d / norm])
        .collect();
    let by = |se_gate: ClassSeGate| {
        let new = || {
            Ordinal::new(OrdinalCfg {
                n_features: 2,
                n_classes: 3,
                decay: Decay::Halflife(20.0),
                se_gate,
                ..OrdinalCfg::default()
            })
            .unwrap()
        };
        let got = probe(new, truth, 2, 150, (400, 1200), &at);
        println!("across, {se_gate:?}: {}", line(&got));
        got
    };
    let served = by(ClassSeGate::Probability);
    assert!(served[..4].iter().all(|r| r.share <= 0.25), "{served:?}");
    assert!(served[3].cost > 3.0 && served[3].cost > served[1].cost);
    let by_default = by(ClassSeGate::LogOdds);
    assert!(
        by_default[..4].iter().all(|r| r.share == 0.0),
        "{by_default:?}"
    );
}
