//! What the rows `multinomial`'s default gate serves cost where a rare class
//! is likely, far out along slopes its few rows have not placed: read at fixed
//! rows, as a stream's own average hides them (`class_risk/probe.rs`).
//!
//! At a true probability near 1/4 under a half-life the statistic reads low
//! (`class_risk.rs`): the served reads there cost up to two and a half times
//! the limit, and the bounds below state how many and how much.

use super::*;
use crate::class_risk::probe::{Low, Read, hold, line, probe};

const LIMIT: f64 = 0.125;

fn soft(z: &[f64]) -> Vec<f64> {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
    let t: f64 = e.iter().sum();
    e.iter().map(|v| v / t).collect()
}

/// The first feature at each of `at`, the others at 0.
fn along(k: usize, at: &[f64]) -> Vec<Vec<f64>> {
    at.iter()
        .map(|v| {
            let mut x = vec![0.0; k];
            x[0] = *v;
            x
        })
        .collect()
}

fn read(
    (c, k, h): (usize, usize, f64),
    streams: u64,
    span: (usize, usize),
    truth: impl Fn(&[f64]) -> Vec<f64>,
    at: &[f64],
) -> Vec<Read> {
    let new = || {
        Multinomial::new(MultinomialCfg {
            n_features: k,
            n_classes: c,
            decay: Decay::Halflife(h),
            ..MultinomialCfg::default()
        })
        .unwrap()
    };
    probe(new, truth, k, streams, span, &along(k, at))
}

fn low(at: usize, share: f64, cost: f64) -> Low {
    Low { at, share, cost }
}

/// Class 1 has 1% of the rows and a slope of 1.5, so probabilities of 0.004,
/// 0.25, 0.41, 0.60 and 0.87 at the rows read.
const ONE_PERCENT: [f64; 5] = [0.0, 3.0, 3.5, 4.0, 5.0];

fn one_percent(x: &[f64]) -> Vec<f64> {
    soft(&[0.0, -5.6 + 1.5 * x[0]])
}

fn a_rare_class(k: usize, own: [f64; 3]) {
    let at = &ONE_PERCENT;
    let got = read((2, k, 100.0), 100, (400, 1200), one_percent, at);
    let far = [
        low(1, 0.36, 0.32),
        low(2, 0.07, 0.95),
        low(3, 0.02, 2.3),
        low(4, 0.02, 2.3),
    ];
    hold(
        &format!("{k} features, half-life 100"),
        &got,
        LIMIT,
        &far,
        own[0],
    );
    let got = read((2, k, 30.0), 100, (200, 1000), one_percent, at);
    let far = [
        low(1, 0.02, 0.9),
        low(2, 0.01, 2.2),
        low(3, 0.01, 3.4),
        low(4, 0.01, 3.4),
    ];
    hold(
        &format!("{k} features, half-life 30"),
        &got,
        LIMIT,
        &far,
        own[1],
    );
    let got = read((2, k, f64::INFINITY), 100, (100, 1500), one_percent, at);
    hold(
        &format!("{k} features, no half-life"),
        &got,
        LIMIT,
        &[],
        own[2],
    );
    // Withheld for want of rows, not for good.
    assert!(got[3].share > 0.2, "{:?}", got[3]);
}

#[test]
fn rows_where_a_rare_class_is_likely_are_not_served_at_its_share() {
    a_rare_class(2, [0.97, 0.87, 0.98]);
}

#[test]
#[ignore = "extended: 100 streams of 1,000 rows at 5 and at 10 features"]
fn rows_where_a_rare_class_is_likely_hold_on_more_features() {
    a_rare_class(5, [0.89, 0.53, 0.95]);
    a_rare_class(10, [0.66, 0.10, 0.84]);
}

/// A class of 0.1% with a slope of 1.5: probabilities of 0.12 and 0.38.
#[test]
#[ignore = "extended: 60 streams of 3,000 rows at 2 and at 10 features"]
fn rows_where_a_class_of_one_in_a_thousand_is_likely_are_withheld() {
    let truth = |x: &[f64]| soft(&[0.0, -8.0 + 1.5 * x[0]]);
    for (k, own) in [(2, 0.98), (10, 0.76)] {
        let got = read((2, k, 300.0), 60, (1200, 3000), truth, &[0.0, 4.0, 5.0]);
        let far = [low(1, 0.06, 0.6), low(2, 0.03, 2.7)];
        hold(
            &format!("one in 1,000, {k} features"),
            &got,
            LIMIT,
            &far,
            own,
        );
    }
}

/// Three classes, the rare one's slope on its own feature: probabilities of
/// 0.14 and 0.42.
#[test]
#[ignore = "extended: 60 streams of 1,600 rows at 5 features, twice"]
fn a_rare_class_beside_two_common_ones_holds_where_it_is_likely() {
    let truth = |x: &[f64]| soft(&[0.0, 0.4 - 0.6 * x[1], -5.4 + 1.5 * x[0]]);
    for (h, own) in [(100.0, 0.87), (20.0, 0.21)] {
        let got = read((3, 5, h), 60, (400, 1600), truth, &[0.0, 3.0, 4.0]);
        let far = [low(2, 0.02, 2.0)];
        hold(
            &format!("three classes, half-life {h}"),
            &got,
            LIMIT,
            &far,
            own,
        );
    }
}

/// What the cap is for: a class of few rows leaves the others' rows served.
#[test]
fn a_rare_class_leaves_the_streams_own_rows_served() {
    for (level, own) in [(-7.2, 0.96), (-4.9, 0.96)] {
        let truth = |x: &[f64]| soft(&[0.0, 0.3 * x[0], -0.5 * x[1], level + 0.7 * x[0]]);
        let got = read((4, 2, 100.0), 25, (400, 1600), truth, &[0.0, 3.0]);
        hold("one of four rare", &got, LIMIT, &[], own);
    }
}

/// `"probability"` reads low without bound far out along a direction the
/// rows barely place: the log-odds and their error grow together, so the
/// expected loss falls to 0 while a wrong sign costs more the further out.
/// Two even classes, read across the slope, where the truth is even odds. The
/// default holds the error itself and serves none of these rows.
#[test]
fn far_rows_across_the_slope_are_served_by_probability_alone() {
    let truth = |x: &[f64]| soft(&[0.0, x[0] - 0.8 * x[1]]);
    let norm = 1.64f64.sqrt();
    let at: Vec<Vec<f64>> = [6.0, 10.0, 20.0, 40.0]
        .iter()
        .map(|d| vec![0.8 * d / norm, d / norm])
        .collect();
    let by = |se_gate: ClassSeGate, h: f64| {
        let new = || {
            Multinomial::new(MultinomialCfg {
                n_features: 2,
                n_classes: 2,
                decay: Decay::Halflife(h),
                se_gate,
                ..MultinomialCfg::default()
            })
            .unwrap()
        };
        let got = probe(new, truth, 2, 150, (400, 1200), &at);
        println!("across, {h} {se_gate:?}: {}", line(&got));
        got
    };
    // At a half-life of 100 the rows place the direction 6 out, not 10.
    for (h, bounds) in [
        (20.0, [0.05, 0.05, 0.10, 0.20]),
        (100.0, [1.0, 0.05, 0.08, 0.12]),
    ] {
        let served = by(ClassSeGate::Probability, h);
        for (r, most) in served.iter().zip(bounds) {
            assert!(r.share <= most, "{h}: {r:?}");
        }
        // Whole nats, and more of them the further out.
        assert!(served[3].cost > 3.0 && served[3].cost > served[1].cost);
        for (r, most) in by(ClassSeGate::LogOdds, h).iter().zip(bounds) {
            assert!(
                r.share == 0.0 || most == 1.0 && r.cost <= LIMIT,
                "{h}: {r:?}"
            );
        }
    }
}
