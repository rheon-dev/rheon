//! Evidence maximization's pieces: the hyperpriors it accepts, the
//! posterior kept per slot and read against faer's solves, the fixed point's
//! edges, and the slot each target's fit lands in.

use super::evidence::{EvidenceCfg, EvidenceSlot};
use super::sweep_af_support_tests::*;
use super::*;
use crate::{LowerTriangle, oracle};

/// Each hyperprior is refused where negative or not finite, and accepted at
/// 0 and above.
#[test]
fn a_hyperprior_is_finite_and_at_least_zero() {
    assert!(EvidenceCfg::ml2().validate().is_ok());
    assert!(EvidenceCfg::uniform(1e-6).validate().is_ok());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for field in 0..4 {
            let mut v = [1.0; 4];
            v[field] = bad;
            let c = EvidenceCfg {
                alpha_1: v[0],
                alpha_2: v[1],
                lambda_1: v[2],
                lambda_2: v[3],
            };
            assert!(c.validate().is_err(), "{field} {bad}");
        }
    }
}

/// An SPD matrix of side 3 and its inverse, which stands for `Sigma`.
fn sigma() -> (Vec<f64>, Vec<f64>) {
    let a = vec![4.0, 1.0, 0.5, 1.0, 3.0, -0.7, 0.5, -0.7, 2.0];
    let inv = oracle::inverse(&a);
    (a, inv)
}

fn slot() -> EvidenceSlot {
    let (_, inv) = sigma();
    let mut packed = LowerTriangle::zeros(3);
    let v = packed.packed_mut();
    let mut at = 0;
    for i in 0..3 {
        for j in 0..=i {
            v[at] = inv[i * 3 + j];
            at += 1;
        }
    }
    EvidenceSlot {
        alpha: 2.0,
        lambda: 0.5,
        sigma: packed,
        z: vec![1, 2, 3],
        s: vec![0.5, 2.0, 1.5],
        mean: vec![3.0, -1.0, 0.25],
        centred: true,
        n: 5.0,
    }
}

/// A slot's shape: `alpha` positive and finite or NaN, `lambda` finite and
/// at least 0, a `kk x kk` covariance with a positive scale and a finite
/// mean per column, columns inside the features and a positive finite size.
#[test]
#[allow(clippy::type_complexity)]
fn a_slot_of_each_wrong_shape_is_refused() {
    assert!(slot().has_shape(4));
    let mut ok = slot();
    ok.alpha = f64::NAN;
    assert!(ok.has_shape(4), "no degree of freedom left");
    ok.lambda = 0.0;
    assert!(ok.has_shape(4), "an unpenalized fit");
    #[allow(clippy::type_complexity)]
    let bad: [(&str, fn(&mut EvidenceSlot)); 15] = [
        ("alpha 0", |s| s.alpha = 0.0),
        ("alpha -1", |s| s.alpha = -1.0),
        ("alpha inf", |s| s.alpha = f64::INFINITY),
        ("lambda -1", |s| s.lambda = -1.0),
        ("lambda inf", |s| s.lambda = f64::INFINITY),
        ("sigma of another side", |s| {
            s.sigma = LowerTriangle::zeros(2)
        }),
        ("sigma of side kk + kk", |s| {
            s.sigma = LowerTriangle::zeros(6)
        }),
        ("a scale short", |s| s.s = vec![1.0; 2]),
        ("a mean short", |s| s.mean = vec![0.0; 2]),
        ("a column past the features", |s| s.z = vec![1, 2, 4]),
        ("a scale of 0", |s| s.s = vec![1.0, 0.0, 1.0]),
        ("an infinite scale", |s| s.s = vec![1.0, f64::INFINITY, 1.0]),
        ("a NaN mean", |s| s.mean = vec![0.0, f64::NAN, 0.0]),
        ("a size of 0", |s| s.n = 0.0),
        ("an infinite size", |s| s.n = f64::INFINITY),
    ];
    for (name, spoil) in bad {
        let mut s = slot();
        spoil(&mut s);
        assert!(!s.has_shape(4), "{name}");
    }
}

/// `u'Σu` at `u = (x - mean)/s`, and the predictive deviation
/// `sqrt((1 + 1/n)/alpha + u'Σu)`, without the level's `1/n` through the
/// origin; none where `alpha` is no precision or the form overflows.
#[test]
fn a_slots_form_and_predictive_deviation_are_faers() {
    let s = slot();
    let (a, _) = sigma();
    let x = [1.0, 2.5, 0.5, -1.0];
    let u: Vec<f64> = (0..3).map(|i| (x[s.z[i]] - s.mean[i]) / s.s[i]).collect();
    let want = oracle::quad_form(&a, &u);
    assert_close(s.quad_form(|zi| x[zi]), want, 1e-12, "form");
    assert_close(s.quad_vec(&u), want, 1e-12, "vector form");
    let std = s.pred_std(|zi| x[zi]);
    assert_close(std, (1.2 / 2.0 + want).sqrt(), 1e-12, "centred");
    let mut origin = s.clone();
    origin.centred = false;
    let std = origin.pred_std(|zi| x[zi]);
    assert_close(std, (1.0 / 2.0 + want).sqrt(), 1e-12, "origin");

    let mut none = s.clone();
    none.z.clear();
    none.s.clear();
    none.mean.clear();
    none.sigma = LowerTriangle::zeros(0);
    assert_eq!(none.quad_form(|_| 7.0), 0.0);
    assert_close(none.pred_std(|_| 7.0), 0.6f64.sqrt(), 1e-15, "no column");

    for alpha in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        let mut bad = s.clone();
        bad.alpha = alpha;
        assert!(bad.pred_std(|zi| x[zi]).is_nan(), "alpha {alpha}");
    }
    assert!(s.pred_std(|_| 1e200).is_nan(), "an overflowed form");
}

fn evidence_cfg(k: usize, m: usize) -> EwRidgeCfg {
    let mut c = cfg(k, m);
    c.ridge = vec![0.0];
    c.decay = Decay::Halflife(f64::INFINITY);
    c.evidence = Some(EvidenceCfg::ml2());
    c
}

/// Each target's and feature set's slot is the fit of a model of that target
/// and those features alone.
#[test]
fn each_evidence_slot_is_its_own_target_and_set() {
    let mut c = evidence_cfg(3, 2);
    let sets = [vec![0, 1], vec![1, 2]];
    c.feature_sets = vec![("a".into(), sets[0].clone()), ("b".into(), sets[1].clone())];
    let data = rows(50, 3, 2, 12);
    let mut m = EwRidge::new(c).unwrap();
    feed(&mut m, &data);
    for t in 0..2 {
        for (ci, set) in sets.iter().enumerate() {
            let mut one = EwRidge::new(evidence_cfg(2, 1)).unwrap();
            for r in &data {
                let x: Vec<f64> = set.iter().map(|&i| r.x[i]).collect();
                one.step(&x, &[r.y[t]], 1.0, r.w);
            }
            let want = &one.coefficients().unwrap()[0];
            let got = &m.coefficients().unwrap()[t * 2 + ci];
            assert_close(got[0], want[0], 1e-9, "intercept");
            for (p, &zi) in set.iter().enumerate() {
                assert_close(
                    got[zi + 1],
                    want[p + 1],
                    1e-9,
                    &format!("target {t} set {ci}"),
                );
            }
        }
    }
}

/// Under pairwise gaps a slot's size is its target's own Kish size, over the
/// rows the target is present on.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_pairwise_evidence_fit_reads_its_targets_own_size() {
    let mut c = evidence_cfg(2, 2);
    c.target_gaps = TargetGaps::Pairwise;
    let data = rows(40, 2, 2, 13);
    let mut m = EwRidge::new(c).unwrap();
    feed(&mut m, &data);
    let slots = &m.evidence.as_ref().unwrap().slots;
    for t in 0..2 {
        let w: Vec<f64> = data
            .iter()
            .filter(|r| r.y[t].is_some())
            .map(|r| r.w)
            .collect();
        let (s, q) = (w.iter().sum::<f64>(), w.iter().map(|w| w * w).sum::<f64>());
        assert_close(slots[t].as_ref().unwrap().n, s * s / q, 1e-12, "size");
    }
}

/// A fixed point that runs to its pass cap stands and is counted as a
/// failure, one a solve; one that converges is not counted.
#[test]
fn only_a_fixed_point_at_its_cap_is_counted() {
    // Noise: the fixed point of some rows' sums creeps to its cap. A strong
    // line: every solve converges.
    for strong in [false, true] {
        let mut m = EwRidge::new(evidence_cfg(3, 1)).unwrap();
        let mut s = 1u64;
        let mut counted = 0;
        for i in 0..60 {
            let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let noise = lcg(&mut s);
            let y = if strong {
                2.0 * x[0] - x[1] + x[2] + 0.05 * noise
            } else {
                noise
            };
            let before = m.solve_failures;
            m.step(&x, &[Some(y)], f64::from(u8::from(i > 0)), 1.0);
            let added = m.solve_failures - before;
            assert!(added <= 1, "row {i}: {added}");
            if i >= 10 {
                counted += added;
            }
            if let Some(ev) = m.evidence.as_ref().and_then(|e| e.slots[0].as_ref()) {
                assert!(ev.lambda >= 0.0);
            }
        }
        if strong {
            assert_eq!(counted, 0);
        } else {
            assert!(counted > 0 && counted < 50, "{counted}");
        }
    }
}
