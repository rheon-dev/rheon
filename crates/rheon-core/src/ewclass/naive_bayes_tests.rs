//! `ew_class`'s discrete naive Bayes likelihoods (PLAN 808) held to counts
//! written out by hand: every expected posterior below is formed from the
//! class counts a reader can tally from the rows, with scikit-learn's
//! smoothing, and none from the model's own code.

use super::*;
use crate::clock::Decay;

fn cfg(k: usize, nc: usize, decay: Decay) -> EwClassCfg {
    EwClassCfg {
        n_features: k,
        n_classes: nc,
        decay,
        min_weight: 0.0,
        covariance: Covariance::Diagonal,
        precision_prior: 0.0,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

fn nb(likelihood: Likelihood) -> NaiveBayes {
    NaiveBayes {
        likelihood,
        alpha: 1.0,
        binarize: (likelihood == Likelihood::Bernoulli).then_some(0.0),
        norm: false,
        n_categories: Vec::new(),
        max_state_bytes: None,
    }
}

fn model(cfg: EwClassCfg, nb: NaiveBayes) -> EwClass {
    EwClass::with_opts(
        cfg,
        EwClassOpts {
            naive_bayes: Some(nb),
            ..EwClassOpts::default()
        },
    )
    .unwrap()
}

/// The posteriors of class scores `ell`, softmax about the maximum.
fn softmax(ell: &[f64]) -> Vec<f64> {
    let top = ell.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = ell.iter().map(|l| (l - top).exp()).sum();
    ell.iter().map(|l| (l - top).exp() / z).collect()
}

fn close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "got {got:?}, want {want:?}");
    }
}

/// Learn each `(x, label, d_clock)` at weight 1.
fn learn(m: &mut EwClass, rows: &[(&[f64], usize, f64)]) {
    for (x, c, d) in rows {
        m.step(x, &[Some(*c as f64)], *d, 1.0);
    }
}

#[test]
fn multinomial_counts_by_hand() {
    let mut m = model(
        cfg(3, 2, Decay::Halflife(f64::INFINITY)),
        nb(Likelihood::Multinomial),
    );
    learn(
        &mut m,
        &[
            (&[2.0, 0.0, 1.0], 0, 1.0),
            (&[0.0, 3.0, 1.0], 1, 1.0),
            (&[1.0, 1.0, 0.0], 0, 1.0),
        ],
    );
    // Class 0: counts (3, 1, 1) over 2 rows; class 1: (0, 3, 1) over 1.
    // θ_0 = (4, 2, 2) / 8, θ_1 = (1, 4, 2) / 7, alpha 1 over 3 features.
    let x = [1.0, 2.0, 0.0];
    let l0 = (2.0f64 / 3.0).ln() + (4.0f64 / 8.0).ln() + 2.0 * (2.0f64 / 8.0).ln();
    let l1 = (1.0f64 / 3.0).ln() + (1.0f64 / 7.0).ln() + 2.0 * (4.0f64 / 7.0).ln();
    let s = m.step(&x, &[None], 1.0, 1.0);
    close(&s.pred[1..], &softmax(&[l0, l1]), 1e-14);
    assert_eq!(s.pred[0], if l0 >= l1 { 0.0 } else { 1.0 });
    assert_eq!(s.n_eff, 3.0);
    // The coefficients are each class's mean count of each feature.
    close(&m.coefficients()[0], &[1.5, 0.5, 0.5], 1e-15);
    close(&m.coefficients()[1], &[0.0, 3.0, 1.0], 1e-15);
}

#[test]
fn bernoulli_counts_decayed_to_the_row() {
    // A half-life of 1 clock unit, a row a unit: read at clock 3, the rows
    // at 0, 1 and 2 weigh 1/8, 1/4 and 1/2.
    let mut b = nb(Likelihood::Bernoulli);
    b.binarize = Some(0.5);
    let mut m = model(cfg(2, 2, Decay::Halflife(1.0)), b);
    learn(
        &mut m,
        &[
            (&[1.0, 0.0], 0, 0.0),
            (&[0.7, 0.9], 0, 1.0),
            (&[0.2, 3.0], 1, 1.0),
        ],
    );
    let (n0, n1) = (0.125 + 0.25, 0.5);
    // Class 0's indicators: feature 0 on both rows, feature 1 on the second;
    // class 1's: feature 1 alone.
    let (s0, s1) = ([0.375, 0.25], [0.0, 0.5]);
    let x = [0.9, 0.1]; // indicators (1, 0)
    let a: f64 = 1.0;
    let l = |n: f64, s: [f64; 2], prior: f64| {
        prior.ln() + (s[0] + a).ln() + (n - s[1] + a).ln() - 2.0 * (n + 2.0 * a).ln()
    };
    let total = n0 + n1;
    let want = softmax(&[l(n0, s0, n0 / total), l(n1, s1, n1 / total)]);
    let s = m.step(&x, &[None], 1.0, 1.0);
    close(&s.pred[1..], &want, 1e-14);
}

#[test]
fn complement_counts_by_hand_with_and_without_norm() {
    for norm in [false, true] {
        let mut c = nb(Likelihood::Complement);
        c.norm = norm;
        c.alpha = 0.5;
        let mut m = model(cfg(3, 3, Decay::Halflife(f64::INFINITY)), c);
        learn(
            &mut m,
            &[
                (&[4.0, 0.0, 1.0], 0, 1.0),
                (&[0.0, 2.0, 2.0], 1, 1.0),
                (&[1.0, 1.0, 5.0], 2, 1.0),
                (&[2.0, 0.0, 0.0], 0, 1.0),
            ],
        );
        // Counts: class 0 (6, 0, 1), class 1 (0, 2, 2), class 2 (1, 1, 5);
        // all (7, 3, 8). Complement counts plus alpha 0.5:
        let comp = [[1.5, 3.5, 7.5], [7.5, 1.5, 6.5], [6.5, 2.5, 3.5]];
        let x = [1.0, 0.0, 3.0];
        let ell: Vec<f64> = comp
            .iter()
            .map(|r| {
                let z: f64 = r.iter().sum();
                let logged: Vec<f64> = r.iter().map(|v| (v / z).ln()).collect();
                let dot: f64 = logged.iter().zip(&x).map(|(l, xi)| l * xi).sum();
                if norm {
                    dot / logged.iter().sum::<f64>()
                } else {
                    -dot
                }
            })
            .collect();
        let s = m.step(&x, &[None], 1.0, 1.0);
        close(&s.pred[1..], &softmax(&ell), 1e-14);
    }
}

#[test]
fn categorical_counts_by_hand() {
    let mut c = nb(Likelihood::Categorical);
    c.n_categories = vec![3, 2];
    c.alpha = 2.0;
    let mut m = model(cfg(2, 2, Decay::Halflife(f64::INFINITY)), c);
    learn(
        &mut m,
        &[
            (&[0.0, 1.0], 0, 1.0),
            (&[2.0, 1.0], 0, 1.0),
            (&[2.0, 0.0], 1, 1.0),
            (&[0.0, 1.0], 0, 1.0),
        ],
    );
    // Class 0 (3 rows): feature 0 codes (2, 0, 1), feature 1 (0, 3);
    // class 1 (1 row): feature 0 (0, 0, 1), feature 1 (1, 0).
    let x = [2.0, 1.0];
    let a: f64 = 2.0;
    let l0 = (3.0f64 / 4.0).ln()
        + ((1.0 + a) / (3.0 + 3.0 * a)).ln()
        + ((3.0 + a) / (3.0 + 2.0 * a)).ln();
    let l1 = (1.0f64 / 4.0).ln()
        + ((1.0 + a) / (1.0 + 3.0 * a)).ln()
        + ((0.0 + a) / (1.0 + 2.0 * a)).ln();
    let s = m.step(&x, &[None], 1.0, 1.0);
    close(&s.pred[1..], &softmax(&[l0, l1]), 1e-14);
    // One mean per category: class 0's shares of codes 0, 1, 2 and 0, 1.
    close(
        &m.coefficients()[0],
        &[2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 1.0],
        1e-15,
    );
}

#[test]
fn a_row_the_likelihood_cannot_read_is_a_row_of_weight_zero() {
    let mut cat = nb(Likelihood::Categorical);
    cat.n_categories = vec![2, 3];
    for (lk, bad, reason) in [
        (
            nb(Likelihood::Multinomial),
            [1.0, -0.5],
            crate::Reason::FeatureNegative,
        ),
        (
            nb(Likelihood::Complement),
            [-1.0, 0.0],
            crate::Reason::FeatureNegative,
        ),
        (cat.clone(), [2.0, 0.0], crate::Reason::FeatureNotACategory),
        (cat.clone(), [1.0, 0.5], crate::Reason::FeatureNotACategory),
        (cat, [-1.0, 0.0], crate::Reason::FeatureNotACategory),
    ] {
        let rows: [(&[f64], usize, f64); 3] = [
            (&[1.0, 2.0], 0, 1.0),
            (&[0.0, 1.0], 1, 1.0),
            (&[1.0, 0.0], 0, 2.0),
        ];
        let mut m = model(cfg(2, 2, Decay::Halflife(3.0)), lk.clone());
        let mut zero = m.clone();
        learn(&mut m, &rows);
        learn(&mut zero, &rows);
        let read = m.predict(&bad, 1.5);
        assert!(read.pred.iter().all(|p| p.is_nan()));
        assert_eq!(read.withheld, reason);
        let s = m.step(&bad, &[Some(1.0)], 1.5, 1.0);
        assert!(s.pred.iter().all(|p| p.is_nan()), "{lk:?}");
        assert_eq!(s.withheld, reason, "{lk:?}");
        let z = zero.step(&[0.0, 0.0], &[Some(1.0)], 1.5, 0.0);
        assert_eq!(s.n_eff, z.n_eff);
        assert_eq!(m, zero, "{lk:?}: the refused row is the row at weight 0");
    }
}

#[test]
fn a_window_reads_the_counts_of_its_own_rows() {
    // No decay: the window's counts are those of the rows inside it, which
    // a model fed only those rows holds.
    let rows: Vec<([f64; 3], usize)> = (0..40)
        .map(|i| {
            let f = |k: u64| ((i as u64 * 7919 + k * 104729) % 5) as f64;
            ([f(1), f(2), f(3)], (i * 3 % 7 % 2) as usize)
        })
        .collect();
    for lk in [
        Likelihood::Multinomial,
        Likelihood::Bernoulli,
        Likelihood::Complement,
    ] {
        let mut w = cfg(3, 2, Decay::Halflife(f64::INFINITY));
        w.window = Some(10.0);
        let mut windowed = model(w, nb(lk));
        for (i, (x, c)) in rows.iter().enumerate() {
            let s = windowed.step(x, &[Some(*c as f64)], 1.0, 1.0);
            // The rows of age under 10 at row i: rows i-9 .. i-1.
            let mut fresh = model(cfg(3, 2, Decay::Halflife(f64::INFINITY)), nb(lk));
            for (x, c) in &rows[i.saturating_sub(9)..i] {
                fresh.step(x, &[Some(*c as f64)], 1.0, 1.0);
            }
            let want = fresh.predict(x, 1.0);
            assert_eq!(s.n_eff, want.n_eff, "{lk:?} row {i}");
            for (g, e) in s.pred.iter().zip(&want.pred) {
                assert!(
                    (g.is_nan() && e.is_nan()) || (g - e).abs() <= 1e-12,
                    "{lk:?} row {i}: {:?} against {:?}",
                    s.pred,
                    want.pred
                );
            }
        }
    }
}

#[test]
fn the_state_round_trips_and_goes_on_to_the_bit() {
    let mut cat = nb(Likelihood::Categorical);
    cat.n_categories = vec![2, 4];
    for lk in [nb(Likelihood::Bernoulli), cat] {
        let mut m = model(cfg(2, 3, Decay::Halflife(5.0)), lk.clone());
        learn(
            &mut m,
            &[
                (&[1.0, 3.0], 0, 1.0),
                (&[0.0, 2.0], 2, 1.0),
                (&[1.0, 0.0], 1, 1.0),
            ],
        );
        let mut back = EwClass::restore(&m.state()).unwrap();
        assert_eq!(back, m);
        let (a, b) = (
            m.step(&[0.0, 1.0], &[Some(1.0)], 0.5, 1.0),
            back.step(&[0.0, 1.0], &[Some(1.0)], 0.5, 1.0),
        );
        assert_eq!(a.pred, b.pred, "{lk:?}");
        assert_eq!(m.likelihood(), lk.likelihood.name());
    }
}

#[test]
fn each_setting_is_refused_where_its_likelihood_does_not_read_it() {
    let refused = |c: EwClassCfg, opts: EwClassOpts, words: &str| {
        let e = EwClass::with_opts(c, opts).unwrap_err();
        assert!(e.contains(words), "{e}");
    };
    let with = |n: NaiveBayes| EwClassOpts {
        naive_bayes: Some(n),
        ..EwClassOpts::default()
    };
    let base = cfg(2, 2, Decay::Halflife(f64::INFINITY));
    let mut bad_alpha = nb(Likelihood::Multinomial);
    bad_alpha.alpha = 0.0;
    refused(
        base.clone(),
        with(bad_alpha),
        "alpha must be finite and above 0",
    );
    let mut stray = nb(Likelihood::Multinomial);
    stray.binarize = Some(0.0);
    refused(base.clone(), with(stray), "binarize applies only");
    let mut stray = nb(Likelihood::Bernoulli);
    stray.norm = true;
    refused(base.clone(), with(stray), "norm applies only");
    let mut cat = nb(Likelihood::Categorical);
    refused(
        base.clone(),
        with(cat.clone()),
        "one count of categories per feature",
    );
    cat.n_categories = vec![2, 0];
    refused(base.clone(), with(cat.clone()), "at least 1");
    cat.n_categories = vec![200_000, 2];
    refused(base.clone(), with(cat.clone()), "raise max_state_bytes");
    cat.max_state_bytes = Some(1 << 30);
    assert!(EwClass::with_opts(base.clone(), with(cat)).is_ok());
    let full = EwClassCfg {
        covariance: Covariance::Full,
        ..base.clone()
    };
    refused(full, with(nb(Likelihood::Multinomial)), "covariance_type");
    let ridge = EwClassCfg {
        precision_prior: 0.1,
        ..base.clone()
    };
    refused(ridge, with(nb(Likelihood::Multinomial)), "precision_prior");
    refused(
        base.clone(),
        EwClassOpts {
            var_smoothing: Some(1e-9),
            ..with(nb(Likelihood::Bernoulli))
        },
        "var_smoothing regularizes",
    );
    refused(
        base,
        EwClassOpts {
            priors: Some(vec![0.5, 0.5]),
            ..with(nb(Likelihood::Complement))
        },
        "reads no class prior",
    );
}

/// With a single feature, every complement log-weight is `ln(1) = 0` so
/// `lsum == 0`: `norm = true` must tie seen classes uniformly instead of
/// emitting `0 / 0 = NaN`, while `n_features >= 2` still normalizes by `lsum`.
#[test]
fn complement_norm_with_one_feature_is_finite_and_uniform() {
    let make = |n_features: usize, norm: bool| {
        let mut lk = nb(Likelihood::Complement);
        lk.norm = norm;
        EwClass::with_opts(
            cfg(n_features, 3, Decay::Halflife(f64::INFINITY)),
            EwClassOpts {
                naive_bayes: Some(lk),
                ..EwClassOpts::default()
            },
        )
        .unwrap()
    };
    let mut normed = make(1, true);
    let mut plain = make(1, false);
    for (x, y) in [(&[2.0][..], 0.0), (&[5.0][..], 1.0), (&[3.0][..], 2.0)] {
        let a = normed.step(x, &[Some(y)], 1.0, 1.0);
        let b = plain.step(x, &[Some(y)], 1.0, 1.0);
        assert_eq!(a.withheld, b.withheld);
        for (pa, pb) in a.pred.iter().zip(&b.pred) {
            assert!(
                (pa.is_nan() && pb.is_nan()) || (*pa - *pb).abs() < 1e-15,
                "a={:?} b={:?}",
                a.pred,
                b.pred
            );
        }
    }
    let out = normed.predict(&[4.0], 1.0);
    assert_eq!(out.withheld, crate::Reason::None);
    assert!(out.pred.iter().all(|v| v.is_finite()), "{:?}", out.pred);
    for &p in &out.pred[1..] {
        assert!((p - 1.0 / 3.0).abs() < 1e-15, "{:?}", out.pred);
    }

    // With two features `lsum != 0`, so `norm = true` differs from `norm = false`.
    let mut n2 = make(2, true);
    let mut p2 = make(2, false);
    for (x, y) in [
        (&[10.0, 1.0][..], 0.0),
        (&[1.0, 10.0][..], 1.0),
        (&[5.0, 5.0][..], 2.0),
    ] {
        n2.step(x, &[Some(y)], 1.0, 1.0);
        p2.step(x, &[Some(y)], 1.0, 1.0);
    }
    let sn = n2.predict(&[8.0, 1.0], 1.0);
    let sp = p2.predict(&[8.0, 1.0], 1.0);
    assert!(sn.pred.iter().all(|v| v.is_finite()));
    assert!((sn.pred[1] - sp.pred[1]).abs() > 1e-3, "{sn:?} vs {sp:?}");
}
