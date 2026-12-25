//! `ar`'s definiteness check against Cholesky pivots set by construction, the
//! order and variances of `select` against least squares (`crate::oracle`),
//! and what the model says of itself: why a row is null, its read without
//! learning, its window's cut and its saved ring.

use super::*;
use crate::{Stamp, oracle};

fn cfg(lags: Vec<usize>, n_features: usize) -> ArCfg {
    ArCfg {
        n_targets: 1,
        n_features,
        lags,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 0.0,
        min_weight: 0.0,
        max_state_bytes: None,
        select: None,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        spacing: None,
    }
}

struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `definite` of the system whose regressors' block has the moments `a`
/// (row-major `n × n`), behind `off` other columns, centred with an
/// intercept and raw (mean 0 unless given) without one.
fn definite(a: &[f64], n: usize, off: usize, intercept: bool, means: &[f64], ridge: f64) -> bool {
    let k = off + n;
    let mut c = vec![0.0; k * k];
    let mut m = vec![0.0; k];
    for i in 0..off {
        c[i * k + i] = 1.0;
    }
    for i in 0..n {
        m[off + i] = means[i];
        for j in 0..n {
            let raw_part = if intercept { 0.0 } else { means[i] * means[j] };
            c[(off + i) * k + off + j] = a[i * n + j] - raw_part;
        }
    }
    let cov = crate::EwCov::at_moments(k, 10.0, &m, &c);
    let sys = FitSystem {
        cov: &cov,
        cross_c: &[],
        mj: &[],
        my: 0.0,
        wj: 10.0,
        tm: None,
    };
    Ar::definite(&sys, intercept, n, ridge, &mut Vec::new())
}

/// `L Lᵀ` for a lower-triangular `L` of random entries whose pivot at `at`
/// leaves a share `share` of that column's diagonal unexplained; the other
/// pivots leave most of theirs.
fn with_share(n: usize, at: usize, share: f64, scale: f64, seed: u64) -> Vec<f64> {
    let mut d = Draws(seed);
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..i {
            l[i * n + j] = 2.0 * d.uniform() - 1.0;
        }
        let explained: f64 = (0..i).map(|j| l[i * n + j].powi(2)).sum();
        l[i * n + i] = if i == at {
            (share / (1.0 - share) * explained).sqrt()
        } else {
            1.0 + d.uniform()
        };
    }
    (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            scale * (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>()
        })
        .collect()
}

/// The system is definite where every pivot keeps more than `1e-10` of its
/// column's diagonal: a share of `1e-8` does and one of `1e-12` does not,
/// whichever column, centred or raw, at any scale.
#[test]
fn a_pivot_under_a_ten_billionth_of_its_column_is_not_definite() {
    let n = 5;
    let none = vec![0.0; n];
    let some: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64 - 2.0)).collect();
    for at in 1..n {
        for seed in 0..4 {
            for (share, want) in [(1e-8, true), (1e-12, false)] {
                for scale in [1.0, 1e6] {
                    let a = with_share(n, at, share, scale, 100 + seed);
                    for (intercept, means) in [(true, &none), (false, &none), (false, &some)] {
                        let got = definite(&a, n, 2, intercept, means, 0.0);
                        assert_eq!(got, want, "at {at} share {share} {scale} {intercept}");
                    }
                }
            }
        }
    }
}

/// A ridge on the diagonal makes a collinear system definite.
#[test]
fn a_ridge_makes_a_collinear_system_definite() {
    let n = 3;
    let a = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0];
    for intercept in [true, false] {
        assert!(!definite(&a, n, 1, intercept, &[0.0; 3], 0.0));
        assert!(definite(&a, n, 1, intercept, &[0.0; 3], 0.5));
    }
}

/// At a pivot of exactly `1e-10` of its column the system is not definite:
/// `1 · 5 = (1e-10)(5e10)`, both exact.
#[test]
fn a_pivot_of_exactly_the_share_is_not_definite() {
    let v: f64 = 223606.79773879863;
    let d = 5e10;
    assert_eq!(d - v * v, Ar::DEFINITE * d);
    for intercept in [true, false] {
        let a = [1.0, v, v, d];
        assert!(
            !definite(&a, 2, 0, intercept, &[0.0; 2], 0.0),
            "{intercept}"
        );
        let a = [1.0, v, v, d * (1.0 + 1e-9)];
        assert!(definite(&a, 2, 0, intercept, &[0.0; 2], 0.0), "{intercept}");
    }
}

/// Lags must be given, at least 1 and increasing.
#[test]
fn lags_that_are_empty_zero_or_out_of_order_are_refused() {
    assert!(check_lags(&[1, 2, 5], None).is_ok());
    for bad in [&[][..], &[0], &[2, 1], &[1, 1]] {
        assert!(check_lags(bad, None).is_err(), "{bad:?}");
    }
}

/// An AR(2) with two exogenous features.
fn series(n: usize, seed: u64) -> (Vec<[f64; 2]>, Vec<f64>) {
    let mut d = Draws(seed);
    let (mut y1, mut y2) = (0.0, 0.0);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let x = [d.normal(), 2.0 + d.normal()];
        let y = 1.0 + 0.4 * y1 - 0.2 * y2 + 0.5 * x[0] - 0.3 * x[1] + d.normal();
        (y2, y1) = (y1, y);
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

/// The least squares fit of order `q` on the rows past the first `depth`:
/// its residual sum of squares, and the centred second moments and means of
/// its regressors (features, then lags `1..=q`).
fn order_fit(
    xs: &[[f64; 2]],
    ys: &[f64],
    depth: usize,
    q: usize,
) -> (f64, usize, Vec<f64>, Vec<f64>) {
    let rows: Vec<(Vec<f64>, f64)> = (depth..ys.len())
        .map(|t| {
            let mut z = xs[t].to_vec();
            z.extend((1..=q).map(|l| ys[t - l]));
            (z, ys[t])
        })
        .collect();
    let n = rows.len() as f64;
    let m = 2 + q;
    let mean: Vec<f64> = (0..m)
        .map(|i| rows.iter().map(|r| r.0[i]).sum::<f64>() / n)
        .collect();
    let my = rows.iter().map(|r| r.1).sum::<f64>() / n;
    let mut s = vec![0.0; m * m];
    let mut c = vec![0.0; m];
    for (z, y) in &rows {
        for i in 0..m {
            c[i] += (z[i] - mean[i]) * (y - my) / n;
            for j in 0..m {
                s[i * m + j] += (z[i] - mean[i]) * (z[j] - mean[j]) / n;
            }
        }
    }
    let beta = oracle::solve(&s, &c);
    let rss = rows
        .iter()
        .map(|(z, y)| {
            let fit: f64 = (0..m).map(|i| beta[i] * (z[i] - mean[i])).sum();
            (y - my - fit).powi(2)
        })
        .sum();
    (rss, rows.len(), s, mean)
}

/// `select` by AICc takes the order of least `n ln RSS + 2K n/(n − K − 1)`,
/// `K` one more than the order's mean parameters, and the variances of that
/// order's coefficients are the classical ones over the noise: `(S⁻¹)_ii/n`
/// and `(1 + m'S⁻¹m)/n` for the intercept, NaN past the order.
#[test]
fn aicc_takes_its_least_order_with_that_orders_variances() {
    let depth = 4;
    let mut orders = std::collections::BTreeSet::new();
    for seed in 0..40 {
        let len = 16 + (seed % 7) as usize * 4;
        let (xs, ys) = series(len, seed);
        let mut c = cfg((1..=depth).collect(), 2);
        c.select = Some(ArSelect::Aicc);
        let mut m = Ar::new(c).unwrap();
        for (x, y) in xs.iter().zip(&ys) {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        let mut best = (f64::INFINITY, 0);
        for q in 0..=depth {
            let (rss, n, _, _) = order_fit(&xs, &ys, depth, q);
            let (n, k) = (n as f64, (q + 3) as f64);
            let denom = n - k - 2.0;
            if n - k < 1.0 || denom <= 0.0 {
                continue;
            }
            let value = n * rss.ln() + 2.0 * (k + 1.0) * n / denom;
            if value < best.0 {
                best = (value, q);
            }
        }
        let q = best.1;
        assert_eq!(m.orders[0], Some(q), "seed {seed}, {len} rows");
        orders.insert(q);
        let Some(crate::CoefVariance::PerNoise(got)) = m.coef_variance() else {
            panic!("no variances");
        };
        let (_, n, s, mean) = order_fit(&xs, &ys, depth, q);
        let inv = oracle::inverse(&s);
        let m_ = 2 + q;
        let n = n as f64;
        let quad: f64 = (0..m_)
            .map(|i| {
                (0..m_)
                    .map(|j| mean[i] * inv[i * m_ + j] * mean[j])
                    .sum::<f64>()
            })
            .sum();
        let close = |a: f64, b: f64| {
            assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} {b}, seed {seed}");
        };
        // The layout is the intercept, the lags, then the features.
        close(got[0][0], (1.0 + quad) / n);
        for lag in 0..depth {
            if lag < q {
                let i = 2 + lag;
                close(got[0][1 + lag], inv[i * m_ + i] / n);
            } else {
                assert!(got[0][1 + lag].is_nan(), "past the order");
            }
        }
        for f in 0..2 {
            close(got[0][1 + depth + f], inv[f * m_ + f] / n);
        }
    }
    assert!(orders.len() >= 3, "{orders:?}");
}

/// A block that is not positive definite, or one of no weight, has no
/// variances.
#[test]
fn an_indefinite_block_has_no_variances() {
    let c = cfg(vec![1], 0);
    let system = |v: f64| {
        let cov = crate::EwCov::at_moments(2, 10.0, &[0.0; 2], &[v, 0.0, 0.0, 1.0]);
        (cov, v)
    };
    for (v, ok) in [(2.0, true), (-1.0, false), (0.0, false), (f64::NAN, false)] {
        let (cov, _) = system(v);
        let sys = FitSystem {
            cov: &cov,
            cross_c: &[],
            mj: &[],
            my: 0.0,
            wj: 10.0,
            tm: None,
        };
        // The regressor is the block's column 1; put `v` there.
        let flipped = crate::EwCov::at_moments(2, 10.0, &[0.0; 2], &[1.0, 0.0, 0.0, v]);
        let sys = FitSystem {
            cov: &flipped,
            ..sys
        };
        assert_eq!(Ar::chosen_variance(&sys, &c, 1, 10.0).is_some(), ok, "{v}");
        if ok {
            assert!(Ar::chosen_variance(&sys, &c, 1, 0.0).is_none());
        }
    }
}

/// A row is null while the lags are not in hand, then while the rows do not
/// identify the fit, then for no reason of the model's own.
#[test]
fn the_models_wait_is_its_lags_then_identification() {
    let mut m = Ar::new(cfg(vec![1, 2], 0)).unwrap();
    assert!(m.filling() && !m.not_identified());
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    let mut pred = Step {
        pred: vec![f64::NAN],
        n_eff: 0.0,
        extra: None,
        withheld: crate::Reason::None,
        target_n_eff: Vec::new(),
        target_kish: Vec::new(),
    };
    m.name_nulls(&mut pred);
    assert_eq!(pred.withheld, crate::Reason::WarmRows);
    // Full lags on a constant series: no spread, so not identified.
    for _ in 0..6 {
        m.step(&[], &[Some(1.0)], 1.0, 1.0);
    }
    assert!(!m.filling() && m.not_identified());
    assert_eq!(m.own_reason(), crate::Reason::NotIdentified);

    let mut d = Draws(5);
    for _ in 0..30 {
        m.step(&[], &[Some(d.normal())], 1.0, 1.0);
    }
    assert!(!m.filling() && !m.not_identified());
    assert_eq!(m.own_reason(), crate::Reason::None);
}

/// Two features equal on every row leave the fit unidentified: neither the
/// step nor a read without learning predicts.
#[test]
fn an_unidentified_fit_is_not_read() {
    let mut m = Ar::new(cfg(vec![1], 2)).unwrap();
    let mut d = Draws(6);
    for _ in 0..30 {
        let v = d.normal();
        let step = m.step(&[v, v], &[Some(d.normal())], 1.0, 1.0);
        assert!(step.pred[0].is_nan());
    }
    assert!(!m.filling() && m.not_identified());
    assert!(m.predict(&[1.0, 1.0], 1.0).pred[0].is_nan());
}

/// A read without learning is the prediction the next row's step makes.
#[test]
fn a_read_is_the_prediction_the_step_makes() {
    for select in [None, Some(ArSelect::Bic)] {
        let mut c = cfg(vec![1, 2], 2);
        c.select = select;
        let mut m = Ar::new(c).unwrap();
        let (xs, ys) = series(40, 3);
        let mut predicted = 0;
        for (x, y) in xs.iter().zip(&ys) {
            let read = m.predict(x, 1.0).pred[0];
            let step = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert!(
                read == step || (read.is_nan() && step.is_nan()),
                "{read} {step}"
            );
            predicted += usize::from(step.is_finite());
        }
        assert!(predicted > 20);
    }
}

/// The inflation's form goes to every target's fit.
#[test]
fn the_inflation_form_reaches_every_fit() {
    let mut c = cfg(vec![1], 0);
    c.n_targets = 2;
    let mut m = Ar::new(c).unwrap();
    let mut want = m.fits.clone();
    for fit in &mut want {
        fit.set_inflation_form(crate::InflationForm::Bound);
    }
    assert_ne!(m.fits, want);
    m.set_inflation_form(crate::InflationForm::Bound);
    assert_eq!(m.fits, want);
}

/// A window's read key holds at any stamp that reads the same window, and at
/// no other.
#[test]
fn a_windows_read_key_holds_where_it_was_read() {
    let mut c = cfg(vec![1], 0);
    c.window = Some(8.0);
    c.max_rows_between_snapshots = Some(1);
    let mut m = Ar::new(c).unwrap();
    let mut d = Draws(9);
    for t in 1..=12 {
        m.stamp_next(Stamp::from(f64::from(t)));
        m.step(&[], &[Some(d.normal())], 1.0, 1.0);
    }
    // A stamp that moves nothing, one that drops the oldest rows and one past
    // the window.
    let [near, moved, past] = [12.5, 13.0, 20.0].map(Stamp::from);
    let unmoved = m.read_key_at(Stamp::from(12.0)).expect("a read");
    assert!(m.read_key_holds(near, &unmoved));
    assert!(!m.read_key_holds(moved, &unmoved));
    let key = m.read_key_at(moved).expect("moves");
    assert!(m.read_key_holds(moved, &key));
    assert!(!m.read_key_holds(near, &key));
    assert!(!m.read_key_holds(past, &key));
}

/// A restored ring is reserved to its lags and no more.
#[test]
fn a_restored_ring_is_sized_to_its_lags() {
    let mut m = Ar::new(cfg(vec![1, 100], 0)).unwrap();
    for t in 0..60 {
        m.step(&[], &[Some(f64::from(t % 7))], 1.0, 1.0);
    }
    let back = Ar::restore(&m.state()).unwrap();
    assert_eq!(back.rings[0].len(), 60);
    let capacity = back.rings[0].capacity();
    assert!((100..128).contains(&capacity), "{capacity}");
}

/// After a break empties the lags, a fit that is defined is not read: the
/// lags are not in hand, though the features are.
#[test]
fn a_defined_fit_without_its_lags_is_not_read() {
    let mut m = Ar::new(cfg(vec![1, 2], 2)).unwrap();
    let (xs, ys) = series(40, 3);
    for (x, y) in xs.iter().zip(&ys) {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(!m.not_identified() && m.predict(&xs[0], 1.0).pred[0].is_finite());
    m.clear_lags();
    assert!(m.filling());
    assert!(m.predict(&xs[0], 1.0).pred[0].is_nan());
}
