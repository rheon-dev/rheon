//! `tied`'s shared covariance at wide separations: a factor that fails is
//! named (`ill_conditioned`) and the model starts again.

use super::*;
use crate::OnlineModel;
use crate::ewcov::row_at;

/// Two components of unit, uncorrelated noise in two dimensions, at the
/// origin and at `(sep, sep)`, 40 and 60 percent of the rows.
fn far_pair(n: usize, sep: f64, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = SplitMix64::new(seed);
    let mut normal = || {
        let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    (0..n)
        .map(|t| {
            let at = if (t * 7919 % 100) >= 40 { sep } else { 0.0 };
            [at + normal(), at + normal()]
        })
        .collect()
}

/// Each row stepped as a stream steps it: the reason it reports, and
/// whether the model had started before it.
fn run(g: &mut Gmm, rows: &[[f64; 2]], weight: f64) -> Vec<(crate::Reason, bool, bool)> {
    rows.iter()
        .map(|x| {
            let started = g.started();
            let s = g.step(x, &[], 1.0, weight);
            (s.withheld, started, s.pred[0].is_nan())
        })
        .collect()
}

/// The tied mixture's shared covariance made not positive definite, past
/// `reg_covar`: no row can be scored against it.
fn break_shared_factor(g: &mut Gmm) {
    let k = g.cfg.n_features;
    let Some(Comps::Tied { pooled, .. }) = g.comps.as_mut() else {
        panic!("a started tied mixture")
    };
    pooled.iter_mut().for_each(|v| *v = 0.0);
    (0..k).for_each(|i| pooled[row_at(i) + i] = -1.0);
}

/// Both sides: a shared factor that holds scores every row from the start
/// with no reason; one that fails names `ill_conditioned` on the row, goes
/// back to the start on a row of weight, and is withheld for its warm-up
/// from there, then starts and scores again.
#[test]
fn a_shared_factor_that_fails_names_its_reason_and_starts_again() {
    let rows = far_pair(3000, 8.0, 1);
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
    let steps = run(&mut g, &rows[..1500], 1.0);
    let at = steps.iter().position(|s| s.1).expect("starts");
    assert!(
        steps[at..]
            .iter()
            .all(|s| s.0 == crate::Reason::None && !s.2),
        "every row after the start scored"
    );
    // A row of weight 0 against a broken factor is named and learns
    // nothing: the components stay (hard rule 9).
    break_shared_factor(&mut g);
    let n = g.n_eff();
    let zero = run(&mut g, &rows[1500..1501], 0.0);
    assert_eq!(zero[0].0, crate::Reason::IllConditioned);
    assert!(zero[0].2 && g.started() && g.n_eff() == n);
    // `predict` names it too.
    let p = g.predict(&rows[1501], 1.0);
    assert_eq!(p.withheld, crate::Reason::IllConditioned);
    assert!(p.pred[0].is_nan());
    // A row of weight goes back to the start, the first of a new buffer.
    let next = run(&mut g, &rows[1501..1502], 1.0);
    assert_eq!(next[0].0, crate::Reason::IllConditioned);
    assert!(!g.started() && g.n_eff() == 1.0 && g.buffer_bytes() > 0);
    let after = run(&mut g, &rows[1502..], 1.0);
    let again = after.iter().position(|s| s.1).expect("starts again");
    assert!(
        after[..again]
            .iter()
            .all(|s| s.2 && s.0 != crate::Reason::None && s.0 != crate::Reason::IllConditioned),
        "the warm-up names its own reasons"
    );
    assert!(
        after[again..]
            .iter()
            .all(|s| s.0 == crate::Reason::None && !s.2)
    );
}

/// Every null a tied mixture writes names its reason, at every separation:
/// past about `1e7` noise scales the shared covariance read as the total
/// less the between-component spread cancelled, and every row from there
/// was null with no reason, for good (review 2026-12-05, THY-23). The
/// pooled form cancels nothing, so no row after the start is withheld.
#[test]
fn every_null_names_its_reason_at_every_separation() {
    for sep in [10.0, 1e4, 1e7, 1e8, 3e9] {
        let rows = far_pair(4000, sep, 7);
        let mut g = Gmm::new(GmmCfg {
            reg_covar: GmmRegCovar::Absolute(1e-6),
            ..GmmCfg::new(2, 2, GmmCovariance::Tied)
        })
        .unwrap();
        let steps = run(&mut g, &rows, 1.0);
        assert!(steps.iter().any(|s| s.1), "sep {sep}: starts");
        let silent = steps
            .iter()
            .filter(|s| s.2 && s.0 == crate::Reason::None)
            .count();
        assert_eq!(silent, 0, "sep {sep}: {silent} nulls with no reason");
        let at = steps.iter().position(|s| s.1).unwrap();
        assert!(
            steps[at..].iter().all(|s| !s.2),
            "sep {sep}: a row after the start withheld"
        );
    }
}

/// The pooled covariance against the definition at hard responsibilities:
/// at these separations every row's responsibility is 0 or 1 to the
/// double, so the M-step's tied covariance is the pooled within-component
/// scatter over the rows, `Σ_c Σ_{i ∈ c} (x_i − x̄_c)(x_i − x̄_c)ᵀ / N`, each
/// component's co-moment computed exactly (`crate::oracle::centred_comoment`,
/// no mean formed). Online EM with no decay is that sum row by row, so it
/// agrees to rounding and the input's resolution at every separation; the
/// total less the between spread kept `(sep / σ)² ε` of it (`2e-8` at
/// `1e4`), and nothing past `1e7`. The read's
/// log-density is the oracle's Gaussian density (an eigendecomposition, no
/// Cholesky) at the pooled covariance.
#[test]
fn the_pooled_covariance_is_the_within_scatter_at_every_separation() {
    for sep in [10.0, 1e4, 1e8, 1e12] {
        let rows = far_pair(4000, sep, 3);
        let mut g = Gmm::new(GmmCfg {
            reg_covar: GmmRegCovar::Absolute(1e-6),
            ..GmmCfg::new(2, 2, GmmCovariance::Tied)
        })
        .unwrap();
        let steps = run(&mut g, &rows, 1.0);
        let at = steps.iter().position(|s| s.1).expect("starts");
        assert!(
            steps[at..]
                .iter()
                .all(|s| s.0 == crate::Reason::None && !s.2),
            "sep {sep}: every row after the start scored"
        );
        let n = rows.len() as f64;
        let mut want = [0.0; 4];
        for far in [false, true] {
            let class: Vec<&[f64; 2]> = rows.iter().filter(|r| (r[0] > sep / 2.0) == far).collect();
            let m = class.len() as f64;
            let col = |i: usize| class.iter().map(|r| r[i]).collect::<Vec<f64>>();
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                want[a * 2 + b] += crate::oracle::centred_comoment(&col(a), &col(b)) / m;
            }
        }
        want.iter_mut().for_each(|v| *v /= n);
        let p = g.parameters().unwrap();
        let floor = g.reg_floor().unwrap();
        let got = [
            p.covs[0] - floor[0],
            p.covs[1],
            p.covs[2],
            p.covs[3] - floor[1],
        ];
        let err = got
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        // The start's means are doubles, a rounding of the level `ε sep`
        // off its rows' mean, and the rows after it are read about that
        // double: a first-order error of the input's resolution, about
        // `2.5e-3 ε sep` here (measured at `1e8` and `1e12`), which the
        // pooled step carries and does not grow.
        let tol = 1e-13 + 0.05 * f64::EPSILON * sep;
        assert!(err < tol, "sep {sep}: {got:?} against {want:?}, {err:e}");
        // The read: the mixture's density at the pooled covariance, the
        // nearer component taking the row whole.
        let x = [sep + 0.3, sep - 0.2];
        let r = g.read(&x).unwrap();
        let j = r.cluster;
        // The deviation from the mean as the model keeps it, a pair: the
        // double alone is `ε sep` off at the level.
        let Some(Comps::Tied { comps, .. }) = g.comps.as_ref() else {
            panic!("tied")
        };
        let delta = [comps[j].deviation(0, x[0]), comps[j].deviation(1, x[1])];
        let want_ld = p.weights[j].ln() + crate::oracle::gaussian_log_density(&p.covs, &delta);
        assert!(
            (r.log_density - want_ld).abs() < 1e-9,
            "sep {sep}: {} against {want_ld}",
            r.log_density
        );
    }
}

/// The pooled step is the components' own steps summed: beside the model,
/// one `EwCov` a component, each entered at the start with the shared
/// covariance and fed the row at the model's weight `w r_j`, gives
/// `Σ_j W_j C_j / Σ_j W_j` equal to `C_W` to rounding, on overlapping
/// components (responsibilities between 0 and 1), under a decay, at
/// uneven weights. A row of weight 0 moves no covariance.
#[test]
fn the_pooled_step_is_the_components_steps_summed() {
    for (sep, lam) in [(2.5, 0.999), (6.0, 1.0)] {
        let rows = far_pair(3000, sep, 5);
        let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
        let mut each: Vec<EwCov> = Vec::new();
        let mut soft = 0;
        for (t, x) in rows.iter().enumerate() {
            let w = [0.5, 1.0, 2.0][t % 3];
            if g.started() {
                if each.is_empty() {
                    let p = g.moments().unwrap();
                    let Some(Comps::Tied { comps, .. }) = g.comps.as_ref() else {
                        panic!("tied")
                    };
                    each = comps
                        .iter()
                        .map(|e| EwCov::at_moments(2, e.n_eff(), e.means(), &p.covs))
                        .collect();
                }
                let r = g.read(x).expect("scored");
                soft += usize::from(r.resp.iter().all(|&p| p > 1e-6));
                for (j, e) in each.iter_mut().enumerate() {
                    e.update(x, lam, w * r.resp[j]);
                }
            }
            g.learn(x, w, lam);
        }
        assert!(sep > 3.0 || soft > 100, "sep {sep}: {soft} rows shared");
        let total: f64 = each.iter().map(EwCov::n_eff).sum();
        let want: Vec<f64> = (0..4)
            .map(|i| {
                crate::oracle::sum(each.iter().map(|e| e.n_eff() * e.cov(i / 2, i % 2))) / total
            })
            .collect();
        let got = g.moments().unwrap().covs;
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() < 1e-12 * want[0],
                "sep {sep}: {got:?} against {want:?}"
            );
        }
        let before = g.moments().unwrap();
        g.learn(&[100.0, -50.0], 0.0, 0.999);
        assert_eq!(before.covs, g.moments().unwrap().covs, "sep {sep}");
    }
}

/// Schema 72's loader: a tied state that kept every row's moments loads
/// with `C_W` the covariance 72 read from them, the total less the
/// components' spread about the total mean, to the bit, and writes no
/// total again; a total in a state of a later schema is damage.
#[test]
fn a_schema_72_total_loads_as_the_covariance_72_read() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
    for x in far_pair(2000, 6.0, 2) {
        g.learn(&x, 1.0, 0.999);
    }
    let now = g.moments().unwrap();
    // 72's start wrote the total as the shared covariance plus the
    // components' spread about their weighted mean.
    let w: f64 = now.mass.iter().sum();
    let m: Vec<f64> = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| now.mass[j] * now.means[j * 2 + i])
                .sum::<f64>()
                / w
        })
        .collect();
    let mut c = now.covs.clone();
    for j in 0..2 {
        let mu = &now.means[j * 2..j * 2 + 2];
        for a in 0..2 {
            for b in 0..2 {
                c[a * 2 + b] += now.weights[j] * (mu[a] - m[a]) * (mu[b] - m[b]);
            }
        }
    }
    let mut old = g.clone();
    let Some(Comps::Tied { pooled, total, .. }) = old.comps.as_mut() else {
        panic!("tied")
    };
    pooled.clear();
    *total = Some(Box::new(EwCov::at_moments(2, w, &m, &c).without_runs()));
    // 72's read of it.
    let mut read72 = c.clone();
    for j in 0..2 {
        let mu = &now.means[j * 2..j * 2 + 2];
        for a in 0..2 {
            for b in a..2 {
                let v = read72[a * 2 + b] - now.weights[j] * (mu[a] - m[a]) * (mu[b] - m[b]);
                read72[a * 2 + b] = v;
                read72[b * 2 + a] = v;
            }
        }
    }
    let at = |v: u32| State {
        schema_version: v,
        model: ModelState::Gmm(Box::new(old.clone())),
    };
    let back = Gmm::restore(&at(72)).unwrap();
    assert_eq!(back.moments().unwrap().covs, read72);
    for (a, b) in read72.iter().zip(&now.covs) {
        assert!((a - b).abs() < 1e-12, "{read72:?} against {:?}", now.covs);
    }
    let Some(Comps::Tied { total, .. }) = back.comps.as_ref() else {
        panic!("tied")
    };
    assert!(total.is_none());
    let bytes = rmp_serde::to_vec_named(&back).unwrap();
    let again: Gmm = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(rmp_serde::to_vec_named(&again).unwrap(), bytes);
    assert!(Gmm::restore(&at(crate::SCHEMA_VERSION)).is_err());
}

/// A tied state that holds both forms, or a total of another shape, is left
/// as it is for the shape check to refuse: the conversion reads a total
/// only where it is the one form and of the model's width.
#[test]
fn a_total_beside_the_shared_covariance_or_of_another_width_is_not_read() {
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
    for x in far_pair(500, 6.0, 5) {
        g.learn(&x, 1.0, 1.0);
    }
    let good =
        || Box::new(EwCov::at_moments(2, 10.0, &[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]).without_runs());
    // Both forms: `C_W` and a total of the right width.
    let mut both = g.clone();
    let Some(Comps::Tied { pooled, total, .. }) = both.comps.as_mut() else {
        panic!("tied")
    };
    assert!(!pooled.is_empty());
    *total = Some(good());
    let before = both.clone();
    both.pool_total();
    assert_eq!(both, before);
    assert!(Gmm::restore(&State::new(ModelState::Gmm(Box::new(both)))).is_err());
    // One form, of another width: the total of three features, not two.
    let mut wide = g.clone();
    let Some(Comps::Tied { pooled, total, .. }) = wide.comps.as_mut() else {
        panic!("tied")
    };
    pooled.clear();
    *total = Some(Box::new(EwCov::new(3)));
    let before = wide.clone();
    wide.pool_total();
    assert_eq!(wide, before);
    // The one form, of the right width, is read.
    let mut one = g.clone();
    let Some(Comps::Tied { pooled, total, .. }) = one.comps.as_mut() else {
        panic!("tied")
    };
    pooled.clear();
    *total = Some(good());
    one.pool_total();
    let Some(Comps::Tied { pooled, total, .. }) = one.comps.as_ref() else {
        panic!("tied")
    };
    assert_eq!(pooled.len(), 3);
    assert!(total.is_none());
    // Components with no weight between them take none of the spread: the
    // shared covariance is the total's, not a NaN.
    let mut none = g.clone();
    let Some(Comps::Tied {
        comps,
        pooled,
        total,
        ..
    }) = none.comps.as_mut()
    else {
        panic!("tied")
    };
    *comps = vec![EwCovDiag::of(&EwCov::new(2)); 2];
    pooled.clear();
    *total = Some(good());
    none.pool_total();
    let Some(Comps::Tied { pooled, .. }) = none.comps.as_ref() else {
        panic!("tied")
    };
    assert_eq!(pooled, &[1.0, 0.0, 1.0]);
}
