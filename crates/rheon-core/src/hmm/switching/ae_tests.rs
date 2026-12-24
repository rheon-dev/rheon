//! The regression state's restore checks, and its working space, which is no
//! state.

use super::*;

/// A state of two regimes over two terms with a lag, learning both, holding
/// one value in every place a restore checks.
fn good() -> Switching {
    let (k, m) = (2, 2);
    let d = SwitchingCfg::stat_len(m);
    Switching {
        coef: vec![0.5; k * m],
        var: vec![1.0; k],
        centre: vec![-0.5; k * m],
        psi: vec![2.0; k],
        rho_e: vec![-1.0; k * k * d],
        rho_t: vec![0.0; k * k * k],
        lags: vec![Some(1.0)],
        y0: Some(-3.0),
        work: SwWork::default(),
    }
}

fn valid(s: &Switching) -> bool {
    s.is_valid(2, 2, 1, true, true)
}

#[test]
fn a_regression_state_no_stream_writes_is_refused() {
    assert!(valid(&good()));
    let changes: [(&str, fn(&mut Switching)); 22] = [
        ("coefficients' length", |s| s.coef.push(0.0)),
        ("centre's length", |s| s.centre.push(0.0)),
        ("variances' length", |s| s.var.push(1.0)),
        ("priors' length", |s| s.psi.push(1.0)),
        ("emission statistics' length", |s| s.rho_e.push(0.0)),
        ("transition statistics' length", |s| s.rho_t.push(0.0)),
        ("more lags than the order", |s| s.lags.push(None)),
        ("a lag not finite", |s| s.lags[0] = Some(f64::NAN)),
        ("a coefficient not finite", |s| s.coef[1] = f64::INFINITY),
        ("a centre not finite", |s| s.centre[1] = f64::NAN),
        ("a variance of 0", |s| s.var[1] = 0.0),
        ("a variance below 0", |s| s.var[1] = -1.0),
        ("a variance not finite", |s| s.var[1] = f64::INFINITY),
        ("a prior of 0", |s| s.psi[1] = 0.0),
        ("a prior below 0", |s| s.psi[1] = -1.0),
        ("a prior not finite", |s| s.psi[1] = f64::NAN),
        ("a statistic not finite", |s| s.rho_e[3] = f64::NAN),
        ("a count not finite", |s| s.rho_t[3] = f64::INFINITY),
        ("a count below 0", |s| s.rho_t[3] = -1.0),
        ("a shift not finite", |s| s.y0 = Some(f64::INFINITY)),
        ("a shift of NaN", |s| s.y0 = Some(f64::NAN)),
        ("one lag of two not finite", |s| {
            s.lags = vec![Some(f64::INFINITY)]
        }),
    ];
    for (what, change) in changes {
        let mut s = good();
        change(&mut s);
        assert!(!valid(&s), "{what}");
    }
    // A missing lag, fewer lags than the order, and no shift are states a
    // stream writes; a learner that keeps no statistics holds none.
    let mut s = good();
    s.lags = vec![None];
    assert!(valid(&s));
    s.lags.clear();
    s.y0 = None;
    assert!(valid(&s));
    s.rho_e.clear();
    s.rho_t.clear();
    assert!(s.is_valid(2, 2, 1, false, false));
    assert!(!s.is_valid(2, 2, 1, true, false));
    assert!(!s.is_valid(2, 2, 1, false, true));
}

#[test]
fn the_working_space_is_shown_by_its_name_alone() {
    assert_eq!(format!("{:?}", SwWork::default()), "SwWork");
}

/// The factor `L` of a positive definite matrix gives it back as `L Lᵀ`; a
/// pivot of 0, below 0 or past the doubles gives none.
#[test]
fn a_factor_needs_every_pivot_above_0() {
    let n = 3;
    let a = [4.0, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0];
    let mut l = a;
    assert!(cholesky(&mut l, n));
    for i in 0..n {
        for j in 0..=i {
            let v: f64 = (0..=j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            assert!((v - a[i * n + j]).abs() < 1e-12, "{i} {j}: {v}");
        }
    }
    for bad in [
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [f64::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ] {
        let mut l = bad;
        assert!(!cholesky(&mut l, n), "{bad:?}");
    }
}

/// One regime's statistic of the rows `(z, y, w)`, `y` less the shift.
fn stat(rows: &[(Vec<f64>, f64, f64)], y0: f64) -> Vec<f64> {
    let m = rows[0].0.len();
    let mut out = vec![0.0; SwitchingCfg::stat_len(m)];
    for (z, y, w) in rows {
        let yt = y - y0;
        let mut at = 0;
        for i in 0..m {
            for j in 0..=i {
                out[at] += w * z[i] * z[j];
                at += 1;
            }
        }
        for i in 0..m {
            out[at + i] += w * z[i] * yt;
        }
        out[at + m] += w * yt * yt;
        out[at + m + 1] += w;
    }
    out
}

/// The M-step is the weighted least squares of every regime at once, ridged
/// toward the prior's centre: each term that does not switch is one column
/// for all regimes, and a regime's rows weigh `1 / σ²` where the variances
/// switch and some term is shared. Each variance is `(rss + p₀ ψ) / (n + p₀)`,
/// one pooled where it does not switch.
#[test]
fn the_m_step_is_the_joint_ridge_regression() {
    let (k, m, lam, ridge, p0, y0) = (3, 3, 0.7, 0.4, 2.0, 1.5);
    let rows: Vec<Vec<(Vec<f64>, f64, f64)>> = (0..k)
        .map(|l| {
            (0..9)
                .map(|i| {
                    let x = ((i * 3 + l) % 7) as f64 / 3.0 - 1.0;
                    let lag = ((i * 5 + 2 * l) % 11) as f64 / 4.0 - 1.0;
                    let y = 1.0 + l as f64 + (0.5 + l as f64) * x - 0.3 * lag
                        + ((i * i) % 5) as f64 / 10.0;
                    (vec![1.0, x, lag], y, 1.0 + (i % 3) as f64 / 2.0)
                })
                .collect()
        })
        .collect();
    let centre: Vec<f64> = (0..k * m).map(|i| (i % 4) as f64 / 5.0 - 0.3).collect();
    let psi = [0.5, 1.5, 0.8];
    let var_in = [0.5, 2.0, 1.25];
    for switching in [[true; 3], [true, false, true], [false, true, false]] {
        for switching_variance in [true, false] {
            let cfg = SwitchingCfg {
                intercept: true,
                order: 1,
                switching: switching.to_vec(),
                switching_variance,
                coefs: None,
                variances: None,
            };
            let shared = switching.iter().filter(|s| !**s).count();
            // The column of regime `l`'s term `j` among all coefficients.
            let mut columns = vec![vec![0usize; m]; k];
            let (mut at, mut own) = (shared, 0);
            for j in 0..m {
                if !switching[j] {
                    for c in &mut columns {
                        c[j] = own;
                    }
                    own += 1;
                }
            }
            for c in &mut columns {
                for j in 0..m {
                    if switching[j] {
                        c[j] = at;
                        at += 1;
                    }
                }
            }
            let coupled = shared > 0 && switching_variance;
            let n = at;
            let (mut a, mut h) = (vec![0.0; n * n], vec![0.0; n]);
            for l in 0..k {
                let om = if coupled { 1.0 / var_in[l] } else { 1.0 };
                let shift = |j: usize| if j == 0 { y0 } else { 0.0 };
                for i in 0..m {
                    let p = columns[l][i];
                    h[p] += om * ridge * (centre[l * m + i] - shift(i));
                    a[p * n + p] += om * ridge;
                    for j in 0..m {
                        let q = columns[l][j];
                        for (z, _, w) in &rows[l] {
                            a[p * n + q] += om * lam * w * z[i] * z[j];
                        }
                    }
                    for (z, y, w) in &rows[l] {
                        h[p] += om * lam * w * z[i] * (y - y0);
                    }
                }
            }
            let theta = crate::oracle::solve(&a, &h);
            let beta: Vec<f64> = (0..k)
                .flat_map(|l| (0..m).map(|j| theta[columns[l][j]]).collect::<Vec<_>>())
                .collect();
            let rss: Vec<f64> = (0..k)
                .map(|l| {
                    rows[l]
                        .iter()
                        .map(|(z, y, w)| {
                            let fit: f64 = (0..m).map(|j| z[j] * beta[l * m + j]).sum();
                            lam * w * (y - y0 - fit).powi(2)
                        })
                        .sum()
                })
                .collect();
            let total: Vec<f64> = (0..k)
                .map(|l| rows[l].iter().map(|r| lam * r.2).sum())
                .collect();
            let var: Vec<f64> = (0..k)
                .map(|l| {
                    if switching_variance {
                        (rss[l] + p0 * psi[l]) / (total[l] + p0)
                    } else {
                        let all: f64 = rss.iter().sum();
                        let nall: f64 = total.iter().sum();
                        (all + p0 * psi[0]) / (nall + p0)
                    }
                })
                .collect();
            let stats: Vec<f64> = rows.iter().flat_map(|r| stat(r, y0)).collect();
            let ms = MStep {
                cfg: &cfg,
                k,
                m,
                ridge,
                p0,
                centre: &centre,
                psi: &psi,
                var_in: &var_in,
                y0,
            };
            let (mut coef, mut got_var, mut s) = (Vec::new(), Vec::new(), Solve::default());
            assert!(ms.solve(&stats, lam, &mut coef, &mut got_var, &mut s));
            let what = format!("{switching:?} {switching_variance}");
            for l in 0..k {
                for j in 0..m {
                    let want = beta[l * m + j] + if j == 0 { y0 } else { 0.0 };
                    let got = coef[l * m + j];
                    assert!((got - want).abs() < 1e-9, "{what} {l} {j}: {got} {want}");
                }
                let got = got_var[l];
                assert!(
                    (got - var[l]).abs() < 1e-9,
                    "{what} var {l}: {got} {}",
                    var[l]
                );
            }
        }
    }
}

/// A regression of `k` regimes over an intercept and one feature, learning
/// where `learn`.
fn regression(k: usize, learn: bool) -> crate::hmm::HmmCfg {
    use crate::{Decay, HmmCovariance, SeedRule};
    crate::hmm::HmmCfg {
        n_features: 1,
        k,
        decay: Decay::Halflife(f64::INFINITY),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-6,
        min_weight: 0.0,
        learn,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 6,
        seed_rule: SeedRule::First,
        seed: 0,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(crate::hmm::HmmCfgExtras {
            switching: Some(Box::new(SwitchingCfg {
                intercept: true,
                order: 0,
                switching: vec![true; 2],
                switching_variance: true,
                coefs: (!learn).then(|| vec![0.5; k * 2]),
                variances: (!learn).then(|| vec![1.0; k]),
            })),
            ..Default::default()
        })),
    }
}

#[test]
fn the_prior_variance_weighs_as_prior_rows_rows_and_1_by_default() {
    let mut c = regression(2, true);
    assert_eq!(Hmm::new(c.clone()).unwrap().sw_p0(), 1.0);
    c.prior_rows = Some(3.0);
    assert_eq!(Hmm::new(c).unwrap().sw_p0(), 3.0);
}

#[test]
fn a_model_with_a_target_shows_its_regressions_settings() {
    let m = Hmm::new(regression(2, true)).unwrap();
    assert_eq!(m.switching_cfg().map(|c| c.switching.len()), Some(2));
    let mut plain = regression(2, true);
    plain.extras = None;
    assert!(Hmm::new(plain).unwrap().switching_cfg().is_none());
}

/// A model that learns no transitions, fixed or given by an exogenous
/// column, holds no statistics for them, and so restores.
#[test]
fn a_regression_that_learns_no_transitions_restores() {
    use crate::{ModelState, OnlineModel, State};
    let restores = |c: crate::hmm::HmmCfg| {
        let m = Hmm::new(c).unwrap();
        Hmm::restore(&State::new(ModelState::Hmm(Box::new(m)))).map(|_| ())
    };
    restores(regression(2, false)).unwrap();
    let mut t = regression(2, true);
    t.tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
    restores(t).unwrap();
}

#[test]
fn the_expected_statistics_mix_each_previous_regimes_block_by_its_chance() {
    let (k, d) = (3, 2);
    let c = regression(k, true);
    let mut sw = *Hmm::switching_state(&c).unwrap();
    let d_all = sw.rho_e.len() / (k * k);
    assert!(d_all >= d);
    for (i, v) in sw.rho_e.iter_mut().enumerate() {
        *v = 1.0 + i as f64;
    }
    let p = [0.5, 0.3, 0.2];
    let lam = 0.5;
    let mut got = vec![9.0; 1];
    Hmm::sw_expected(&sw, &p, k, lam, &mut got);
    assert_eq!(got.len(), k * d_all);
    for (at, g) in got.iter().enumerate() {
        let want: f64 = (0..k)
            .map(|kk| p[kk] * (lam * sw.rho_e[kk * k * d_all + at]))
            .sum();
        assert!((g - want).abs() < 1e-12 * want, "{at}: {g} {want}");
    }
}
