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
        own_size: 1.0,
        work: SwWork::default(),
    }
}

fn valid(s: &Switching) -> bool {
    s.is_valid(2, 2, 1, true, true)
}

#[test]
fn a_regression_state_no_stream_writes_is_refused() {
    assert!(valid(&good()));
    let changes: [Change<Switching>; 25] = [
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
        ("an infinite lag", |s| s.lags = vec![Some(f64::INFINITY)]),
        ("an own_size of 0", |s| s.own_size = 0.0),
        ("an own_size below 0", |s| s.own_size = -1.0),
        ("an own_size not finite", |s| s.own_size = f64::INFINITY),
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
        // The last pivot of 0, with nothing after it to show it.
        [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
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

use crate::{OnlineModel, Smoothed};

/// A named change to a state.
type Change<T> = (&'static str, fn(&mut T));

/// A regression with known parameters: `y = coefs[l] . (1, x) + e`, variance 1,
/// chain `pi` row by row, smoothing over `lag` rows where `lag > 0`.
fn known(coefs: &[f64], pi: &[f64], lag: usize, min_weight: f64) -> Hmm {
    let k = coefs.len() / 2;
    let mut c = regression(k, false);
    c.transition = Some(pi.to_vec());
    c.min_weight = min_weight;
    let ex = c.extras.as_deref_mut().unwrap();
    let sc = ex.switching.as_deref_mut().unwrap();
    sc.coefs = Some(coefs.to_vec());
    ex.smooth_lag = (lag > 0).then_some(lag);
    Hmm::new(c).unwrap()
}

/// `ln N(y | mu, 1)`.
fn log_density(y: f64, mu: f64) -> f64 {
    -0.5 * ((2.0 * std::f64::consts::PI).ln() + (y - mu) * (y - mu))
}

/// The smoothed chances of the row before this one, from the filter's after it
/// (`alpha`), the chain, and this row's log densities:
/// `alpha_i sum_j pi_ij f_j`, scaled to sum to 1.
fn smoothed_by_hand(alpha: &[f64], pi: &[f64], logf: &[f64]) -> Vec<f64> {
    let top = logf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let g: Vec<f64> = (0..alpha.len())
        .map(|i| {
            alpha[i]
                * (0..logf.len())
                    .map(|j| pi[i * logf.len() + j] * (logf[j] - top).exp())
                    .sum::<f64>()
        })
        .collect();
    let s: f64 = g.iter().sum();
    g.iter().map(|v| v / s).collect()
}

#[test]
fn the_smoothed_chances_are_the_backward_step_over_the_next_row() {
    let coefs = [-2.0, 1.0, 3.0, -0.5];
    let pi = [0.9, 0.1, 0.2, 0.8];
    let mut m = known(&coefs, &pi, 1, 0.0);
    // The last row is far from both regimes: its densities underflow alone,
    // and only their ratio is left.
    let rows = [
        (0.5, -1.0),
        (-1.0, 2.0),
        (1.5, 0.3),
        (0.2, -2.5),
        (0.0, 40.0),
    ];
    for (i, (x, y)) in rows.into_iter().enumerate() {
        let step = m.step(&[x], &[Some(y)], 1.0, 1.0);
        assert_eq!(step.pred.len(), 3 * 2 + 3);
        if i == 0 {
            continue;
        }
        let logf = [0, 1].map(|l| log_density(y, coefs[2 * l] + coefs[2 * l + 1] * x));
        let want = smoothed_by_hand(&step.pred[..2], &pi, &logf);
        for (g, w) in step.pred[7..].iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "row {i}: {g} {w}");
        }
    }
}

/// A regime the chain cannot reach takes no part, however well it fits.
#[test]
fn a_regime_the_chain_cannot_reach_leaves_the_smoothed_chances_alone() {
    let coefs = [0.0, 0.0, 100.0, 0.0];
    let pi = [1.0, 0.0, 1.0, 0.0];
    let mut m = known(&coefs, &pi, 1, 0.0);
    m.step(&[0.0], &[Some(100.0)], 1.0, 1.0);
    let step = m.step(&[0.0], &[Some(100.0)], 1.0, 1.0);
    assert_eq!(step.pred[7..], [1.0, 0.0]);
}

#[test]
fn the_likely_regime_is_the_first_of_the_largest_predicted_chances() {
    let coefs = [-2.0, 1.0, 3.0, -0.5];
    // Both regimes are as likely as one another, then the second more so.
    let mut tied = known(&coefs, &[0.5, 0.5, 0.5, 0.5], 0, 0.0);
    assert_eq!(tied.step(&[0.0], &[Some(0.0)], 1.0, 1.0).pred[4], 0.0);
    let mut second = known(&coefs, &[0.1, 0.9, 0.1, 0.9], 0, 0.0);
    assert_eq!(second.step(&[0.0], &[Some(0.0)], 1.0, 1.0).pred[4], 1.0);
}

#[test]
fn outputs_wait_for_the_weight_min_weight_asks() {
    let coefs = [-2.0, 1.0, 3.0, -0.5];
    let mut m = known(&coefs, &[0.9, 0.1, 0.2, 0.8], 0, 2.0);
    for (n, shown) in [(0.0, false), (1.0, false), (2.0, true)] {
        let step = m.step(&[0.1], &[Some(0.5)], 1.0, 1.0);
        assert_eq!(step.n_eff, n);
        assert_eq!(step.pred[0].is_finite(), shown, "at {n}");
    }
}

/// The weight decays by the row's clock and gains the weight of a row with a
/// target; the statistics of the emissions, the transitions and the counts
/// decay with it on every row, a zero-weight row among them.
#[test]
fn every_decayed_sum_ages_by_the_rows_clock() {
    let mut c = regression(2, true);
    c.decay = crate::Decay::Halflife(2.0);
    c.warm_rows = 4;
    let mut m = Hmm::new(c).unwrap();
    for i in 0..8 {
        let x = (i % 3) as f64 - 1.0;
        m.step(&[x], &[Some((i % 4) as f64 - 1.5)], 1.0, 1.0);
    }
    let before = m.clone();
    m.step(&[0.0], &[Some(0.0)], 2.0, 0.0);
    let halved = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| *a == 0.5 * b);
    let (s, b) = (m.sw().unwrap(), before.sw().unwrap());
    assert!(b.rho_t.iter().any(|v| *v > 0.0));
    assert!(halved(&s.rho_e, &b.rho_e));
    assert!(halved(&s.rho_t, &b.rho_t));
    assert!(halved(&m.a, &before.a));
    assert_eq!(m.n_eff, 0.5 * before.n_eff);
    let n = m.n_eff;
    m.step(&[0.0], &[None], 2.0, 3.0);
    assert_eq!(m.n_eff, 0.5 * n);
    let n = m.n_eff;
    m.step(&[0.0], &[Some(0.0)], 2.0, 3.0);
    assert_eq!(m.n_eff, 0.5 * n + 3.0);
}

/// A row no regime gives a density teaches nothing, is counted, and leaves the
/// chain where it was.
#[test]
fn a_row_no_regime_gives_a_density_is_counted() {
    let mut c = regression(2, false);
    c.decay = crate::Decay::Halflife(2.0);
    let ex = c.extras.as_deref_mut().unwrap();
    ex.switching.as_deref_mut().unwrap().variances = Some(vec![1e-200; 2]);
    let mut m = Hmm::new(c).unwrap();
    m.step(&[0.0], &[Some(0.5)], 1.0, 3.0);
    m.step(&[0.0], &[Some(0.5)], 1.0, 1.0);
    let (n, p) = (m.n_eff, m.p.clone());
    m.step(&[0.0], &[Some(1e90)], 2.0, 1.0);
    assert_eq!(m.n_eff, 0.5 * n);
    assert_eq!(m.p, p);
    assert_eq!(m.solve_failures, 1);
}

/// A fit after a row that will not solve is counted, and the parameters in
/// force stay.
#[test]
fn a_fit_that_will_not_solve_is_counted() {
    let mut c = regression(2, true);
    c.warm_rows = 4;
    // Tiny ridge (below rounding of the rank-1 heavy step even after `own_size`
    // scales it with the heavy row's weight).
    c.precision_prior = 1e-20;
    let mut m = Hmm::new(c).unwrap();
    for i in 0..8 {
        let x = (i % 3) as f64 - 1.0;
        m.step(&[x], &[Some((i % 4) as f64 - 1.5)], 1.0, 1.0);
    }
    let (coef, failures) = (m.sw().unwrap().coef.clone(), m.solve_failures);
    // One row whose weight leaves the rest at its rounding: the normal
    // equations are of rank 1, and whether a factor of them is found turns
    // on the rounding, so several regressor values are tried.
    let mut counted = 0;
    for x in [3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0] {
        let mut m = m.clone();
        let step = m.step(&[x], &[Some(1.0)], 1.0, 1e100);
        assert!(step.pred[0].is_finite());
        if m.solve_failures != failures {
            assert_eq!(m.solve_failures, failures + 1, "x {x}");
            assert_eq!(m.sw().unwrap().coef, coef, "x {x}");
            counted += 1;
        }
    }
    assert!(counted > 0);
}

/// A zero-weight row keeps the smoothed reading only where the row showed one:
/// not while `min_weight` withholds it.
#[test]
fn a_zero_weight_row_keeps_a_smoothed_reading_only_where_it_showed_one() {
    let coefs = [-2.0, 1.0, 3.0, -0.5];
    let pi = [0.9, 0.1, 0.2, 0.8];
    for (min_weight, shown) in [(0.0, true), (100.0, false)] {
        let mut m = known(&coefs, &pi, 1, min_weight);
        for _ in 0..4 {
            m.step(&[0.1], &[Some(0.5)], 1.0, 1.0);
        }
        m.step(&[0.1], &[Some(0.5)], 1.0, 0.0);
        let mut s = Smoothed::default();
        assert!(m.smoothed_into(&mut s));
        assert_eq!(s.emitted, [shown], "min_weight {min_weight}");
    }
}

#[test]
fn predicting_with_no_lag_in_hand_names_the_warm_up() {
    let mut c = regression(2, false);
    let sc = c
        .extras
        .as_deref_mut()
        .unwrap()
        .switching
        .as_deref_mut()
        .unwrap();
    sc.order = 1;
    sc.switching = vec![true; 3];
    sc.coefs = Some(vec![0.0; 6]);
    let m = Hmm::new(c).unwrap();
    let step = m.predict(&[0.1], 1.0);
    assert_eq!(step.withheld, crate::Reason::WarmRows);
}

/// A regime the chain predicts no chance takes its statistics from the chances
/// before the row, so that they stay finite.
#[test]
fn an_unreachable_regimes_statistics_stay_finite() {
    let k = 3;
    let c = regression(k, true);
    let mut m = Hmm::new(c).unwrap();
    m.p = vec![1.0, 0.0, 0.0];
    let work = RowWork {
        pi: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        pred: vec![1.0, 0.0, 0.0],
        post: vec![1.0, 0.0, 0.0],
        ..Default::default()
    };
    let mut sw_work = SwWork {
        z: vec![1.0, 0.5],
        ..Default::default()
    };
    m.sw_update(Some(1.0), 1.0, &work, &mut sw_work);
    let sw = m.sw().unwrap();
    assert!(sw.rho_e.iter().chain(&sw.rho_t).all(|v| v.is_finite()));
    assert!(m.a.iter().all(|v| v.is_finite()));
}

/// The regression fed `rows` rows of one feature, at `change` of the settings.
fn fitted(rows: usize, change: impl FnOnce(&mut crate::hmm::HmmCfg)) -> Hmm {
    let mut c = regression(2, true);
    c.warm_rows = 4;
    change(&mut c);
    let tvtp = c.tvtp.is_some();
    let mut m = Hmm::new(c).unwrap();
    for i in 0..rows {
        let x = (i % 3) as f64 - 1.0;
        let y = (i % 4) as f64 - 1.5;
        let exog = (i % 5) as f64 / 4.0;
        // Under `tvtp` the exogenous value follows the target.
        let ys = if tvtp {
            vec![Some(y), Some(exog)]
        } else {
            vec![Some(y)]
        };
        m.step(&[x], &ys, 1.0, 1.0);
    }
    m
}

fn restores(m: &Hmm) -> Result<Hmm, crate::StateError> {
    use crate::{ModelState, State};
    Hmm::restore(&State::new(ModelState::Hmm(Box::new(m.clone()))))
}

/// The untouched state restores, and each change alone is refused.
fn refused(m: &Hmm, what: &str, change: impl FnOnce(&mut Hmm)) {
    restores(m).unwrap_or_else(|e| panic!("{what}: the untouched state: {e}"));
    let mut bad = m.clone();
    change(&mut bad);
    assert!(restores(&bad).is_err(), "{what}");
}

/// A Gaussian model of a shape, seeded, whose states a regression has none of.
fn gaussian(covariance: crate::HmmCovariance) -> Hmm {
    let mut c = regression(2, true);
    c.n_features = 2;
    c.covariance = covariance;
    c.warm_rows = 4;
    c.extras = None;
    let mut m = Hmm::new(c).unwrap();
    for i in 0..8 {
        let x = [(i % 3) as f64 - 1.0, (i % 5) as f64 - 2.0];
        m.step(&x, &[], 1.0, 1.0);
    }
    m
}

#[test]
fn a_regression_holds_no_state_of_the_gaussian_shapes() {
    use crate::HmmCovariance::{Diagonal, Full, Spherical};
    let m = fitted(12, |_| {});
    assert!(m.seeded && m.buffer.is_empty());
    let full = gaussian(Full);
    let diag = gaussian(Diagonal);
    let sphere = gaussian(Spherical);
    let mut factored = crate::hmm::Hmm::new(crate::hmm::tests_factor::wide(
        13,
        crate::Decay::Halflife(50.0),
    ))
    .unwrap();
    for (x, dt) in &crate::hmm::tests_factor::blobs(13, 150, 17) {
        factored.step(x, &[], *dt, 1.0);
    }
    refused(&m, "a full state", |b| {
        b.states.push(full.states[0].clone())
    });
    refused(&m, "a diagonal state", |b| {
        b.diag_states.push(diag.diag_states[0].clone())
    });
    refused(&m, "a factor", |b| {
        b.factor_states.push(factored.factor_states[0].clone())
    });
    refused(&m, "a sphere", |b| {
        b.extras.as_mut().unwrap().spherical_states = sphere.spherical_states().to_vec()
    });
    refused(&m, "data weights", |b| {
        b.extras.as_mut().unwrap().data_w = vec![1.0; 2]
    });
    refused(&m, "a stabilized prior", |b| {
        b.stabilized = full.stabilized.clone()
    });
    refused(&m, "one chance too many", |b| b.p.push(0.0));
    refused(&m, "one count too few", |b| {
        b.a.pop();
    });
    refused(&m, "a buffer beside seeded regimes", |b| {
        b.buffer.push((vec![0.0; 3], 1.0))
    });
    refused(&m, "a regression state of another shape", |b| {
        b.extras
            .as_mut()
            .unwrap()
            .switching
            .as_mut()
            .unwrap()
            .coef
            .push(0.0)
    });
    refused(&m, "a place with no span", |b| {
        b.place = Some(Default::default())
    });
    refused(&m, "a warm-up's start with no span", |b| {
        b.warm_first = Some(crate::Stamp::from(1.0))
    });
    refused(&m, "a cap passed with no span", |b| b.over = Some(1));
}

#[test]
fn a_regression_that_is_warming_holds_rows_of_its_width() {
    let m = fitted(2, |_| {});
    assert!(!m.seeded && !m.buffer.is_empty());
    refused(&m, "a row of another width", |b| b.buffer[0].0.push(0.0));
    refused(&m, "a weight below 0", |b| b.buffer[0].1 = -1.0);
    // Under `tvtp` a held row carries the exogenous value besides.
    let t = fitted(2, |c| c.tvtp = Some((vec![0.0; 4], vec![0.0; 4])));
    assert!(!t.seeded && !t.buffer.is_empty());
    restores(&t).unwrap();
}

#[test]
fn a_regression_smoother_is_held_to_its_settings() {
    let lag = fitted(12, |c| {
        c.extras.as_deref_mut().unwrap().smooth_lag = Some(2)
    });
    refused(&lag, "no smoother under a lag", |b| {
        b.extras.as_mut().unwrap().smoother = None
    });
    let span = fitted(12, |c| {
        c.extras.as_deref_mut().unwrap().smooth_span = Some(3.0)
    });
    refused(&span, "another span", |b| {
        b.cfg.extras.as_mut().unwrap().smooth_span = Some(4.0)
    });
    let plain = fitted(12, |_| {});
    refused(&plain, "a smoother the settings do not ask", |b| {
        b.extras.as_mut().unwrap().smoother = lag.extras.as_ref().unwrap().smoother.clone()
    });
}

#[test]
fn a_regression_of_three_regimes_restores() {
    let mut c = regression(3, true);
    c.warm_rows = 6;
    let mut m = Hmm::new(c).unwrap();
    for i in 0..8 {
        let x = (i % 3) as f64 - 1.0;
        m.step(&[x], &[Some((i % 4) as f64 - 1.5)], 1.0, 1.0);
    }
    restores(&m).unwrap();
}

#[test]
fn a_regression_weight_no_stream_writes_is_refused() {
    let m = fitted(12, |_| {});
    refused(&m, "n_eff below 0", |b| b.n_eff = -1.0);
    refused(&m, "n_eff not a number", |b| b.n_eff = f64::NAN);
    refused(&m, "a chance below 0", |b| (b.p[0], b.p[1]) = (-0.5, 1.5));
    refused(&m, "no chance anywhere", |b| b.p.fill(0.0));
    refused(&m, "a count below 0", |b| b.a[1] = -1.0);
    let warming = fitted(2, |_| {});
    refused(&warming, "a held weight below 0", |b| b.buffer[0].1 = -1.0);
    refused(&warming, "a held value not finite", |b| {
        b.buffer[0].0[0] = f64::INFINITY
    });
}

#[test]
fn a_regression_warm_up_is_held_to_its_cap() {
    let m = fitted(20, |c| c.warm_clock = Some(30.0));
    assert!(!m.seeded && !m.buffer.is_empty());
    let bytes = m.warm_bytes(m.buffer.len());
    let capped = |cap| {
        let mut m = m.clone();
        m.cfg.extras.as_deref_mut().unwrap().max_state_bytes = Some(cap);
        m
    };
    restores(&capped(bytes)).unwrap();
    assert!(restores(&capped(bytes - 1)).is_err());
}

/// The seeding of a regression written out from its definition: the pooled
/// ridge fit, its residuals' variance (at the target's rounding where the fit
/// is exact), the rows cut into `k` bins of equal weight by residual (or by
/// its size where only the variance switches), the M-step of the bins, then
/// batch EM until the log-likelihood stops rising.
fn seeded_by_hand(c: &crate::hmm::HmmCfg, rows: &[(f64, f64, f64, f64)]) -> (Vec<f64>, Vec<f64>) {
    let sc = c.switching().unwrap();
    let unit = rows.iter().map(|r| r.3).sum::<f64>() / rows.len() as f64;
    let (k, m, ridge) = (c.k, 2, c.precision_prior * unit);
    let p0 = c.prior_rows.unwrap_or(1.0) * unit;
    let dl = SwitchingCfg::stat_len(m);
    let z: Vec<[f64; 2]> = rows.iter().map(|r| [1.0, r.0]).collect();
    let y0 = rows[0].1;
    let w: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let mut a = vec![ridge, 0.0, 0.0, ridge];
    let mut h = vec![0.0; 2];
    for (z, r) in z.iter().zip(rows) {
        for i in 0..2 {
            for j in 0..2 {
                a[i * 2 + j] += r.3 * z[i] * z[j];
            }
            h[i] += r.3 * z[i] * (r.1 - y0);
        }
    }
    let beta = crate::oracle::solve(&a, &h);
    let resid: Vec<f64> = z
        .iter()
        .zip(rows)
        .map(|(z, r)| r.1 - y0 - (z[0] * beta[0] + z[1] * beta[1]))
        .collect();
    let wsum: f64 = w.iter().sum();
    let rmean = w.iter().zip(&resid).map(|(w, e)| w * e).sum::<f64>() / wsum;
    let mut v = w
        .iter()
        .zip(&resid)
        .map(|(w, e)| w * (e - rmean) * (e - rmean))
        .sum::<f64>()
        / wsum;
    if v <= 0.0 {
        let scale = rows.iter().map(|r| r.3 * (r.1 - y0).powi(2)).sum::<f64>() / wsum;
        v = f64::EPSILON * (1.0 + scale);
    }
    let centre: Vec<f64> = (0..k).flat_map(|_| [beta[0] + y0, beta[1]]).collect();
    let psi = vec![v; k];
    let any = sc.switching.iter().any(|s| *s);
    let key: Vec<f64> = resid
        .iter()
        .map(|e| if any { *e } else { e.abs() })
        .collect();
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&i, &j| key[i].total_cmp(&key[j]).then(i.cmp(&j)));
    let mut stats = vec![0.0; k * dl];
    let mut cum = 0.0;
    for &i in &order {
        let mid = cum + 0.5 * w[i];
        cum += w[i];
        let l = ((mid / wsum * k as f64) as usize).min(k - 1);
        add_stat(
            &mut stats[l * dl..(l + 1) * dl],
            &z[i],
            rows[i].1 - y0,
            w[i],
        );
    }
    let held: Vec<HeldRow<'_>> = z
        .iter()
        .zip(rows)
        .map(|(z, r)| HeldRow {
            z,
            y: r.1,
            exog: c.tvtp.as_ref().map(|_| r.2),
            w: r.3,
        })
        .collect();
    let step = |stats: &[f64], var_in: &[f64]| {
        let ms = MStep {
            cfg: sc,
            k,
            m,
            ridge,
            p0,
            centre: &centre,
            psi: &psi,
            var_in,
            y0,
        };
        let (mut coef, mut var) = (Vec::new(), Vec::new());
        assert!(ms.solve(stats, 1.0, &mut coef, &mut var, &mut Solve::default()));
        (coef, var)
    };
    let (mut coef, mut var) = step(&stats, &psi);
    let mut model = Hmm::new(c.clone()).unwrap();
    model.sw_mut().unwrap().own_size = unit;
    let mut trans = vec![0.0; k * k];
    let mut last = f64::NEG_INFINITY;
    for _ in 0..SEED_ITERATIONS {
        let ll = model
            .sw_forward_backward(&held, &coef, &var, y0, &mut stats, &mut trans)
            .unwrap();
        if c.tvtp.is_none() {
            model.a.copy_from_slice(&trans);
        }
        (coef, var) = step(&stats, &var);
        if ll - last <= 1e3 * f64::EPSILON * (1.0 + ll.abs()) {
            break;
        }
        last = ll;
    }
    (coef, var)
}

/// Row `i` of a shape: the feature, target, exogenous value and weight.
type RowOf<'a> = dyn Fn(usize) -> (f64, f64, f64, f64) + 'a;

#[test]
fn the_regimes_are_seeded_by_batch_em_from_residual_bins() {
    let data = |i: usize, y: f64| {
        let x = ((i * 7) % 11) as f64 / 3.0 - 1.5;
        let exog = ((i * 3) % 5) as f64 / 4.0 - 0.5;
        (x, y, exog, 1.0 + (i % 3) as f64 / 2.0)
    };
    let mixed = |i: usize| {
        let x = ((i * 7) % 11) as f64 / 3.0 - 1.5;
        let e = ((i * 13) % 17) as f64 / 8.0 - 1.0;
        data(i, if i % 8 < 4 { 2.0 + x } else { -3.0 - x / 2.0 } + e)
    };
    let constant = |i: usize| data(i, 3.0);
    // A level far above the spread, which the shift `y0` takes out.
    let offset = |i: usize| {
        let (x, y, e, w) = mixed(i);
        (x, y + 1000.0, e, w)
    };
    // The row of the largest residual weighs at the rounding of the rest, so
    // its mid-weight is the whole of it.
    let tail = |i: usize| {
        let (x, y, e, w) = mixed(i);
        if i == 23 {
            (x, 40.0, e, 1e-30)
        } else {
            (x, y, e, w)
        }
    };
    let shapes: [(&str, &RowOf<'_>, bool, bool); 6] = [
        ("switching", &mixed, true, false),
        ("variance only", &mixed, false, false),
        ("an exact fit", &constant, true, false),
        ("exogenous", &mixed, true, true),
        ("a level far above the spread", &offset, true, false),
        ("a weightless last row", &tail, true, false),
    ];
    for (what, row, switching, tvtp) in shapes {
        let n = 24;
        let mut c = regression(2, true);
        c.warm_rows = n;
        c.precision_prior = 2.0;
        c.prior_rows = Some(3.0);
        if tvtp {
            c.tvtp = Some((vec![0.0, -1.0, 1.0, 0.0], vec![0.0, 2.0, -2.0, 0.0]));
        }
        let sc = c.extras.as_deref_mut().unwrap().switching.as_deref_mut();
        sc.unwrap().switching = vec![switching; 2];
        let rows: Vec<_> = (0..n).map(row).collect();
        let mut m = Hmm::new(c.clone()).unwrap();
        for r in &rows {
            let ys = if tvtp {
                vec![Some(r.1), Some(r.2)]
            } else {
                vec![Some(r.1)]
            };
            m.step(&[r.0], &ys, 1.0, r.3);
        }
        assert!(m.seeded, "{what}");
        let (coef, var) = seeded_by_hand(&c, &rows);
        let sw = m.sw().unwrap();
        for (g, w) in sw.coef.iter().zip(&coef).chain(sw.var.iter().zip(&var)) {
            assert!(
                (g - w).abs() <= 1e-9 * w.abs().max(1e-300),
                "{what}: {g} {w}"
            );
        }
        assert_eq!(sw.centre, sw.coef, "{what}");
        assert_eq!(sw.psi, sw.var, "{what}");
    }
}

/// The online recursion over held rows, at three regimes of three terms, gives
/// the statistics a forward-backward pass gives, conditioned on the last row,
/// a row no regime fits well among them.
#[test]
fn the_replay_gives_the_smoothed_statistics_at_three_regimes() {
    let (k, m) = (3, 3);
    let mut c = regression(k, true);
    c.n_features = 2;
    c.extras
        .as_deref_mut()
        .unwrap()
        .switching
        .as_deref_mut()
        .unwrap()
        .switching = vec![true; m];
    let mut model = Hmm::new(c).unwrap();
    model.a = vec![3.0, 1.0, 0.5, 0.5, 2.0, 1.0, 1.0, 0.5, 4.0];
    let z: Vec<[f64; 3]> = (0..12)
        .map(|i| [1.0, (i % 5) as f64 / 2.0 - 1.0, (i % 3) as f64 - 1.0])
        .collect();
    let y: Vec<f64> = (0..12)
        .map(|i| if i == 7 { 45.0 } else { (i % 4) as f64 - 1.5 })
        .collect();
    let held: Vec<HeldRow<'_>> = z
        .iter()
        .zip(&y)
        .enumerate()
        .map(|(i, (z, y))| HeldRow {
            z,
            y: *y,
            exog: None,
            w: 1.0 + (i % 2) as f64,
        })
        .collect();
    let coef = vec![-2.0, 0.5, 0.0, 0.0, -0.5, 1.0, 2.0, 1.0, -1.0];
    let var = vec![1.0, 0.5, 2.0];
    let dl = SwitchingCfg::stat_len(m);
    let mut want = vec![0.0; k * dl];
    let mut trans = vec![0.0; k * k];
    model
        .sw_forward_backward(&held, &coef, &var, 0.0, &mut want, &mut trans)
        .unwrap();
    model.sw_replay(&held, &coef, &var, 0.0);
    let mut got = Vec::new();
    Hmm::sw_expected(model.sw().unwrap(), &model.p, k, 1.0, &mut got);
    let scale = want.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-10 * scale, "{g} {w}");
    }
}

/// Rows of one regressor value at weights that leave the ridge at their
/// rounding: neither the fit of the bins nor the first M-step solves, so the
/// seeding does not converge, and each is counted.
#[test]
fn a_seeding_that_cannot_solve_counts_each_failure() {
    let mut c = regression(2, true);
    c.warm_rows = 4;
    c.precision_prior = 1e-20;
    let mut m = Hmm::new(c).unwrap();
    // Weight 2 puts 4 weight units in each bin (`sqrt(4) = 2` exact), so
    // `36 - (12/2)^2 = 0` deterministically on both the bin fit and EM M-step.
    for i in 0..4 {
        m.step(&[3.0], &[Some((i % 2) as f64)], 1.0, 2.0);
    }
    assert!(m.seeded);
    assert_eq!(m.solve_failures, 3);
}

/// The batch pass gives the log-likelihood Hamilton's filter gives, and shares
/// each row's weight among the regimes, over rows enough that unscaled
/// backward chances would underflow.
#[test]
fn the_batch_pass_gives_the_likelihood_and_shares_every_rows_weight() {
    let pi = [0.9, 0.1, 0.2, 0.8];
    let coef = vec![-2.0, 1.0, 3.0, -0.5];
    let var = vec![1.0, 0.5];
    let mut c = regression(2, false);
    c.transition = Some(pi.to_vec());
    let model = Hmm::new(c).unwrap();
    let n = 3000;
    let z: Vec<[f64; 2]> = (0..n).map(|i| [1.0, (i % 7) as f64 / 3.0 - 1.0]).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 13) % 11) as f64 / 2.0 - 2.0).collect();
    let held: Vec<HeldRow<'_>> = z
        .iter()
        .zip(&y)
        .enumerate()
        .map(|(i, (z, y))| HeldRow {
            z,
            y: *y,
            exog: None,
            w: 1.0 + (i % 3) as f64,
        })
        .collect();
    let mut p = [0.5, 0.5];
    let mut want = 0.0;
    for r in &held {
        let pred = [0, 1].map(|l| p[0] * pi[l] + p[1] * pi[2 + l]);
        let f = [0, 1].map(|l| {
            let mu = coef[2 * l] * r.z[0] + coef[2 * l + 1] * r.z[1];
            (-(r.y - mu).powi(2) / (2.0 * var[l])).exp()
                / (2.0 * std::f64::consts::PI * var[l]).sqrt()
        });
        let lik = pred[0] * f[0] + pred[1] * f[1];
        want += lik.ln();
        p = [0, 1].map(|l| pred[l] * f[l] / lik);
    }
    let dl = SwitchingCfg::stat_len(2);
    let mut stats = vec![0.0; 2 * dl];
    let mut trans = vec![0.0; 4];
    let ll = model
        .sw_forward_backward(&held, &coef, &var, 0.0, &mut stats, &mut trans)
        .unwrap();
    assert!((ll - want).abs() < 1e-10 * want.abs(), "{ll} {want}");
    let total: f64 = held.iter().map(|r| r.w).sum();
    let shared = stats[dl - 1] + stats[2 * dl - 1];
    assert!((shared - total).abs() < 1e-10 * total, "{shared} {total}");
    let pairs: f64 = trans.iter().sum();
    assert!((pairs - total).abs() < 1e-10 * total, "{pairs} {total}");
}

/// An M-step whose variance is 0, or whose coefficients are not finite, is not
/// to be read.
#[test]
fn a_variance_of_0_or_a_coefficient_not_finite_is_refused() {
    let c = SwitchingCfg {
        intercept: true,
        order: 0,
        switching: vec![true; 2],
        switching_variance: true,
        coefs: None,
        variances: None,
    };
    let dl = SwitchingCfg::stat_len(2);
    let mut stats = vec![0.0; dl];
    for x in [-1.0, 0.0, 2.0] {
        add_stat(&mut stats, &[1.0, x], 0.0, 1.0);
    }
    let solves = |p0: f64, centre: [f64; 2]| {
        let ms = MStep {
            cfg: &c,
            k: 1,
            m: 2,
            ridge: 1.0,
            p0,
            centre: &centre,
            psi: &[1.0],
            var_in: &[1.0],
            y0: 0.0,
        };
        let (mut coef, mut var) = (Vec::new(), Vec::new());
        ms.solve(&stats, 1.0, &mut coef, &mut var, &mut Solve::default())
    };
    assert!(solves(1.0, [0.0, 0.0]));
    // A target of 0 fits exactly: the variance is 0 with no prior.
    assert!(!solves(0.0, [0.0, 0.0]));
    assert!(!solves(1.0, [f64::INFINITY, 0.0]));
}

/// The weights of the rows held for the seeding decay by the rows' clock, and
/// a row that cannot be read ages the weight by it.
#[test]
fn a_held_weight_ages_by_the_clock() {
    let mut c = regression(2, true);
    c.decay = crate::Decay::Halflife(2.0);
    c.warm_rows = 6;
    let mut m = Hmm::new(c).unwrap();
    m.step(&[0.0], &[Some(0.5)], 1.0, 3.0);
    m.step(&[1.0], &[Some(1.5)], 2.0, 1.0);
    assert!(!m.seeded);
    assert_eq!(m.buffer[0].1, 1.5);
}

/// A target the regressors fit exactly leaves no residual to start the
/// variances from: they start at the rounding of the target's scale, and the
/// prior holds them there.
#[test]
fn an_exact_fit_starts_the_variances_at_the_targets_rounding() {
    let mut c = regression(2, true);
    c.warm_rows = 8;
    // A ridge below the rounding, so that the fit is exact.
    c.precision_prior = 1e-300;
    let sc = c.extras.as_deref_mut().unwrap().switching.as_deref_mut();
    let sc = sc.unwrap();
    sc.intercept = false;
    sc.switching = vec![true];
    let mut m = Hmm::new(c).unwrap();
    for _ in 0..8 {
        m.step(&[1.0], &[Some(3.0)], 1.0, 1.0);
    }
    let sw = m.sw().unwrap();
    assert_eq!(sw.coef, [3.0, 3.0]);
    // The mean square of the target is 9; each regime holds half the rows'
    // weight of 8, and `prior_rows` is 1.
    let want = f64::EPSILON * 10.0 / 5.0;
    for v in &sw.var {
        assert!((v - want).abs() < 1e-12 * want, "{v} {want}");
    }
}

/// A row no regime gives any density has no batch pass.
#[test]
fn a_batch_pass_over_a_row_with_no_density_gives_nothing() {
    let model = Hmm::new(regression(2, true)).unwrap();
    let z = [1.0, 0.0];
    let held = [HeldRow {
        z: &z,
        y: 1e90,
        exog: None,
        w: 1.0,
    }];
    let coef = [0.0, 0.0, 1.0, 0.0];
    let var = [1e-200; 2];
    let mut stats = vec![0.0; 2 * SwitchingCfg::stat_len(2)];
    let mut trans = vec![0.0; 4];
    let ll = model.sw_forward_backward(&held, &coef, &var, 0.0, &mut stats, &mut trans);
    assert!(ll.is_none());
}
