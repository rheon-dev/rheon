//! The Markov-switching regression against longhand recursions: Hamilton's
//! filter at given parameters, Cappé's statistics against a forward-backward
//! pass and against every path of the chain enumerated, the M-step against
//! faer's LU on the normal equations, and the model's own contract (a
//! zero-weight row, a saved state, the start).

use super::*;
use crate::hmm::{HmmCfg, HmmCfgExtras};
use crate::{Decay, HmmCovariance, OnlineModel, SeedRule};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (u, v) = (lcg(state), lcg(state));
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

/// Statistics about the user's 0.
pub(super) const NO_ORIGIN: [f64; 16] = [0.0; 16];

pub(super) fn cfg(k: usize, d: usize, sc: SwitchingCfg, learn: bool) -> HmmCfg {
    HmmCfg {
        n_features: d,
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
        warm_rows: 300,
        seed_rule: SeedRule::First,
        seed: 0,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            switching: Some(Box::new(sc)),
            ..Default::default()
        })),
    }
}

/// Two regimes, `y = a_s + b_s x + e`, staying with chance `stay`.
pub(super) fn two_regimes(n: usize, seed: u64, stay: f64) -> Vec<(f64, f64, usize)> {
    let mut st = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let (a, b, sd) = ([-2.0, 3.0], [1.0, -0.5], [0.5, 1.0]);
    let mut s = 0;
    (0..n)
        .map(|_| {
            if lcg(&mut st) > stay {
                s = 1 - s;
            }
            let x = normal(&mut st);
            let y = a[s] + b[s] * x + sd[s] * normal(&mut st);
            (x, y, s)
        })
        .collect()
}

pub(super) fn sc(intercept: bool, order: usize, switching: Vec<bool>, sv: bool) -> SwitchingCfg {
    SwitchingCfg {
        intercept,
        order,
        switching,
        switching_variance: sv,
        coefs: None,
        variances: None,
    }
}

/// Hamilton's filter written out at given parameters, from the uniform
/// start, over rows whose regressors are in hand: per row the filtered
/// probabilities before it, the predicted ones, the log-likelihood and the
/// mean.
fn hamilton(
    rows: &[(Vec<f64>, f64)],
    pi: &[f64],
    coef: &[f64],
    var: &[f64],
    k: usize,
) -> Vec<(Vec<f64>, Vec<f64>, f64, f64)> {
    let m = coef.len() / k;
    let mut p = vec![1.0 / k as f64; k];
    let mut out = Vec::new();
    for (z, y) in rows {
        let pred: Vec<f64> = (0..k)
            .map(|l| (0..k).map(|i| p[i] * pi[i * k + l]).sum())
            .collect();
        let mu: Vec<f64> = (0..k)
            .map(|l| (0..m).map(|j| coef[l * m + j] * z[j]).sum())
            .collect();
        let f: Vec<f64> = (0..k)
            .map(|l| {
                (-(y - mu[l]).powi(2) / (2.0 * var[l])).exp()
                    / (2.0 * std::f64::consts::PI * var[l]).sqrt()
            })
            .collect();
        let lik: f64 = (0..k).map(|l| pred[l] * f[l]).sum();
        let mean = (0..k).map(|l| pred[l] * mu[l]).sum();
        out.push((p.clone(), pred.clone(), lik.ln(), mean));
        p = (0..k).map(|l| pred[l] * f[l] / lik).collect();
    }
    out
}

#[test]
fn the_filter_at_given_parameters_is_hamiltons() {
    // Three regimes, an intercept, two features and one lag; the second
    // feature's coefficient is shared and the variances switch.
    let (k, d) = (3, 2);
    let mut c = sc(true, 1, vec![true, true, false, true], true);
    let coef = vec![
        0.5, 1.0, 0.3, 0.2, //
        -1.0, -0.5, 0.3, 0.6, //
        2.0, 0.1, 0.3, -0.4,
    ];
    let var = vec![0.4, 1.5, 0.9];
    c.coefs = Some(coef.clone());
    c.variances = Some(var.clone());
    let mut cf = cfg(k, d, c, false);
    cf.transition = Some(vec![0.8, 0.15, 0.05, 0.1, 0.7, 0.2, 0.25, 0.25, 0.5]);
    let mut m = Hmm::new(cf).unwrap();
    let pi = m.transition();
    let mut st = 11u64;
    let mut prev_y: Option<f64> = None;
    let mut rows = Vec::new();
    let mut got = Vec::new();
    for t in 0..200 {
        let x = [normal(&mut st), normal(&mut st)];
        let y = (t as f64 * 0.1).sin() * 3.0 + normal(&mut st);
        let step = m.step(&x, &[Some(y)], 1.0, 1.0 + lcg(&mut st));
        if let Some(py) = prev_y {
            rows.push((vec![1.0, x[0], x[1], py], y));
            got.push(step.pred.clone());
        } else {
            assert!(step.pred.iter().all(|v| v.is_nan()));
            assert_eq!(step.withheld, crate::Reason::WarmRows);
        }
        prev_y = Some(y);
    }
    let want = hamilton(&rows, &pi, &coef, &var, k);
    let mut worst = 0.0f64;
    for (g, (p, pred, ll, mean)) in got.iter().zip(&want) {
        for l in 0..k {
            worst = worst.max((g[l] - p[l]).abs());
            worst = worst.max((g[k + l] - pred[l]).abs());
        }
        worst = worst.max((g[2 * k + 1] - ll).abs() / (1.0 + ll.abs()));
        worst = worst.max((g[2 * k + 2] - mean).abs() / (1.0 + mean.abs()));
    }
    assert!(worst < 1e-12, "worst {worst:e}");
}

/// A row: its features, its target and its weight.
type Row = (Vec<f64>, f64, f64);

/// Rows, a model holding them, and fixed parameters for the statistics'
/// oracles: two regimes, an intercept and one feature.
fn fixed_case(n: usize) -> (Hmm, Vec<Row>, Vec<f64>, Vec<f64>, f64) {
    let m = Hmm::new(cfg(2, 1, sc(true, 0, vec![true, true], true), true)).unwrap();
    let mut st = 5u64;
    let rows: Vec<(Vec<f64>, f64, f64)> = two_regimes(n, 3, 0.8)
        .into_iter()
        .map(|(x, y, _)| (vec![1.0, x], y, 0.3 + 2.0 * lcg(&mut st)))
        .collect();
    let coef = vec![-1.5, 0.8, 2.5, -0.3];
    let var = vec![0.6, 1.4];
    let y0 = rows[0].1;
    (m, rows, coef, var, y0)
}

fn held(rows: &[(Vec<f64>, f64, f64)]) -> Vec<HeldRow<'_>> {
    rows.iter()
        .map(|(z, y, w)| HeldRow {
            z,
            y: *y,
            exog: None,
            w: *w,
        })
        .collect()
}

/// The expected statistics and transitions under every path of the chain,
/// enumerated from the uniform start one step before the first row: the
/// exact smoothed expectation.
fn enumerated(
    rows: &[(Vec<f64>, f64, f64)],
    pi: &[f64],
    coef: &[f64],
    var: &[f64],
    y0: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (k, n) = (2usize, rows.len());
    let m = coef.len() / k;
    let dl = SwitchingCfg::stat_len(m);
    let mut stats = vec![0.0; k * dl];
    let mut trans = vec![0.0; k * k];
    let mut total = 0.0;
    for path in 0..(1usize << (n + 1)) {
        let s = |t: usize| (path >> t) & 1; // s(0) is the start, s(t + 1) row t's
        let mut lik = 1.0 / k as f64;
        for (t, (z, y, _)) in rows.iter().enumerate() {
            let l = s(t + 1);
            let mu: f64 = (0..m).map(|j| coef[l * m + j] * z[j]).sum();
            lik *= pi[s(t) * k + l] * (-(y - mu).powi(2) / (2.0 * var[l])).exp()
                / (2.0 * std::f64::consts::PI * var[l]).sqrt();
        }
        total += lik;
        for (t, (z, y, w)) in rows.iter().enumerate() {
            let l = s(t + 1);
            add_stat(&mut stats[l * dl..(l + 1) * dl], z, y - y0, w * lik);
            trans[s(t) * k + l] += w * lik;
        }
    }
    stats.iter_mut().for_each(|v| *v /= total);
    trans.iter_mut().for_each(|v| *v /= total);
    (stats, trans)
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn cappes_statistics_are_the_smoothed_expectation_of_every_path() {
    let (mut m, rows, coef, var, y0) = fixed_case(9);
    m.a = vec![3.0, 1.0, 0.5, 2.0];
    let pi = m.transition();
    let (want_s, want_t) = enumerated(&rows, &pi, &coef, &var, y0);
    // The forward-backward pass the seeding's E-step runs.
    let mut stats = vec![0.0; want_s.len()];
    let mut trans = vec![0.0; 4];
    let h = held(&rows);
    m.sw_forward_backward(&h, &coef, &var, (y0, &NO_ORIGIN), &mut stats, &mut trans)
        .unwrap();
    assert!(rel(&stats, &want_s) < 1e-12, "{:e}", rel(&stats, &want_s));
    assert!(rel(&trans, &want_t) < 1e-12, "{:e}", rel(&trans, &want_t));
    // Cappé's forward recursion, read at the last row's filter.
    m.sw_replay(&h, &coef, &var, (y0, &vec![0.0; coef.len() / m.cfg.k]));
    let mut got = Vec::new();
    Hmm::sw_expected(m.sw().unwrap(), &m.p, 2, 1.0, &mut got);
    assert!(rel(&got, &want_s) < 1e-12, "{:e}", rel(&got, &want_s));
    assert!(rel(&m.a, &want_t) < 1e-12, "{:e}", rel(&m.a, &want_t));
}

#[test]
fn the_m_step_solves_the_normal_equations() {
    // A shared coefficient and switching variances: the coupled system
    // `Σₗ ωₗ Aₗ'(Gₗ + Qₗ)Aₗ θ = Σₗ ωₗ Aₗ'(bₗ + Qₗ β̄ₗ)`, `Qₗ` the ridge at the
    // regime's mean, `r (z̄ₗ z̄ₗ' + diag(0, v₁, v₂))`, laid out in full and solved
    // by faer's LU.
    let (k, m) = (2, 3);
    let c = sc(true, 0, vec![true, false, true], true);
    let dl = SwitchingCfg::stat_len(m);
    let mut st = 9u64;
    let mut stats = vec![0.0; k * dl];
    for l in 0..k {
        for _ in 0..40 {
            let z = [1.0, normal(&mut st), normal(&mut st)];
            let y = normal(&mut st) + l as f64;
            add_stat(&mut stats[l * dl..(l + 1) * dl], &z, y, 0.5 + lcg(&mut st));
        }
    }
    let centre = vec![0.1, 0.2, 0.3, -0.1, 0.2, 0.4];
    let (psi, var_in) = (vec![1.0, 2.0], vec![0.7, 1.9]);
    let ridge = 0.3;
    let ms = MStep {
        folds: &[40.0; 2],
        cfg: &c,
        k,
        m,
        ridge,
        p0: 2.0,
        centre: &centre,
        psi: &psi,
        var_in: &var_in,
        y0: 0.0,
        origin: &NO_ORIGIN,
    };
    let (mut coef, mut var) = (Vec::new(), Vec::new());
    assert!(ms.solve(&stats, &mut coef, &mut var, &mut Solve::default()));
    // θ = (β₁ shared, β₀⁰, β₂⁰, β₀¹, β₂¹).
    let idx = |l: usize, j: usize| match j {
        1 => 0,
        0 => 1 + 2 * l,
        _ => 2 + 2 * l,
    };
    let nt = 5;
    // `vⱼ`, the two regimes' sums about their own means over their weight.
    let v = |j: usize| {
        let about = |g: &[f64]| packed(g, j, j) - packed(g, 0, j).powi(2) / packed(g, 0, 0);
        (about(&stats) + about(&stats[dl..])) / (stats[0] + stats[dl])
    };
    // `Qₗ`'s entry, `z̄ₗ` read from the Gram's intercept row.
    let pulled = |g: &[f64], i: usize, j: usize| {
        let mean = |j: usize| packed(g, 0, j) / packed(g, 0, 0);
        let slope = if i == j && i > 0 { v(i) } else { 0.0 };
        ridge * (mean(i) * mean(j) + slope)
    };
    let mut a = vec![0.0; nt * nt];
    let mut h = vec![0.0; nt];
    for l in 0..k {
        let g = &stats[l * dl..];
        let b = &stats[l * dl + 6..];
        let om = 1.0 / var_in[l];
        for i in 0..m {
            let mut pull = 0.0;
            for j in 0..m {
                let q = pulled(g, i, j);
                a[idx(l, i) * nt + idx(l, j)] += om * (packed(g, i, j) + q);
                pull += q * centre[l * m + j];
            }
            h[idx(l, i)] += om * (b[i] + pull);
        }
    }
    let theta = crate::oracle::solve(&a, &h);
    for l in 0..k {
        for j in 0..m {
            let (g, w) = (coef[l * m + j], theta[idx(l, j)]);
            assert!((g - w).abs() < 1e-12 * (1.0 + w.abs()), "{l} {j}: {g} {w}");
        }
        // The variance: the residual sum at the solution, with the prior.
        let base = l * dl;
        let beta = &coef[l * m..(l + 1) * m];
        let mut rss = stats[base + 6 + m];
        for i in 0..m {
            rss -= 2.0 * beta[i] * stats[base + 6 + i];
            for j in 0..m {
                rss += beta[i] * packed(&stats[base..], i, j) * beta[j];
            }
        }
        let want = (rss + 2.0 * psi[l]) / (stats[base + 6 + m + 1] + 2.0);
        assert!((var[l] - want).abs() < 1e-12 * want, "{} {want}", var[l]);
    }
}

#[test]
fn the_seeding_recovers_two_regimes() {
    // 300 held rows of two well-separated regimes, then 2,700 online:
    // the fit is held to the simulation's parameters up to the regimes'
    // order, at a tolerance a few standard errors of 3,000 rows wide.
    let rows = two_regimes(3000, 1, 0.97);
    let mut m = Hmm::new(cfg(2, 1, sc(true, 0, vec![true, true], true), true)).unwrap();
    let mut right = 0usize;
    for (t, &(x, y, s)) in rows.iter().enumerate() {
        let step = m.step(&[x], &[Some(y)], 1.0, 1.0);
        if t >= 300 {
            let state = step.pred[4] as usize;
            right += usize::from(state == s);
        }
    }
    assert!(m.seeded());
    assert_eq!(m.solve_failures, 0);
    let (f0, f1) = (m.regime_fit(0).unwrap(), m.regime_fit(1).unwrap());
    let (lo, hi) = if f0[0] < f1[0] { (f0, f1) } else { (f1, f0) };
    let share = right.max(2700 - right) as f64 / 2700.0;
    assert!(share > 0.95, "{share}");
    for (got, want) in lo.iter().zip([-2.0, 1.0, 0.25]) {
        assert!((got - want).abs() < 0.1, "{lo:?}");
    }
    for (got, want) in hi.iter().zip([3.0, -0.5, 1.0]) {
        assert!((got - want).abs() < 0.15, "{hi:?}");
    }
}

#[test]
fn a_zero_weight_row_moves_nothing_but_the_decay() {
    let rows = two_regimes(400, 2, 0.95);
    let mut c = cfg(2, 1, sc(true, 1, vec![true, true, false], false), true);
    c.decay = Decay::Halflife(50.0);
    c.warm_rows = 100;
    let mut m = Hmm::new(c).unwrap();
    // A zero-weight first row: no 0/0 anywhere.
    let first = m.step(&[0.3], &[Some(1.0)], 1.0, 0.0);
    assert!(first.pred.iter().all(|v| v.is_nan()));
    for &(x, y, _) in &rows[..250] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.seeded());
    let before = m.clone();
    let step = m.step(&[0.5], &[Some(0.2)], 2.0, 0.0);
    assert!(step.pred.iter().all(|v| v.is_finite()));
    let (a, b) = (before.sw().unwrap(), m.sw().unwrap());
    assert_eq!(a.lags, b.lags);
    assert_eq!(a.coef, b.coef);
    assert_eq!(before.p, m.p);
    // `black_box`: as constants, `factor(2.0)` is folded at compile time, and the
    // platform's run-time `exp2` can differ from the folded value in the last bit.
    let lam = std::hint::black_box(Decay::Halflife(50.0)).factor(std::hint::black_box(2.0));
    assert_eq!(m.n_eff, before.n_eff * lam);
    assert!(b.rho_e.iter().chain(&b.rho_t).all(|v| v.is_finite()));
    // The prediction of the next row is the one `predict` gives with the
    // gap of both rows, to the bit within the read's rounding.
    for &(x, y, _) in &rows[250..] {
        let want = m.predict_with(&[x], &[Some(y)], 1.0);
        let got = m.step(&[x], &[Some(y)], 1.0, 1.0);
        assert_eq!(
            want.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_saved_state_continues_to_the_bit_at_every_stage() {
    let rows = two_regimes(500, 4, 0.95);
    let mut c = cfg(2, 1, sc(true, 2, vec![true, true, true, false], true), true);
    c.decay = Decay::Halflife(200.0);
    c.warm_rows = 150;
    let mut m = Hmm::new(c).unwrap();
    // Mid warm-up, a partial lag ring, just past the seeding, and online.
    for cut in [1usize, 2, 100, 152, 400] {
        let mut a = m.clone();
        let mut b = Hmm::restore(&m.state()).unwrap();
        for (t, &(x, y, _)) in rows.iter().enumerate().skip(cut).take(60) {
            let yv = (t % 17 != 0).then_some(y);
            let (sa, sb) = (a.step(&[x], &[yv], 1.0, 1.0), b.step(&[x], &[yv], 1.0, 1.0));
            assert_eq!(
                sa.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                sb.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(a, b);
        m = Hmm::new(m.cfg().clone()).unwrap();
        for &(x, y, _) in &rows[..cut] {
            m.step(&[x], &[Some(y)], 1.0, 1.0);
        }
    }
}

#[test]
fn clearing_the_lags_moves_nothing_else() {
    let rows = two_regimes(300, 6, 0.95);
    let mut c = cfg(2, 1, sc(true, 1, vec![true, true, true], true), true);
    c.warm_rows = 100;
    let mut m = Hmm::new(c).unwrap();
    for &(x, y, _) in &rows {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let mut cleared = m.clone();
    cleared.clear_lags();
    assert!(cleared.sw().unwrap().lags.is_empty());
    cleared
        .extras
        .as_deref_mut()
        .unwrap()
        .switching
        .as_deref_mut()
        .unwrap()
        .lags = m.sw().unwrap().lags.clone();
    assert_eq!(cleared, m);
    // The row after a break waits for its lag, and the one after reads.
    m.clear_lags();
    let s = m.step(&[0.1], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(s.withheld, crate::Reason::WarmRows);
    assert!(
        m.step(&[0.1], &[Some(1.0)], 1.0, 1.0)
            .pred
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn the_settings_are_refused_where_they_do_not_fit() {
    let refused = |c: HmmCfg, words: &str| {
        let e = Hmm::new(c).unwrap_err();
        assert!(e.contains(words), "{e}");
    };
    let mut c = sc(true, 0, vec![true, false], true);
    c.coefs = Some(vec![0.0, 1.0, 0.0, 2.0]);
    c.variances = Some(vec![1.0, 1.0]);
    refused(cfg(2, 1, c, true), "does not switch");
    let mut c = sc(true, 0, vec![true, true], false);
    c.coefs = Some(vec![0.0, 1.0, 0.0, 2.0]);
    c.variances = Some(vec![1.0, 2.0]);
    refused(cfg(2, 1, c, true), "variance does not switch");
    refused(
        cfg(2, 1, sc(true, 0, vec![true, true], true), false),
        "learn off",
    );
    refused(
        cfg(2, 0, sc(false, 0, vec![], true), true),
        "at least one term to regress on",
    );
    let mut c = sc(true, 0, vec![true, true], true);
    c.coefs = Some(vec![0.0; 3]);
    c.variances = Some(vec![1.0, 0.0]);
    let e = Hmm::new(cfg(2, 1, c, true)).unwrap_err();
    assert!(
        e.contains("coefs must hold") && e.contains("positive variance"),
        "{e}"
    );
    // No features: a mean that switches, as statsmodels' `trend="c"` alone.
    Hmm::new(cfg(2, 0, sc(true, 0, vec![true], true), true)).unwrap();
}

#[test]
fn the_state_is_bounded_by_its_shape() {
    // `K = 3`, ten regressors: Cappé's statistics are `K²·D`, with
    // the `K` counts of their rounding and the `m` origins, and `K³`.
    let bytes = SwitchingCfg::bytes(3, 10, 0, true, true).unwrap();
    let d = SwitchingCfg::stat_len(10) as u64;
    assert_eq!(bytes, 8 * (2 * 3 * 10 + 2 * 3 + 2 + 9 * d + 3 + 10 + 27));
    // Past the cap, refused at the call.
    let c = cfg(16, 40, sc(true, 0, vec![true; 41], true), true);
    let e = Hmm::new(c).unwrap_err();
    assert!(e.contains("bytes a group"), "{e}");
}

/// PLAN 1044: `covariance_prior` and `covariance_weight` are refused beside
/// a target, each by one message. The check of the matrix's size went on
/// past that refusal, and with no features it divided by 0.
#[test]
fn a_covariance_prior_beside_a_target_is_refused_once() {
    for d in [0, 1] {
        let plain = || cfg(3, d, sc(true, 1, vec![true; 2 + d], false), true);
        plain().validate().expect("without a covariance prior");
        for (prior, weight, param) in [
            (Some(vec![1.0]), None, "covariance_prior"),
            // Neither a scalar nor a matrix, which only a Gaussian state is told.
            (Some(vec![1.0; 5]), None, "covariance_prior"),
            (None, Some(4.0), "covariance_weight"),
        ] {
            let mut c = plain();
            let ex = c.extras.as_deref_mut().unwrap();
            ex.covariance_prior = prior;
            ex.covariance_weight = weight;
            let e = c.validate().expect_err("refused");
            assert_eq!(
                e,
                format!(
                    "hmm: {param} is a Gaussian state's parameter, and a model with a target has \
                     regimes of a regression instead. Leave {param} out, or leave the target out."
                )
            );
        }
    }
}

/// The start's pass over rows whose likeliest regime the chain cannot reach,
/// or can only with a mass far below the others': the expected statistics
/// and transitions are those of every path of the chain, each path's
/// likelihood a logarithm, and so is the evidence. A row's densities read
/// about the largest of them left 0 for a regime 745 nats below, whose mass
/// is a double all the same.
#[test]
fn the_starts_pass_reads_rows_likeliest_where_the_chain_cannot_go() {
    // No way into the third regime, whose prior mass the uniform start has.
    // Its row leads out of it, or stays: a chain that stays is far likelier
    // there from its end back than where the chain is.
    let leads_out = vec![6.0, 4.0, 0.0, 3.0, 7.0, 0.0, 5.0, 5.0, 0.0];
    let stays = vec![6.0, 4.0, 0.0, 3.0, 7.0, 0.0, 0.0, 0.0, 10.0];
    // The counts, the regimes' means and the rows.
    let mut cases = Vec::new();
    for third in [26.0, 30.0, 38.0, 39.0, 60.0, 1e3] {
        for (counts, ys) in [
            (&leads_out, vec![third]),
            (&leads_out, vec![0.2, third, 0.5]),
            (&leads_out, vec![third, third - 0.4, third]),
            (&leads_out, vec![third; 6]),
            (&stays, vec![0.2, 0.58 * third, 0.58 * third, 0.58 * third]),
            (&stays, vec![0.2, third, third, 0.5]),
        ] {
            cases.push((counts.clone(), vec![0.0, 1.0, third], ys));
        }
    }
    // Two regimes that take turns, always and all but always: the regime the
    // third row is likeliest in is reached, by a mass that is all but none.
    let two = vec![0.0, 40.0];
    let turns = vec![0.0, 10.0, 10.0, 0.0];
    cases.push((turns, two.clone(), vec![25.73, 39.95, 29.5, 14.0]));
    let nearly = vec![1e-108, 1.0, 1.0, 1e-250];
    cases.push((nearly, two.clone(), vec![32.9, 40.9, 35.6]));
    let nearly = vec![1e-159, 1.0, 1.0, 1e-250];
    cases.push((nearly, two, vec![34.9, 38.7, 29.2, 33.8, 30.3]));
    for (counts, coef, ys) in cases {
        let k = coef.len();
        // An intercept alone, unit variances.
        let mut c = cfg(k, 0, sc(true, 0, vec![true], false), true);
        c.transition_prior = 0.0;
        let var = vec![1.0; k];
        let mut m = Hmm::new(c).unwrap();
        m.a.clone_from(&counts);
        let n = ys.len();
        let rows: Vec<Row> = ys
            .iter()
            .enumerate()
            .map(|(t, y)| (vec![1.0], *y, 1.0 + 0.5 * t as f64))
            .collect();
        let pi = m.transition();
        let dl = SwitchingCfg::stat_len(1);
        // Every path `s(0) .. s(n)` in base `k`, `s(0)` the start.
        let path = |code: usize, t: usize| code / k.pow(t as u32) % k;
        let logs: Vec<f64> = (0..k.pow(n as u32 + 1))
            .map(|code| {
                let start = -(k as f64).ln();
                (0..n).fold(start, |sum, t| {
                    let l = path(code, t + 1);
                    // About the first regime's density, at mean 0.
                    let density = coef[l] * (ys[t] - 0.5 * coef[l]);
                    sum + pi[path(code, t) * k + l].ln() + density
                })
            })
            .collect();
        let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logs.iter().map(|v| (v - top).exp()).sum();
        let (mut want_s, mut want_t) = (vec![0.0; k * dl], vec![0.0; k * k]);
        for (code, v) in logs.iter().enumerate() {
            let share = (v - top).exp() / total;
            for (t, (z, y, w)) in rows.iter().enumerate() {
                let l = path(code, t + 1);
                add_stat(&mut want_s[l * dl..(l + 1) * dl], z, *y, w * share);
                want_t[path(code, t) * k + l] += w * share;
            }
        }
        let what = format!("{counts:?} {coef:?} {ys:?}");
        let (mut stats, mut trans) = (vec![0.0; k * dl], vec![0.0; k * k]);
        let ll = m
            .sw_forward_backward(
                &held(&rows),
                &coef,
                &var,
                (0.0, &NO_ORIGIN),
                &mut stats,
                &mut trans,
            )
            .unwrap_or_else(|| panic!("{what}: no evidence"));
        let first = |y: &f64| -0.5 * ((2.0 * std::f64::consts::PI).ln() + y * y);
        let want = top + total.ln() + ys.iter().map(first).sum::<f64>();
        assert!(
            (ll - want).abs() <= 1e-12 * want.abs(),
            "{what}: {ll} {want}"
        );
        // `rel`'s maximum passes over a NaN.
        assert!(
            stats.iter().chain(&trans).all(|v| v.is_finite()),
            "{what}: {stats:?} {trans:?}"
        );
        assert!(rel(&stats, &want_s) < 1e-11, "{what}: {stats:?} {want_s:?}");
        assert!(rel(&trans, &want_t) < 1e-11, "{what}: {trans:?} {want_t:?}");
    }
}

/// The pass gives up where a row has no density, or one that is no number,
/// and at no row that has one.
#[test]
fn the_starts_pass_gives_up_only_where_a_row_has_no_density() {
    let m = Hmm::new(cfg(2, 0, sc(true, 0, vec![true], false), true)).unwrap();
    let dl = SwitchingCfg::stat_len(1);
    let pass = |ys: &[f64], coef: [f64; 2]| {
        let rows: Vec<Row> = ys.iter().map(|&y| (vec![1.0], y, 1.0)).collect();
        let (mut stats, mut trans) = (vec![0.0; 2 * dl], vec![0.0; 4]);
        m.sw_forward_backward(
            &held(&rows),
            &coef,
            &[1.0; 2],
            (0.0, &NO_ORIGIN),
            &mut stats,
            &mut trans,
        )
    };
    assert!(pass(&[0.5, 1e150], [0.0, 1.0]).is_some_and(f64::is_finite));
    let far = pass(&[0.5, 1e200], [0.0, 1.0]);
    assert_eq!(far, None, "its square is no double");
    // At the last row, and at one with a row after it.
    for ys in [&[0.5][..], &[0.5, 0.5]] {
        assert_eq!(pass(ys, [0.0, f64::NAN]), None, "{ys:?}");
    }
}

/// Scaling every row's weight by any positive constant `c` leaves the
/// switching HMM's seeded fit, online updates, transition matrix, predictions,
/// and save/load continuation invariant (`precision_prior`, `prior_rows`, and
/// `transition_prior` all scale with `own_size`).
#[test]
fn weight_scale_invariance_holds_across_seeding_online_learning_and_restore() {
    let make_rows = |n: usize| -> Vec<(Vec<f64>, Option<f64>, f64, f64)> {
        let mut s = 42u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut reg = 0usize;
        let mut prev_y = 0.0;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i % 15 == 7 {
                reg = 1 - reg;
            }
            let x = next();
            let eps = 0.25 * next();
            let y = if i == 32 {
                None
            } else {
                let v = if reg == 0 {
                    1.0 + 2.0 * x + 0.3 * prev_y + eps
                } else {
                    -1.5 - 1.2 * x - 0.2 * prev_y + 2.0 * eps
                };
                prev_y = v;
                Some(v)
            };
            // Varying row weights so `own_size` exercises its running mean.
            let w = 0.6 + 0.4 * f64::from((i as u32) % 4);
            let d = if i == 40 { 3.0 } else { 1.0 };
            out.push((vec![x], y, d, w));
        }
        out
    };

    let rows = make_rows(60);

    // 1. Warmup + batch EM seeding + online learning (with decay, lag, and
    // non-trivial precision_prior, prior_rows, transition_prior).
    let build_warmup = || {
        let mut c = cfg(2, 1, sc(true, 1, vec![true, true, true], true), true);
        c.decay = crate::Decay::Halflife(20.0);
        c.warm_rows = 24;
        c.min_weight = 0.0;
        c.precision_prior = 0.5;
        c.prior_rows = Some(2.0);
        c.transition_prior = 3.0;
        Hmm::new(c).unwrap()
    };

    // 2. Given initial parameters + online learning (pre-seeded path).
    let build_given = || {
        let mut sw = sc(true, 1, vec![true, true, true], true);
        sw.coefs = Some(vec![0.8, 1.8, 0.2, -1.2, -1.0, -0.1]);
        sw.variances = Some(vec![0.1, 0.4]);
        let mut c = cfg(2, 1, sw, true);
        c.decay = crate::Decay::Halflife(20.0);
        c.min_weight = 0.0;
        c.precision_prior = 0.5;
        c.prior_rows = Some(2.0);
        c.transition_prior = 3.0;
        Hmm::new(c).unwrap()
    };

    for (label, builder) in [
        ("warmup", build_warmup as fn() -> Hmm),
        ("given", build_given as fn() -> Hmm),
    ] {
        let run = |scale: f64, split: Option<usize>| {
            let mut m = builder();
            let mut preds = Vec::with_capacity(rows.len());
            for (i, (x, y, d, w)) in rows.iter().enumerate() {
                if split == Some(i) {
                    let bytes = m.state();
                    m = Hmm::restore(&bytes).unwrap();
                }
                let step = m.step(x, &[*y], *d, w * scale);
                preds.push(step.pred);
            }
            (m, preds)
        };

        let (base_m, base_preds) = run(1.0, None);
        // Verify `own_size` matches the exact decayed mean weight over rows
        // with a finite target and populated lag (`order = 1`).
        let decay = crate::Decay::Halflife(20.0);
        let (mut num, mut den) = (0.0, 0.0);
        let mut prev_ok = false;
        for (_, y, d, w) in &rows {
            let lam = decay.factor(*d);
            num *= lam;
            den *= lam;
            if prev_ok && y.is_some() {
                num += *w;
                den += 1.0;
            }
            prev_ok = y.is_some();
        }
        let want_own = num / den;
        let got_own = base_m.sw().unwrap().own_size;
        assert!(
            (got_own - want_own).abs() < 1e-12,
            "{label}: own_size={got_own} vs exact decayed mean {want_own}"
        );
        for scale in [1e-6, 1e6, 2f64.powi(-20), 2f64.powi(20)] {
            let (m, preds) = run(scale, Some(35));
            let tol = if scale.log2().fract() == 0.0 {
                1e-12
            } else {
                1e-10
            };
            assert!(
                rel(&m.sw().unwrap().coef, &base_m.sw().unwrap().coef) < tol,
                "{label} scale={scale:e}: coef mismatch"
            );
            assert!(
                rel(&m.sw().unwrap().var, &base_m.sw().unwrap().var) < tol,
                "{label} scale={scale:e}: var mismatch"
            );
            assert!(
                rel(&m.transition(), &base_m.transition()) < tol,
                "{label} scale={scale:e}: transition mismatch"
            );
            for (i, (got, want)) in preds.iter().zip(&base_preds).enumerate() {
                assert_eq!(got.len(), want.len());
                for (j, (g, w)) in got.iter().zip(want).enumerate() {
                    if w.is_nan() {
                        assert!(
                            g.is_nan(),
                            "{label} scale={scale:e} row {i}[{j}]: {g} vs NaN"
                        );
                    } else {
                        assert!(
                            (g - w).abs() <= tol * (1.0 + w.abs()),
                            "{label} scale={scale:e} row {i}[{j}]: got {g}, want {w}"
                        );
                    }
                }
            }
        }
    }

    // Unit-weight stream omits `own_size` from serialized state; non-unit stream
    // writes it and restores cleanly (and legacy bytes without `own_size` default to 1.0).
    let mut unit_m = build_given();
    let mut scaled_m = build_given();
    for (x, y, d, _) in rows.iter().take(10) {
        unit_m.step(x, &[*y], *d, 1.0);
        scaled_m.step(x, &[*y], *d, 1e-6);
    }
    let unit_state = unit_m.state();
    let scaled_state = scaled_m.state();
    let unit_bytes = rmp_serde::to_vec_named(&unit_state).unwrap();
    let scaled_bytes = rmp_serde::to_vec_named(&scaled_state).unwrap();
    assert!(
        !unit_bytes.windows(8).any(|w| w == b"own_size"),
        "unit-weight state should omit own_size"
    );
    assert!(
        scaled_bytes.windows(8).any(|w| w == b"own_size"),
        "scaled-weight state must serialize own_size"
    );
    let restored_unit = Hmm::restore(&rmp_serde::from_slice(&unit_bytes).unwrap()).unwrap();
    assert_eq!(restored_unit.sw().unwrap().own_size, 1.0);
    let restored_scaled = Hmm::restore(&rmp_serde::from_slice(&scaled_bytes).unwrap()).unwrap();
    assert!((restored_scaled.sw().unwrap().own_size - 1e-6).abs() < 1e-18);
}
