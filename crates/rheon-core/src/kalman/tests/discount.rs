//! Discount form for `coef_half_life`, additive `q * D`, exact OU reversion,
//! clock-only ageing across null targets, and `withheld_reason` coverage
//! (review 2026-12-11, TS-01, RUN-10, GAP2-05 (c)).

use super::*;
use crate::model::{OnlineModel, Reason};
use crate::rls::{Rls, RlsCfg};

fn discount_cfg(k: usize, h: f64, p0: f64) -> KalmanCfg {
    KalmanCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![h],
        q: None,
        obs_var: Some(1.0),
        p0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

/// Irregular clock steps `[0.2, 1.0, 3.0, 25.0]`: under a wide prior `p0`,
/// `kalman(coef_half_life=h)` matches exponentially-weighted least squares
/// (weights `w_s * 2^(-(T - t_s) / h)`) to `< 1e-9` and matches `rls(half_life=h)`
/// to rounding, in both `Covariance` and `SquareRoot` forms.
#[test]
fn discount_matches_ew_wls_and_rls_on_irregular_clock() {
    let h = 50.0;
    let p0 = 1e6;
    let steps = [0.2, 1.0, 3.0, 25.0];
    let n = 160;
    let mut s = 1211u64;
    let mut rows = Vec::with_capacity(n);
    let mut t = 0.0f64;
    for i in 0..n {
        let d = if i == 0 {
            0.0
        } else {
            steps[(i - 1) % steps.len()]
        };
        t += d;
        let x = [lcg(&mut s) * 1.5 + 0.3, lcg(&mut s) * 0.8 - 0.4];
        let drift = 0.5 * (t / 400.0).sin();
        let y = 1.2 + (2.0 + drift) * x[0] - (1.0 - drift) * x[1] + 0.25 * lcg(&mut s);
        let w = 0.5 + (lcg(&mut s) + 1.0);
        rows.push((t, d, x, y, w));
    }
    let t_end = rows.last().unwrap().0;
    let k = 3;
    let mut gram = vec![0.0; k * k];
    let mut rhs = vec![0.0; k];
    for &(ti, _, x, y, w) in &rows {
        let wt = w * (-((t_end - ti) / h)).exp2();
        let z = [1.0, x[0], x[1]];
        for a in 0..k {
            rhs[a] += wt * z[a] * y;
            for b in 0..k {
                gram[a * k + b] += wt * z[a] * z[b];
            }
        }
    }
    let want_wls = crate::oracle::solve(&gram, &rhs);

    // Exact RLS with the same half-life and matching initial prior `delta = 1 / p0`.
    // Use `calibrated_noise = false` for exact `p0` identity with RLS's `1 / delta`
    // (under `calibrated_noise = true` the initial prior is `p0 / w_0`, which still
    // agrees with EW-WLS under wide `p0 = 1e6`).
    let mut rls = Rls::new(RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(h),
        delta: 1.0 / p0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    })
    .unwrap();
    for &(_, d, x, y, w) in &rows {
        rls.step(&x, &[Some(y)], d, w);
    }
    let want_rls = rls.coefficients()[0].clone();

    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        for calibrated in [false, true] {
            let mut c = discount_cfg(2, h, p0);
            c.calibrated_noise = calibrated;
            let mut m = Kalman::new(c).unwrap().with_covariance_form(form).unwrap();
            for &(_, d, x, y, w) in &rows {
                m.step(&x, &[Some(y)], d, w);
            }
            let got = m.coefficients()[0].clone();
            for i in 0..k {
                let err_wls = (got[i] - want_wls[i]).abs() / (1.0 + want_wls[i].abs());
                assert!(
                    err_wls < 1e-9,
                    "{form:?} cal={calibrated} slot {i}: got={} want_wls={} err={err_wls:e}",
                    got[i],
                    want_wls[i]
                );
                let err_rls = (got[i] - want_rls[i]).abs() / (1.0 + want_rls[i].abs());
                assert!(
                    err_rls < 1e-9,
                    "{form:?} cal={calibrated} slot {i}: got={} want_rls={} err={err_rls:e}",
                    got[i],
                    want_rls[i]
                );
            }
        }
    }
}

/// Information kept across a gap `D` in `[0.1 h, 5 h]` is `2^(-D/h)` before the
/// `p0` cap binds, and caps cleanly at `p0` (never past `p0`) once the cap binds.
#[test]
fn information_kept_across_a_gap_is_two_to_the_minus_d_over_h() {
    let h = 50.0;
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        for standardize in [false, true] {
            for p0 in [100.0, 0.05] {
                let mut c = discount_cfg(2, h, p0);
                c.standardize = standardize;
                c.obs_var = None;
                let mut base = Kalman::new(c).unwrap().with_covariance_form(form).unwrap();
                let mut s = 77u64;
                for i in 0..400 {
                    let x = [lcg(&mut s), lcg(&mut s)];
                    let y = 1.0 + 2.0 * x[0] - x[1] + 0.3 * lcg(&mut s);
                    base.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                }
                let before = base.current_diagonal(0);
                for frac in [0.1, 0.5, 1.0, 2.0, 5.0] {
                    let gap = frac * h;
                    let mut m = base.clone();
                    // Weight 0 leaves standardization moments fixed so current-coordinate
                    // variances isolate the discount step and p0 cap exactly.
                    m.step(&[0.0, 0.0], &[None], gap, 0.0);
                    let after = m.current_diagonal(0);
                    for i in 0..3 {
                        let expected_var = (before[i] * (gap / h).exp2()).min(p0);
                        let rel = (after[i] - expected_var).abs() / expected_var.max(1e-12);
                        assert!(
                            rel < 1e-10,
                            "{form:?} std={standardize} p0={p0} gap={gap} slot {i}: \
                             before={} after={} expected={expected_var}",
                            before[i],
                            after[i]
                        );
                        assert!(
                            after[i] <= p0 * (1.0 + 1e-12),
                            "{form:?} std={standardize} p0={p0} gap={gap} slot {i}: \
                             exceeded p0 ({} > {p0})",
                            after[i]
                        );
                        // Uncapped: information kept = (1/after) / (1/before) = 2^(-gap/h).
                        if before[i] * (gap / h).exp2() < p0 * 0.999 {
                            let info_kept = before[i] / after[i];
                            let want = (-gap / h).exp2();
                            assert!(
                                (info_kept - want).abs() < 1e-11,
                                "info_kept={info_kept} want={want}"
                            );
                        }
                    }
                    // Weight 1 with null target also keeps exact 2^(-gap/h) information in
                    // original coefficient units whenever uncapped.
                    if p0 > 10.0 {
                        let before_orig = base.coef_variance_of(0);
                        let mut m1 = base.clone();
                        m1.step(&[0.0, 0.0], &[None], gap, 1.0);
                        let after_orig = m1.coef_variance_of(0);
                        for i in 0..3 {
                            let info_kept = before_orig[i] / after_orig[i];
                            let want = (-gap / h).exp2();
                            assert!(
                                (info_kept - want).abs() < 1e-10,
                                "{form:?} std={standardize} orig gap={gap} slot {i}: \
                                 info_kept={info_kept} want={want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Hard Rule 9: a gap `D` split by zero-weight rows produces the exact same
/// state and predictions as the gap whole — under `coef_half_life` (uncapped
/// and crossing the `p0` cap), explicit `q` random walk, and explicit `q` with
/// `revert_half_life`, in both covariance forms.
#[test]
fn a_gap_split_by_zero_weight_rows_matches_the_gap_whole() {
    let cases: Vec<(&str, KalmanCfg, f64)> = vec![
        ("discount uncapped", discount_cfg(2, 50.0, 100.0), 30.0),
        ("discount crossing cap", discount_cfg(2, 50.0, 0.1), 80.0),
        (
            "discount std crossing cap",
            KalmanCfg {
                standardize: true,
                obs_var: None,
                ..discount_cfg(2, 50.0, 0.1)
            },
            80.0,
        ),
        (
            "explicit q walk",
            KalmanCfg {
                half_life: Vec::new(),
                q: Some(vec![1e-3, 2e-3, 3e-3]),
                ..discount_cfg(2, 50.0, 1.0)
            },
            40.0,
        ),
        (
            "explicit q revert OU",
            KalmanCfg {
                half_life: Vec::new(),
                q: Some(vec![1e-3, 2e-3, 3e-3]),
                revert_half_life: vec![f64::INFINITY, 25.0, 60.0],
                ..discount_cfg(2, 50.0, 1.0)
            },
            40.0,
        ),
    ];
    for (name, c, gap) in cases {
        for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
            let mut base = Kalman::new(c.clone())
                .unwrap()
                .with_covariance_form(form)
                .unwrap();
            let mut s = 909u64;
            for i in 0..80 {
                let x = [lcg(&mut s) + 0.5, 2.0 * lcg(&mut s) - 0.3];
                let y = 1.0 + 2.0 * x[0] - x[1] + 0.2 * lcg(&mut s);
                base.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let x_next = [0.7, -0.4];
            let y_next = 2.5;
            let mut whole = base.clone();
            let p_whole = whole.step(&x_next, &[Some(y_next)], gap, 1.0).pred[0];

            let mut split = base.clone();
            let parts = [0.15 * gap, 0.35 * gap, 0.2 * gap, 0.3 * gap];
            for &dp in &parts[..parts.len() - 1] {
                split.step(&[10.0, -10.0], &[Some(1e6)], dp, 0.0);
            }
            let p_split = split
                .step(&x_next, &[Some(y_next)], *parts.last().unwrap(), 1.0)
                .pred[0];
            assert!(
                (p_whole - p_split).abs() <= 1e-11 * (1.0 + p_whole.abs()),
                "{name} {form:?}: pred whole={p_whole} split={p_split}"
            );
            for (a, b) in whole.coefficients()[0].iter().zip(&split.coefficients()[0]) {
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                    "{name} {form:?}: coef {a} vs {b}"
                );
            }
            let (pw, ps) = (whole.cov(0), split.cov(0));
            for (i, (a, b)) in pw.iter().zip(ps.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                    "{name} {form:?}: cov[{i}] {a} vs {b}"
                );
            }
        }
    }
}

/// RUN-10: a run of 25 and 50 consecutive null-target rows (`d = 1`) equals a
/// single clock gap of 25 and 50, under both `coef_half_life` and explicit `q`.
#[test]
fn a_run_of_null_targets_equals_a_clock_gap_of_the_same_length() {
    for &n_nulls in &[25usize, 50] {
        for (name, c) in [
            ("discount", discount_cfg(2, 50.0, 2.0)),
            (
                "explicit q",
                KalmanCfg {
                    half_life: Vec::new(),
                    q: Some(vec![1e-3, 2e-3, 3e-3]),
                    ..discount_cfg(2, 50.0, 2.0)
                },
            ),
            (
                "explicit q OU",
                KalmanCfg {
                    half_life: Vec::new(),
                    q: Some(vec![1e-3, 2e-3, 3e-3]),
                    revert_half_life: vec![f64::INFINITY, 20.0, 40.0],
                    ..discount_cfg(2, 50.0, 2.0)
                },
            ),
        ] {
            let mut base = Kalman::new(c).unwrap();
            let mut s = 515u64;
            for i in 0..80 {
                let x = [lcg(&mut s), lcg(&mut s)];
                let y = 1.0 + 1.5 * x[0] - 0.7 * x[1] + 0.2 * lcg(&mut s);
                base.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let x_after = [0.6, -0.3];
            let y_after = 2.0;

            let mut by_gap = base.clone();
            let p_gap = by_gap
                .step(&x_after, &[Some(y_after)], (n_nulls + 1) as f64, 1.0)
                .pred[0];

            let mut by_nulls = base.clone();
            for _ in 0..n_nulls {
                by_nulls.step(&[0.2, -0.1], &[None], 1.0, 1.0);
            }
            let p_nulls = by_nulls.step(&x_after, &[Some(y_after)], 1.0, 1.0).pred[0];

            assert!(
                (p_gap - p_nulls).abs() <= 1e-11 * (1.0 + p_gap.abs()),
                "{name} n_nulls={n_nulls}: pred gap={p_gap} nulls={p_nulls}"
            );
            for (a, b) in by_gap.coefficients()[0]
                .iter()
                .zip(&by_nulls.coefficients()[0])
            {
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                    "{name} n_nulls={n_nulls}: coef {a} vs {b}"
                );
            }
            for (a, b) in by_gap.cov(0).iter().zip(by_nulls.cov(0).iter()) {
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                    "{name} n_nulls={n_nulls}: cov {a} vs {b}"
                );
            }
            if name == "discount" {
                let mut before_nulls = base.clone();
                let v_before = before_nulls.current_diagonal(0);
                for _ in 0..n_nulls {
                    before_nulls.step(&[0.2, -0.1], &[None], 1.0, 1.0);
                }
                let v_after = before_nulls.current_diagonal(0);
                let want = (-(n_nulls as f64) / 50.0).exp2();
                for i in 0..3 {
                    let info_kept = v_before[i] / v_after[i];
                    assert!(
                        (info_kept - want).abs() <= 1e-10,
                        "RUN-10 n_nulls={n_nulls} slot {i}: info_kept={info_kept} want={want}"
                    );
                }
            }
        }
    }
}

/// After a silence of 50 (and 500) half-lives, `P`'s diagonal equals `p0` and
/// never exceeds `p0` or overflows.
#[test]
fn after_fifty_half_lives_of_silence_p_settles_at_p0() {
    let h = 20.0;
    let p0 = 1.5;
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        for silence_hl in [50.0, 500.0] {
            let mut c = discount_cfg(2, h, p0);
            c.obs_var = None;
            let mut m = Kalman::new(c).unwrap().with_covariance_form(form).unwrap();
            let mut s = 313u64;
            for i in 0..150 {
                let x = [lcg(&mut s), lcg(&mut s)];
                let y = 1.0 + 2.0 * x[0] - x[1] + 0.2 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            m.step(&[0.0, 0.0], &[None], silence_hl * h, 1.0);
            let diag = m.current_diagonal(0);
            for (i, &v) in diag.iter().enumerate() {
                assert!(
                    v.is_finite() && (v - p0).abs() <= 1e-11 * p0,
                    "{form:?} silence={silence_hl}h slot {i}: diag={v} expected {p0}"
                );
            }
            assert!(m.cov(0).iter().all(|v| v.is_finite()));
        }
    }
}

/// Explicit `q` adds `q * D` for random-walk slots and exact Ornstein-Uhlenbeck
/// variance `q * (1 - phi^(2D)) / (1 - phi^2)` for reverting slots — matching a
/// direct Kalman recursion on irregular clocks, and matching `q * D` in the
/// limit `revert_half_life -> inf`, on both linear and nonlinear (EKF/UKF) paths.
#[test]
fn explicit_q_is_additive_q_times_d_and_ou_for_reverting_slots() {
    let q = [1e-3, 4e-3, 9e-3];
    let rev = [f64::INFINITY, 15.0, 60.0];
    let r_obs = 0.25;
    let p0 = 2.0;
    let mut c = discount_cfg(2, f64::INFINITY, p0);
    c.half_life = Vec::new();
    c.q = Some(q.to_vec());
    c.obs_var = Some(r_obs);
    c.revert_half_life = rev.to_vec();
    c.calibrated_noise = false;

    let mut m = Kalman::new(c).unwrap();
    let k = 3;
    let mut b = vec![0.0; k];
    let mut p = vec![0.0; k * k];
    for i in 0..k {
        p[i * k + i] = p0 * r_obs;
    }

    let steps: [f64; 8] = [0.0, 0.25, 1.0, 4.5, 0.5, 12.0, 1.0, 2.5];
    let mut s = 808u64;
    for t in 0..80 {
        let d = if t == 0 {
            0.0
        } else {
            steps[t % steps.len()].max(0.25)
        };
        let x = [lcg(&mut s) * 1.5, lcg(&mut s) * 0.9];
        let y = (t % 5 != 2).then(|| 0.8 + 1.5 * x[0] - 0.6 * x[1] + 0.3 * lcg(&mut s));
        let w = if t % 9 == 4 { 0.0 } else { 1.0 };

        // Hand-written OU transition on every row.
        let phi: Vec<f64> = rev
            .iter()
            .map(|&rh| {
                if rh.is_infinite() || d == 0.0 {
                    1.0
                } else {
                    (-d / rh).exp2()
                }
            })
            .collect();
        for i in 0..k {
            b[i] *= phi[i];
        }
        for i in 0..k {
            for j in 0..k {
                p[i * k + j] *= phi[i] * phi[j];
            }
        }
        for i in 0..k {
            let factor = if d == 0.0 {
                0.0
            } else if rev[i].is_infinite() {
                d
            } else {
                let a = 2.0 * std::f64::consts::LN_2 / rev[i];
                (-(-a * d).exp_m1()) / (-(-a).exp_m1())
            };
            p[i * k + i] += q[i] * factor;
        }
        let z = [1.0, x[0], x[1]];
        let pred_ref = if t > 0 {
            z.iter().zip(&b).map(|(zi, bi)| zi * bi).sum::<f64>()
        } else {
            f64::NAN
        };
        let got = m.step(&x, &[y], d, w);
        if pred_ref.is_finite() {
            assert!(
                (got.pred[0] - pred_ref).abs() <= 1e-12 * (1.0 + pred_ref.abs()),
                "row {t}: pred {} vs {pred_ref}",
                got.pred[0]
            );
        }
        if let (Some(yv), true) = (y, w > 0.0) {
            let pz: Vec<f64> = (0..k)
                .map(|i| (0..k).map(|j| p[i * k + j] * z[j]).sum())
                .collect();
            let s_inn: f64 = z.iter().zip(&pz).map(|(a, b)| a * b).sum::<f64>() + r_obs / w;
            let e = yv - z.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>();
            for i in 0..k {
                b[i] += pz[i] / s_inn * e;
                for j in 0..k {
                    p[i * k + j] -= pz[i] * pz[j] / s_inn;
                }
            }
        }
        for (i, (&gp, &wp)) in m.cov(0).iter().zip(&p).enumerate() {
            assert!(
                (gp - wp).abs() <= 1e-12 * (1.0 + wp.abs()),
                "row {t} cov[{i}]: {gp} vs {wp}"
            );
        }
    }

    // Nonlinear (EKF and UKF): split gap equals whole gap under explicit q + OU reversion.
    for filter in [KalmanFilter::Ekf, KalmanFilter::Ukf] {
        let mut nl = discount_cfg(2, f64::INFINITY, 0.5);
        nl.half_life = Vec::new();
        nl.q = Some(vec![1e-3, 2e-3, 1e-3]);
        nl.obs_var = None;
        nl.revert_half_life = vec![f64::INFINITY, 25.0, 50.0];
        nl.obs = KalmanObs {
            family: KalmanFamily::Poisson,
            link: KalmanLink::Log,
            filter,
            ..KalmanObs::default()
        };
        let mut base = Kalman::new(nl).unwrap();
        let mut rng = 42u64;
        for i in 0..30 {
            let x = [0.3 * lcg(&mut rng), 0.3 * lcg(&mut rng)];
            let y = Some((2.0 + (i % 4) as f64).max(0.0));
            base.step(&x, &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let mut whole = base.clone();
        let p_w = whole.step(&[0.2, -0.1], &[Some(3.0)], 20.0, 1.0).pred[0];
        let mut split = base.clone();
        split.step(&[0.5, 0.5], &[None], 7.0, 1.0);
        split.step(&[-0.5, 0.2], &[Some(99.0)], 5.0, 0.0);
        let p_s = split.step(&[0.2, -0.1], &[Some(3.0)], 8.0, 1.0).pred[0];
        assert!(
            (p_w - p_s).abs() <= 1e-11 * (1.0 + p_w.abs()),
            "{filter:?}: pred whole={p_w} split={p_s}"
        );
        for (a, b) in whole.cov(0).iter().zip(split.cov(0).iter()) {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                "{filter:?}: cov {a} vs {b}"
            );
        }
    }
}

/// GAP2-05 (c): `revert_half_life <= 1e-3` on clock steps never emits a null
/// prediction with `Reason::None` after row 0 — whether `coef_half_life` is
/// finite, `inf`, or `q` is positive or zero.
#[test]
fn gap2_05_tiny_revert_half_life_never_leaves_a_null_prediction_without_a_reason() {
    let cfgs: Vec<(&str, KalmanCfg)> = vec![
        (
            "finite coef_half_life",
            KalmanCfg {
                standardize: true,
                obs_var: None,
                revert_half_life: vec![1e-3],
                ..discount_cfg(2, 50.0, 1.0)
            },
        ),
        (
            "infinite coef_half_life",
            KalmanCfg {
                standardize: true,
                obs_var: None,
                revert_half_life: vec![1e-3],
                ..discount_cfg(2, f64::INFINITY, 1.0)
            },
        ),
        (
            "positive q",
            KalmanCfg {
                standardize: true,
                obs_var: None,
                half_life: Vec::new(),
                q: Some(vec![1e-3; 3]),
                revert_half_life: vec![1e-3],
                ..discount_cfg(2, f64::INFINITY, 1.0)
            },
        ),
        (
            "zero q",
            KalmanCfg {
                standardize: true,
                obs_var: None,
                half_life: Vec::new(),
                q: Some(vec![0.0; 3]),
                revert_half_life: vec![1e-3],
                ..discount_cfg(2, f64::INFINITY, 1.0)
            },
        ),
    ];
    for (name, c) in cfgs {
        let mut m = Kalman::new(c).unwrap();
        let mut s = 600u64;
        for t in 0..40 {
            let x = [lcg(&mut s), lcg(&mut s)];
            let y = 1.0 + 2.0 * x[0] - x[1] + 0.2 * lcg(&mut s);
            let d = if t == 0 { 0.0 } else { 1.0 };
            let pr = m.predict(&x, d);
            let st = m.step(&x, &[Some(y)], d, 1.0);
            if t > 0 {
                if st.pred[0].is_nan() {
                    assert_ne!(
                        st.withheld,
                        Reason::None,
                        "{name} row {t}: step emitted NaN pred with Reason::None"
                    );
                }
                if pr.pred[0].is_nan() {
                    assert_ne!(
                        pr.withheld,
                        Reason::None,
                        "{name} row {t}: predict emitted NaN pred with Reason::None"
                    );
                }
            }
        }
    }
}

/// Correlated features (`rho = 0.9`) with per-slot `coef_half_life = [inf, 30, inf]`
/// and `emit_smoothed_se = true`: smoothed variances stay finite and non-negative
/// on every emitted row and tail row.
#[test]
fn per_slot_discount_smoother_keeps_positive_variances_on_correlated_features() {
    let mut c = discount_cfg(2, 30.0, 1.0);
    c.half_life = vec![f64::INFINITY, 30.0, f64::INFINITY];
    c.obs_var = Some(0.25);
    c.standardize = false;
    let mut m = Kalman::new(c).unwrap().with_smoother(25, true).unwrap();
    let mut s = 42u64;
    let mut emitted = 0usize;
    for t in 0..250 {
        let x0 = lcg(&mut s);
        let x1 = 0.9 * x0 + (1.0 - 0.81f64).sqrt() * lcg(&mut s);
        let b1 = 2.0 + (t as f64 / 40.0).sin();
        let y = 1.0 + b1 * x0 - 1.5 * x1 + 0.5 * lcg(&mut s);
        m.step(&[x0, x1], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        if let Some(sm) = m.smoothed()
            && sm.emitted[0]
        {
            emitted += 1;
            for (slot, &v) in sm.var.iter().enumerate() {
                assert!(
                    v.is_finite() && v >= 0.0,
                    "row {t} slot {slot}: invalid smoothed variance {v}"
                );
            }
        }
    }
    assert!(emitted > 200, "emitted {emitted}");
    for row in m.smoothed_tail().unwrap() {
        for (slot, &v) in row.var.iter().enumerate() {
            assert!(
                v.is_finite() && v >= 0.0,
                "tail slot {slot}: invalid smoothed variance {v}"
            );
        }
    }
}
