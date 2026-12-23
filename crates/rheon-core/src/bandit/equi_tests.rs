use super::*;
use crate::oracle;

fn equi_cfg(policy: BanditPolicy) -> BanditCfg {
    BanditCfg {
        n_features: 3,
        n_arms: 4,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        policy,
        alpha: 1.0,
        epsilon: 0.1,
        ridge: 1.0,
        min_weight: 0.0,
        seed: 7,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        alpha_auto: policy == BanditPolicy::Linucb,
        scale_free: true,
        confidence: None,
    }
}

fn sample_x(t: usize) -> [f64; 3] {
    [
        ((t * 3 + 1) % 11) as f64 * 0.2 - 1.0,
        ((t * 7 + 2) % 13) as f64 * 0.15 - 0.8,
        ((t * 5 + 3) % 17) as f64 * 0.1 - 0.5,
    ]
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64)
}

fn normal(s: &mut u64) -> f64 {
    let u1 = lcg(s).max(1e-15);
    let u2 = lcg(s);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Independent dense oracle for scale-free bandit: tracks exact weighted
/// pooled feature means/variances, pooled reward mean, and exact per-arm ridge
/// RSS / effective df (`sigma_hat = sqrt(sum RSS_a / (W - sum df_a))`), and
/// solves each arm's standardized system `A_std = ridge * I + sum w u u'` via
/// `crate::oracle::solve` / `quad_form` (LU, no shared math).
#[test]
fn scale_free_matches_explicit_standardized_oracle_under_decay_and_weights() {
    for fit_intercept in [true, false] {
        for &(policy, alpha_auto, conf) in &[
            (BanditPolicy::Linucb, false, None),
            (BanditPolicy::Linucb, true, Some(0.95)),
            (BanditPolicy::EpsilonGreedy, false, None),
        ] {
            let hl = 14.0;
            let ridge = 1.3;
            let mut b = Bandit::new(BanditCfg {
                fit_intercept,
                decay: Decay::Halflife(hl),
                ridge,
                alpha: if alpha_auto { 0.0 } else { 2.0 },
                alpha_auto,
                confidence: conf,
                ..equi_cfg(policy)
            })
            .unwrap();
            let mut hist: Vec<([f64; 3], f64, usize, f64, f64)> = Vec::new();
            for t in 0..100 {
                let x = sample_x(t);
                let arm = if t < 30 { t % 4 } else { t % 3 };
                let y = 10.0 + 0.5 * (arm as f64 + 1.0) + (arm as f64 - 1.5) * x[0] + 0.4 * x[1];
                let w = [0.5, 1.0, 2.0, 0.25][t % 4];
                let d = if t == 0 { 0.0 } else { [1.0, 0.5, 2.5][t % 3] };
                let lam = Decay::Halflife(hl).factor(d);
                let step = b.step(&x, &[Some(y), Some(arm as f64)], d, w);

                // Reference from all prior rows decayed by `lam`, each
                // weight over the rows' decayed mean weight.
                let own = if hist.is_empty() {
                    1.0
                } else {
                    hist.iter().map(|r| r.3).sum::<f64>() / hist.iter().map(|r| r.4).sum::<f64>()
                };
                let kept = hist.clone();
                for r in &mut hist {
                    r.3 /= own;
                }
                let w_tot: f64 = hist.iter().map(|r| r.3 * lam).sum();
                let (m, s, m_r, active): ([f64; 3], [f64; 3], f64, Vec<usize>) = if w_tot > 0.0 {
                    let mut m = [0.0; 3];
                    let mut r_sum = 0.0;
                    for &(hx, hy, _, hw, _) in &hist {
                        let ew = hw * lam;
                        for j in 0..3 {
                            m[j] += ew * hx[j];
                        }
                        r_sum += ew * hy;
                    }
                    for mj in &mut m {
                        *mj /= w_tot;
                    }
                    let m_r = if fit_intercept { r_sum / w_tot } else { 0.0 };
                    let mut s = [0.0; 3];
                    let mut active = Vec::new();
                    for j in 0..3 {
                        let v: f64 = hist
                            .iter()
                            .map(|&(hx, _, _, hw, _)| {
                                let d = if fit_intercept { hx[j] - m[j] } else { hx[j] };
                                hw * lam * d * d
                            })
                            .sum::<f64>()
                            / w_tot;
                        if v > 0.0 {
                            s[j] = v.sqrt();
                            active.push(j);
                        }
                    }
                    (m, s, m_r, active)
                } else {
                    ([0.0; 3], [0.0; 3], 0.0, Vec::new())
                };
                let ak = active.len() + usize::from(fit_intercept);
                let make_u = |xv: &[f64; 3]| -> Vec<f64> {
                    let mut u = Vec::with_capacity(ak);
                    if fit_intercept {
                        u.push(1.0);
                        for &j in &active {
                            u.push((xv[j] - m[j]) / s[j]);
                        }
                    } else {
                        for &j in &active {
                            u.push(xv[j] / s[j]);
                        }
                    }
                    u
                };
                let u_q = make_u(&x);
                let mut arm_stats = Vec::with_capacity(4);
                let mut rss_tot = 0.0_f64;
                let mut df_tot = 0.0_f64;
                for a in 0..4 {
                    if ak == 0 {
                        arm_stats.push((m_r, 0.0));
                        continue;
                    }
                    let mut gram = vec![0.0; ak * ak];
                    for i in 0..ak {
                        gram[i * ak + i] = ridge;
                    }
                    let mut rhs = vec![0.0; ak];
                    let mut syy = 0.0_f64;
                    let mut w_a = 0.0_f64;
                    for &(hx, hy, ha, hw, _) in &hist {
                        if ha != a {
                            continue;
                        }
                        let ew = hw * lam;
                        w_a += ew;
                        let yc = hy - m_r;
                        syy += ew * yc * yc;
                        let hu = make_u(&hx);
                        for i in 0..ak {
                            rhs[i] += ew * yc * hu[i];
                            for j in 0..ak {
                                gram[i * ak + j] += ew * hu[i] * hu[j];
                            }
                        }
                    }
                    let theta = oracle::solve(&gram, &rhs);
                    let mc: f64 = u_q.iter().zip(&theta).map(|(p, q)| p * q).sum();
                    let h = oracle::quad_form(&gram, &u_q);
                    if w_a > 0.0 {
                        let fitted_ss: f64 = rhs.iter().zip(&theta).map(|(r, th)| r * th).sum();
                        let pen_ss: f64 = theta.iter().map(|th| th * th).sum::<f64>() * ridge;
                        rss_tot += (syy - fitted_ss - pen_ss).max(0.0);
                        let mut tr_inv = 0.0;
                        for i in 0..ak {
                            let mut e = vec![0.0; ak];
                            e[i] = 1.0;
                            let col = oracle::solve(&gram, &e);
                            tr_inv += col[i];
                        }
                        df_tot += ((ak as f64) - ridge * tr_inv).clamp(0.0, ak as f64);
                    }
                    arm_stats.push((m_r + mc, h));
                }
                let nu = w_tot - df_tot;
                let sigma_hat = if nu > 0.0 && rss_tot > 0.0 {
                    Some((rss_tot / nu).sqrt())
                } else {
                    None
                };
                let alpha_use = if alpha_auto {
                    let c = conf.unwrap_or(DEFAULT_BANDIT_CONFIDENCE);
                    crate::special::student_t_isf((1.0 - c) / (2.0 * 4.0), nu.max(1.0))
                } else {
                    2.0
                };
                for (a, &(mean, h)) in arm_stats.iter().enumerate() {
                    let want = match policy {
                        BanditPolicy::Linucb => match sigma_hat {
                            Some(sig) if ak > 0 => mean + alpha_use * sig * h.sqrt(),
                            _ => mean,
                        },
                        BanditPolicy::EpsilonGreedy => mean,
                        BanditPolicy::Lints => unreachable!(),
                    };
                    assert!(
                        (step.pred[2 + a] - want).abs() <= 1e-10 * want.abs().max(1.0),
                        "icpt={fit_intercept} {policy:?} auto={alpha_auto} t={t} arm={a}: got {} want {want}",
                        step.pred[2 + a]
                    );
                }
                hist = kept;
                for r in &mut hist {
                    r.3 *= lam;
                    r.4 *= lam;
                }
                hist.push((x, y, arm, w, 1.0));
            }
        }
    }
}

/// Reward scaling by powers of two (`2^-10 .. 2^10`) and additive reward
/// shifts (`+1e6`, `-1e4`) change no arm pull and scale/shift scores exactly.
#[test]
fn reward_scale_and_shift_equivariance() {
    for policy in [BanditPolicy::Linucb, BanditPolicy::Lints] {
        let mut base = Bandit::new(equi_cfg(policy)).unwrap();
        let mut base_arms = Vec::new();
        let mut base_scores = Vec::new();
        for t in 0..100 {
            let x = sample_x(t);
            let arm = t % 4;
            let y = 0.5 * (arm as f64) + x[0] * (arm as f64 - 1.5) - 0.3 * x[1];
            let st = base.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
            base_arms.push(st.pred[0]);
            base_scores.push(st.pred[2..6].to_vec());
        }
        // Power-of-two scaling: bit-exact action sequence and scaled scores.
        for exp in [-10i32, 10] {
            let scale = 2.0_f64.powi(exp);
            let mut m = Bandit::new(equi_cfg(policy)).unwrap();
            for t in 0..100 {
                let x = sample_x(t);
                let arm = t % 4;
                let y = scale * (0.5 * (arm as f64) + x[0] * (arm as f64 - 1.5) - 0.3 * x[1]);
                let st = m.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
                assert_eq!(st.pred[0], base_arms[t], "{policy:?} exp={exp} t={t}");
                for (a, &base_s) in base_scores[t].iter().enumerate() {
                    assert!(
                        (st.pred[2 + a] - base_s * scale).abs()
                            <= 1e-12 * (base_s.abs() * scale).max(scale),
                        "{policy:?} exp={exp} t={t} arm={a}"
                    );
                }
            }
        }
        // Additive shift: zero arm pull changes, scores shift by +L from row 1.
        for shift in [100.0, -1e4, 1e6] {
            let mut m = Bandit::new(equi_cfg(policy)).unwrap();
            for t in 0..100 {
                let x = sample_x(t);
                let arm = t % 4;
                let y = shift + 0.5 * (arm as f64) + x[0] * (arm as f64 - 1.5) - 0.3 * x[1];
                let st = m.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
                assert_eq!(st.pred[0], base_arms[t], "{policy:?} shift={shift} t={t}");
                if t >= 1 {
                    for (a, &base_s) in base_scores[t].iter().enumerate() {
                        assert!(
                            (st.pred[2 + a] - (base_s + shift)).abs()
                                <= 1e-9 * shift.abs().max(1.0),
                            "{policy:?} shift={shift} t={t} arm={a}: {} vs {}",
                            st.pred[2 + a],
                            base_s + shift
                        );
                    }
                }
            }
        }
    }
}

/// Feature scaling (`[1e-4, 1.0, 1e4]`) and shifting (`[1000, -50, 200]`) leave
/// pulls and scores unchanged and scale slopes by `1 / s_j`.
#[test]
fn feature_scale_and_shift_invariance() {
    let scales = [1e-4, 1.0, 1e4];
    let shifts = [1000.0, -50.0, 200.0];
    for policy in [
        BanditPolicy::Linucb,
        BanditPolicy::Lints,
        BanditPolicy::EpsilonGreedy,
    ] {
        let mut base = Bandit::new(equi_cfg(policy)).unwrap();
        let mut shifted = Bandit::new(equi_cfg(policy)).unwrap();
        for t in 0..100 {
            let x = sample_x(t);
            let xt = [
                x[0] * scales[0] + shifts[0],
                x[1] * scales[1] + shifts[1],
                x[2] * scales[2] + shifts[2],
            ];
            let arm = t % 4;
            let y = 0.5 * (arm as f64) + x[0] * (arm as f64 - 1.5) - 0.3 * x[1] + 0.2 * x[2];
            let sb = base.step(&x, &[Some(y), Some(arm as f64)], 1.0, 1.0);
            let st = shifted.step(&xt, &[Some(y), Some(arm as f64)], 1.0, 1.0);
            assert_eq!(st.pred[0], sb.pred[0], "{policy:?} t={t}");
            for a in 0..4 {
                assert!(
                    (st.pred[2 + a] - sb.pred[2 + a]).abs() <= 1e-8 * sb.pred[2 + a].abs().max(1.0),
                    "{policy:?} t={t} arm={a}: {} vs {}",
                    st.pred[2 + a],
                    sb.pred[2 + a]
                );
            }
        }
        let cb = base.coefficients();
        let ct = shifted.coefficients();
        for a in 0..4 {
            for j in 0..3 {
                assert!(
                    (ct[a][1 + j] * scales[j] - cb[a][1 + j]).abs()
                        <= 1e-8 * cb[a][1 + j].abs().max(1.0),
                    "{policy:?} arm={a} j={j}: {} vs {}",
                    ct[a][1 + j] * scales[j],
                    cb[a][1 + j]
                );
            }
        }
    }
}

/// Before `sigma_hat` is identified, arms are pulled in turn (least decayed
/// learned weight first) without any hardcoded row count; constant features
/// take zero slope and enter smoothly once they vary.
#[test]
fn unidentified_sigma_pulls_arms_in_turn_and_constant_feature_enters_late() {
    let mut b = Bandit::new(BanditCfg {
        n_features: 2,
        n_arms: 3,
        ..equi_cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    // Constant rewards and constant x1 for 6 rows: sigma_hat stays None, so arms
    // are pulled strictly in turn 0, 1, 2, 0, 1, 2.
    for t in 0..6 {
        let x = [if t % 2 == 0 { 1.0 } else { -1.0 }, 5.0];
        let pred = b.predict(&x, 1.0);
        let chosen = pred.pred[0] as usize;
        assert_eq!(chosen, t % 3, "row {t}: expected arm {}", t % 3);
        for coef in b.coefficients() {
            assert_eq!(coef[2], 0.0, "constant feature x1 must have 0 slope");
        }
        b.step(&x, &[Some(42.0), Some(chosen as f64)], 1.0, 1.0);
    }
    // Now arm 2 pays higher reward and x1 starts varying: sigma_hat and x1
    // immediately become active.
    for t in 6..40 {
        let x = [
            if t % 2 == 0 { 1.0 } else { -1.0 },
            (t as f64 - 20.0) * 0.25,
        ];
        let a = t % 3;
        let y = 42.0 + if a == 2 { 2.0 + 3.0 * x[1] } else { 0.0 };
        let st = b.step(&x, &[Some(y), Some(a as f64)], 1.0, 1.0);
        assert!(st.pred.iter().all(|v| v.is_finite()), "row {t}");
    }
    let coefs = b.coefficients();
    assert!(
        coefs[2][2] > 1.0,
        "x1 should have a positive learned slope on arm 2: {:?}",
        coefs[2]
    );
}

/// An unlogged arm decays smoothly back to "an average arm" (mean `m_r`,
/// width `||u|| / sqrt(ridge)`), staying finite and bounded while widening its
/// exploration bonus so the policy can re-probe abandoned arms.
#[test]
fn abandoned_arm_reverts_to_pooled_mean_and_prior_width() {
    let mut b = Bandit::new(BanditCfg {
        n_features: 1,
        n_arms: 2,
        decay: Decay::Halflife(20.0),
        alpha: 2.0,
        alpha_auto: false,
        ..equi_cfg(BanditPolicy::Linucb)
    })
    .unwrap();
    let mut s = 13u64;
    let mut noise = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.4
    };
    for t in 0..3_000 {
        let arm = if t < 100 { t % 2 } else { 0 };
        let y = 100.0 + [1.0, 0.2][arm] + noise();
        let st = b.step(&[0.0], &[Some(y), Some(arm as f64)], 1.0, 1.0);
        assert!(st.pred.iter().all(|v| v.is_finite()), "row {t}");
    }
    let eq = b.equi.as_ref().unwrap();
    let lam = Decay::Halflife(20.0).factor(1.0);
    let (sig, _) = b.sigma_hat_and_df_at(lam).unwrap();
    let p = b.predict(&[0.0], 1.0);
    // Arm 1 is forgotten: mean == m_r, width == 1 / sqrt(ridge) = 1.
    let want = eq.reward_mean + 2.0 * sig * 1.0;
    assert!(
        (p.pred[3] - want).abs() < 1e-10,
        "abandoned arm score {} vs {want}",
        p.pred[3]
    );
    assert!(
        p.pred[3] > p.pred[2],
        "abandoned arm UCB should exceed logged arm"
    );
}

/// Exact ridge RSS `sigma_hat` does not inflate with a strong common context
/// signal `S`: `sigma_hat(S=100) / sigma_hat(0)` stays close to `1.0`.
#[test]
fn sigma_hat_is_invariant_to_common_context_signal_strength() {
    for fit_intercept in [true, false] {
        let mut seed = 42u64;
        let n = 2_000;
        let xs: Vec<f64> = (0..n).map(|_| normal(&mut seed)).collect();
        let eps: Vec<f64> = (0..n).map(|_| normal(&mut seed)).collect();

        let run = |sig_s: f64| -> f64 {
            let mut b = Bandit::new(BanditCfg {
                n_features: 1,
                n_arms: 2,
                fit_intercept,
                ..equi_cfg(BanditPolicy::Linucb)
            })
            .unwrap();
            for i in 0..n {
                let arm = (i % 2) as f64;
                let y = sig_s * xs[i] + eps[i];
                b.step(&[xs[i]], &[Some(y), Some(arm)], 1.0, 1.0);
            }
            b.sigma_hat().unwrap()
        };

        let s0 = run(0.0);
        assert!(
            (s0 - 1.0).abs() < 0.08,
            "icpt={fit_intercept}: s0={s0} far from 1.0"
        );
        for &sig_s in &[1.0, 10.0, 100.0] {
            let ss = run(sig_s);
            let ratio = ss / s0;
            assert!(
                (0.98..=1.06).contains(&ratio),
                "icpt={fit_intercept} S={sig_s}: sigma_hat={ss}, s0={s0}, ratio={ratio}"
            );
        }
    }
}

/// `alpha="auto"` computes the exact simultaneous Student-t upper quantile
/// `t_{nu}(1 - (1 - confidence) / (2 * A))` across confidence levels and arm counts.
#[test]
fn alpha_auto_matches_exact_simultaneous_student_t_quantile() {
    for &n_arms in &[2usize, 5, 10] {
        for &conf in &[0.80_f64, 0.95, 0.99] {
            let mut seed = 91u64;
            let mut b_auto = Bandit::new(BanditCfg {
                n_features: 2,
                n_arms,
                alpha: 0.0,
                alpha_auto: true,
                confidence: Some(conf),
                ..equi_cfg(BanditPolicy::Linucb)
            })
            .unwrap();
            let mut b_unit = Bandit::new(BanditCfg {
                n_features: 2,
                n_arms,
                alpha: 1.0,
                alpha_auto: false,
                confidence: None,
                ..equi_cfg(BanditPolicy::Linucb)
            })
            .unwrap();
            let mut b_greedy = Bandit::new(BanditCfg {
                n_features: 2,
                n_arms,
                alpha: 0.0,
                alpha_auto: false,
                confidence: None,
                ..equi_cfg(BanditPolicy::Linucb)
            })
            .unwrap();

            for t in 0..80 {
                let x = [normal(&mut seed), normal(&mut seed)];
                let arm = (t % n_arms) as f64;
                let y = 0.5 * x[0] - 0.3 * x[1] + 0.5 * normal(&mut seed);
                b_auto.step(&x, &[Some(y), Some(arm)], 1.0, 1.0);
                b_unit.step(&x, &[Some(y), Some(arm)], 1.0, 1.0);
                b_greedy.step(&x, &[Some(y), Some(arm)], 1.0, 1.0);
            }
            let (_, nu) = b_auto.sigma_hat_and_df_at(1.0).unwrap();
            let want_alpha =
                crate::special::student_t_isf((1.0 - conf) / (2.0 * n_arms as f64), nu.max(1.0));
            let q = [0.7, -0.4];
            let pa = b_auto.predict(&q, 1.0);
            let pu = b_unit.predict(&q, 1.0);
            let pg = b_greedy.predict(&q, 1.0);
            for a in 0..n_arms {
                let w_unit = pu.pred[2 + a] - pg.pred[2 + a];
                let w_auto = pa.pred[2 + a] - pg.pred[2 + a];
                let ratio = w_auto / w_unit;
                assert!(
                    (ratio - want_alpha).abs() <= 1e-12 * want_alpha,
                    "arms={n_arms} conf={conf} arm={a}: got {ratio} want {want_alpha}"
                );
            }
        }
    }
}

/// `state_bytes` accounts for `EquiState`, and `restore` refuses damaged
/// `EquiState` or mismatched `scale_free`/`alpha_auto`/`confidence` settings.
#[test]
fn scale_free_state_bytes_and_restore_checks() {
    let c = equi_cfg(BanditPolicy::Linucb);
    let k = c.k_total() as u64;
    let per_arm = 8 * 2 * (k * (k + 1) / 2 + k + 1);
    let equi_bytes = 8 * (3 * c.n_features as u64 + 3 + 2 * c.n_arms as u64);
    assert_eq!(c.state_bytes(), c.n_arms as u64 * per_arm + 24 + equi_bytes);

    let mut b = Bandit::new(c).unwrap();
    b.step(&[1.0, 2.0, 3.0], &[Some(10.0), Some(0.0)], 1.0, 1.0);
    b.step(&[2.0, 1.0, 4.0], &[Some(12.0), Some(1.0)], 1.0, 1.0);
    assert_eq!(Bandit::restore(&b.state()).unwrap(), b);

    // Mismatched equi presence.
    let mut bad = b.clone();
    bad.equi = None;
    assert!(Bandit::restore(&bad.state()).is_err());

    // Negative arm_syy.
    let mut bad = b.clone();
    bad.equi.as_mut().unwrap().arm_syy[0] = -1.0;
    assert!(Bandit::restore(&bad.state()).is_err());

    // Wrong arm_syy shape.
    let mut bad = b.clone();
    bad.equi.as_mut().unwrap().arm_syy.pop();
    assert!(Bandit::restore(&bad.state()).is_err());

    // A mean weight that is no weight.
    for m in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut bad = b.clone();
        bad.equi.as_mut().unwrap().own_size = m;
        assert!(Bandit::restore(&bad.state()).is_err(), "{m}");
    }

    // Wrong arm_w shape.
    let mut bad = b.clone();
    bad.equi.as_mut().unwrap().arm_w.pop();
    assert!(Bandit::restore(&bad.state()).is_err());

    // alpha_auto refused on Lints and without scale_free.
    assert!(
        Bandit::new(BanditCfg {
            alpha_auto: true,
            ..equi_cfg(BanditPolicy::Lints)
        })
        .is_err()
    );
    assert!(
        Bandit::new(BanditCfg {
            alpha_auto: true,
            scale_free: false,
            ..equi_cfg(BanditPolicy::Linucb)
        })
        .is_err()
    );

    // confidence validation refusals.
    for bad_c in [0.0, -0.1, 1.0, 1.5, f64::INFINITY, f64::NAN] {
        let err = Bandit::new(BanditCfg {
            confidence: Some(bad_c),
            ..equi_cfg(BanditPolicy::Linucb)
        })
        .unwrap_err();
        assert!(err.contains("confidence"), "bad_c={bad_c}: {err}");
    }
    // confidence refused with numeric alpha.
    assert!(
        Bandit::new(BanditCfg {
            alpha: 2.0,
            alpha_auto: false,
            confidence: Some(0.95),
            ..equi_cfg(BanditPolicy::Linucb)
        })
        .unwrap_err()
        .contains("confidence")
    );
    // confidence refused on Lints and EpsilonGreedy.
    for p in [BanditPolicy::Lints, BanditPolicy::EpsilonGreedy] {
        assert!(
            Bandit::new(BanditCfg {
                confidence: Some(0.95),
                ..equi_cfg(p)
            })
            .unwrap_err()
            .contains("confidence")
        );
    }
}

/// The mean weight is pooled over the rows that taught an arm, a late row at
/// its age, and forgotten with them; saved at any row, the bandit goes on to
/// the bit, its draws and factors included.
#[test]
fn the_mean_weight_is_of_the_learned_rows() {
    let hl = 9.0;
    let mut b = Bandit::new(BanditCfg {
        decay: Decay::Halflife(hl),
        ..equi_cfg(BanditPolicy::Lints)
    })
    .unwrap();
    let mut s = 4;
    let mut held: Vec<(f64, f64)> = Vec::new();
    for t in 0..80 {
        let x = [normal(&mut s), normal(&mut s), normal(&mut s)];
        let w = if t % 7 == 0 {
            0.0
        } else {
            0.1 + 5.0 * lcg(&mut s)
        };
        // A row in five has no arm logged and teaches nothing; one in six
        // is learned 4 behind the newest.
        let arm = (t % 5 != 2).then_some((t % 4) as f64);
        let late = t % 6 == 5;
        let y = [Some(x[0] + normal(&mut s)), arm];
        let bytes = rmp_serde::to_vec_named(&b.state()).unwrap();
        let mut c = Bandit::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        let (d, w_now, age) = if late {
            let age = Decay::Halflife(hl).factor(4.0);
            b.hold_row_age(age, 4.0);
            c.hold_row_age(age, 4.0);
            (0.0, w * age, 4.0)
        } else {
            (1.0, w, 0.0)
        };
        let (p, q) = (b.step(&x, &y, d, w_now), c.step(&x, &y, d, w_now));
        for (p, q) in p.pred.iter().zip(&q.pred) {
            assert_eq!(p.to_bits(), q.to_bits(), "row {t}");
        }
        for r in &mut held {
            r.0 += d;
        }
        if w > 0.0 && arm.is_some() {
            held.push((age, w));
        }
        let share = |a: f64| 0.5f64.powf(a / hl);
        let den: f64 = held.iter().map(|r| share(r.0)).sum();
        let want = if den > 0.0 {
            held.iter().map(|r| share(r.0) * r.1).sum::<f64>() / den
        } else {
            1.0
        };
        let got = b.equi.as_ref().unwrap().own_size;
        assert!((got - want).abs() < 1e-12 * want, "row {t}: {got} {want}");
    }
    // Every row forgotten: the unit is, too, and the next row sets it.
    b.step(&[0.0; 3], &[None, None], 1e9, 1.0);
    assert_eq!(b.equi.as_ref().unwrap().own_size, 1.0);
    b.step(&[0.1, 0.2, 0.3], &[Some(1.0), Some(0.0)], 1.0, 8.0);
    assert_eq!(b.equi.as_ref().unwrap().own_size, 8.0);
}
