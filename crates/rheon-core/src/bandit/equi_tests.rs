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
    }
}

fn sample_x(t: usize) -> [f64; 3] {
    [
        ((t * 3 + 1) % 11) as f64 * 0.2 - 1.0,
        ((t * 7 + 2) % 13) as f64 * 0.15 - 0.8,
        ((t * 5 + 3) % 17) as f64 * 0.1 - 0.5,
    ]
}

/// Independent dense oracle for scale-free bandit: tracks exact weighted
/// pooled feature means/variances, pooled reward mean, and recursive-residual
/// variance, and solves each arm's standardized system `A_std = ridge * I +
/// sum w u u'` via `crate::oracle::solve` / `quad_form` (LU, no shared math).
#[test]
fn scale_free_matches_explicit_standardized_oracle_under_decay_and_weights() {
    for fit_intercept in [true, false] {
        for policy in [BanditPolicy::Linucb, BanditPolicy::EpsilonGreedy] {
            let hl = 14.0;
            let ridge = 1.3;
            let mut b = Bandit::new(BanditCfg {
                fit_intercept,
                decay: Decay::Halflife(hl),
                ridge,
                alpha: 2.0,
                alpha_auto: false,
                ..equi_cfg(policy)
            })
            .unwrap();
            let mut hist: Vec<([f64; 3], f64, usize, f64)> = Vec::new();
            let mut sig_num = 0.0_f64;
            let mut sig_den = 0.0_f64;
            for t in 0..100 {
                let x = sample_x(t);
                let arm = if t < 30 { t % 4 } else { t % 3 };
                let y = 10.0 + 0.5 * (arm as f64 + 1.0) + (arm as f64 - 1.5) * x[0] + 0.4 * x[1];
                let w = [0.5, 1.0, 2.0, 0.25][t % 4];
                let d = if t == 0 { 0.0 } else { [1.0, 0.5, 2.5][t % 3] };
                let lam = Decay::Halflife(hl).factor(d);
                let step = b.step(&x, &[Some(y), Some(arm as f64)], d, w);

                // Reference from all prior rows decayed by `lam`.
                let w_tot: f64 = hist.iter().map(|r| r.3 * lam).sum();
                let (m, s, m_r, active): ([f64; 3], [f64; 3], f64, Vec<usize>) = if w_tot > 0.0 {
                    let mut m = [0.0; 3];
                    let mut r_sum = 0.0;
                    for &(hx, hy, _, hw) in &hist {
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
                            .map(|&(hx, _, _, hw)| {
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
                let sigma_hat = if sig_den * lam > 0.0 && sig_num > 0.0 {
                    Some((sig_num / sig_den).sqrt())
                } else {
                    None
                };
                let mut logged_mean = m_r;
                let mut logged_h = 0.0;
                for a in 0..4 {
                    let (mean, h) = if ak == 0 {
                        (m_r, 0.0)
                    } else {
                        let mut gram = vec![0.0; ak * ak];
                        for i in 0..ak {
                            gram[i * ak + i] = ridge;
                        }
                        let mut rhs = vec![0.0; ak];
                        for &(hx, hy, ha, hw) in &hist {
                            if ha != a {
                                continue;
                            }
                            let ew = hw * lam;
                            let hu = make_u(&hx);
                            for i in 0..ak {
                                rhs[i] += ew * (hy - m_r) * hu[i];
                                for j in 0..ak {
                                    gram[i * ak + j] += ew * hu[i] * hu[j];
                                }
                            }
                        }
                        let theta = oracle::solve(&gram, &rhs);
                        let mc: f64 = u_q.iter().zip(&theta).map(|(p, q)| p * q).sum();
                        let h = oracle::quad_form(&gram, &u_q);
                        (m_r + mc, h)
                    };
                    if a == arm {
                        logged_mean = mean;
                        logged_h = h;
                    }
                    let want = match policy {
                        BanditPolicy::Linucb => match sigma_hat {
                            Some(sig) if ak > 0 => mean + 2.0 * sig * h.sqrt(),
                            _ => mean,
                        },
                        BanditPolicy::EpsilonGreedy => mean,
                        BanditPolicy::Lints => unreachable!(),
                    };
                    assert!(
                        (step.pred[2 + a] - want).abs() <= 1e-10 * want.abs().max(1.0),
                        "icpt={fit_intercept} {policy:?} t={t} arm={a}: got {} want {want}",
                        step.pred[2 + a]
                    );
                }
                // Update oracle history and recursive residual variance.
                sig_num *= lam;
                sig_den *= lam;
                if !fit_intercept || w_tot > 0.0 {
                    let e = y - logged_mean;
                    sig_num += w * (e * e) / (1.0 + logged_h);
                    sig_den += w;
                }
                for r in &mut hist {
                    r.3 *= lam;
                }
                hist.push((x, y, arm, w));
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
    // Constant rewards and constant x1 for 6 rows: sigma_hat stays 0, so arms
    // are pulled strictly in turn 0, 1, 2, 0, 1, 2.
    for t in 0..6 {
        let x = [if t % 2 == 0 { 1.0 } else { -1.0 }, 5.0];
        let pred = b.predict(&x, 1.0);
        let chosen = pred.pred[0] as usize;
        assert_eq!(chosen, t % 3, "row {t}: expected arm {}", t % 3);
        // x1 has zero spread, so its slope must be exactly 0.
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
    let sig = eq.sigma_var.sqrt();
    let p = b.predict(&[0.0], 1.0);
    // Arm 1 is forgotten: mean == m_r, width == 1 / sqrt(ridge) = 1.
    let want = eq.reward_mean + 2.0 * sig * 1.0;
    assert!(
        (p.pred[3] - want).abs() < 1e-10,
        "abandoned arm score {} vs {want}",
        p.pred[3]
    );
    // Because arm 1 reverted to "an average arm" with full prior width while
    // arm 0 narrowed, arm 1's UCB rises above arm 0's to re-probe it.
    assert!(
        p.pred[3] > p.pred[2],
        "abandoned arm UCB should exceed logged arm"
    );
}

/// `state_bytes` accounts for `EquiState`, and `restore` refuses damaged
/// `EquiState` or mismatched `scale_free`/`alpha_auto` configurations.
#[test]
fn scale_free_state_bytes_and_restore_checks() {
    let c = equi_cfg(BanditPolicy::Linucb);
    let k = c.k_total() as u64;
    let per_arm = 8 * 2 * (k * (k + 1) / 2 + k + 1);
    let equi_bytes = 8 * (3 * c.n_features as u64 + 5 + c.n_arms as u64);
    assert_eq!(c.state_bytes(), c.n_arms as u64 * per_arm + 24 + equi_bytes);

    let mut b = Bandit::new(c).unwrap();
    b.step(&[1.0, 2.0, 3.0], &[Some(10.0), Some(0.0)], 1.0, 1.0);
    b.step(&[2.0, 1.0, 4.0], &[Some(12.0), Some(1.0)], 1.0, 1.0);
    assert_eq!(Bandit::restore(&b.state()).unwrap(), b);

    // Mismatched equi presence.
    let mut bad = b.clone();
    bad.equi = None;
    assert!(Bandit::restore(&bad.state()).is_err());

    // Negative sigma_var.
    let mut bad = b.clone();
    bad.equi.as_mut().unwrap().sigma_var = -1.0;
    assert!(Bandit::restore(&bad.state()).is_err());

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
}
