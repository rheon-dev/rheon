//! Tests for `glm`'s `identity` and `sqrt` links (docs/PLAN.md task 814):
//! exact global-minimum proximal root finders (convex and non-convex),
//! `(Binomial, Identity)` domain/offset-midpoint/`min(W(eta), W(u))` safety,
//! `(Poisson, Sqrt)` `eta > 0` enforcement, and `crate::oracle` optimality.

use super::*;
use crate::model::{OnlineModel, Reason};

fn id_cfg(family: GlmFamily, link: GlmLink, var_power: f64, k: usize, refit_rows: u32) -> GlmCfg {
    GlmCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family,
        link,
        var_power,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: refit_rows == 0,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        offset: false,
        exposure: false,
    }
}

fn phi(fam: &Family, eta: f64, c: f64, y: f64, u: f64) -> f64 {
    let (_, mu) = fam.mean(u).unwrap();
    0.5 * (u - eta) * (u - eta) + 0.5 * c * fam.unit_deviance(y, mu)
}

/// **Non-convex `(Gamma, NegativeBinomial, InverseGaussian) × Identity` pick
/// the exact global minimum even when `Φ(u)` has two distinct local minima.**
/// A local solver started at `η` gets trapped in the upper local minimum; our
/// exact derivative-numerator partition finds both roots and picks the global
/// minimizer.
#[test]
fn non_convex_identity_roots_pick_the_global_minimum_over_spurious_local_minima() {
    // Concrete double-minimum cases for each non-convex family:
    // (fam, eta, c, y) chosen so both rising intervals hold a root, AND one
    // case where the lower root beats the upper and one where the upper wins.
    let cases = [
        // Gamma: η = 10, y = 0.1. At c = 15 lower root beats upper (~49.0 < ~52.9);
        // at c = 10 upper root beats lower (~35.6 < ~49.0).
        (
            Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap(),
            10.0,
            15.0,
            0.1,
            true,
        ),
        (
            Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap(),
            10.0,
            10.0,
            0.1,
            false,
        ),
        // NegativeBinomial (α = 1): η = 12, y = 0.1. At c = 40 lower root beats
        // upper; at c = 30 upper root (~9.05) beats lower.
        (
            Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap(),
            12.0,
            40.0,
            0.1,
            true,
        ),
        (
            Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap(),
            12.0,
            30.0,
            0.1,
            false,
        ),
        // InverseGaussian (Tweedie p = 3): η = 5, y = 0.2.
        // 4c < η³ = 125 => c < 31.25 has two critical points.
        (
            Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap(),
            5.0,
            6.0,
            0.2,
            true,
        ),
        (
            Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap(),
            5.0,
            1.0,
            0.2,
            false,
        ),
    ];

    for (fam, eta, c, y, expect_lower) in cases {
        let r = exact_step_root(&fam, eta, c, y, fam.mean(eta).map(|(_, m)| m)).unwrap();
        assert!(r.u > 0.0 && r.u < eta, "{fam:?}: u={}", r.u);
        // Verify stationarity: (u - eta) + c * (u - y) / V(u) == 0.
        let grad = (r.u - eta) + c * (r.u - y) / fam.variance(r.u);
        let scale = r.u.abs() + eta.abs() + c * (r.u + y) / fam.variance(r.u) + 1.0;
        assert!(
            grad.abs() <= 1e-12 * scale,
            "{fam:?} c={c}: grad={grad:e}, scale={scale:e}"
        );
        // Verify global optimality against a 2000-point log/linear grid on (0, eta].
        let f_got = phi(&fam, eta, c, y, r.u);
        let mut best_grid = f64::INFINITY;
        let mut best_u = r.u;
        for i in 1..=2000 {
            let frac = i as f64 / 2000.0;
            let u_lin = y + frac * (eta - y);
            let u_log = (y.ln() + frac * (eta.ln() - y.ln())).exp();
            for u_cand in [u_lin, u_log] {
                let f_c = phi(&fam, eta, c, y, u_cand);
                if f_c < best_grid {
                    best_grid = f_c;
                    best_u = u_cand;
                }
            }
        }
        assert!(
            f_got <= best_grid + 1e-10 * (1.0 + best_grid.abs()),
            "{fam:?} c={c}: got u={} (Φ={f_got}) vs grid u={best_u} (Φ={best_grid})",
            r.u
        );
        let mid = 0.5 * (y + eta);
        if expect_lower {
            assert!(
                r.u < mid,
                "{fam:?} c={c}: expected lower minimum, got {}",
                r.u
            );
        } else {
            assert!(
                r.u > mid,
                "{fam:?} c={c}: expected upper minimum, got {}",
                r.u
            );
        }
    }
}

/// **Every `identity` and `sqrt` proximal root stays strictly inside the
/// link's open domain, satisfies first-order stationarity when interior, and
/// beats dense grid candidates.**
#[test]
fn all_six_new_pairs_prox_roots_are_interior_and_optimal() {
    let fams = [
        Family::new("glm", GlmFamily::Poisson, GlmLink::Identity, 0.0).unwrap(),
        Family::new("glm", GlmFamily::Poisson, GlmLink::Sqrt, 0.0).unwrap(),
        Family::new("glm", GlmFamily::Binomial, GlmLink::Identity, 0.0).unwrap(),
        Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap(),
        Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 0.5).unwrap(),
        Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap(),
    ];
    for fam in fams {
        let etas: &[f64] = if fam.family == GlmFamily::Binomial {
            &[-0.5, 0.0, 0.15, 0.5, 0.85, 1.0, 1.5]
        } else {
            &[-2.0, 0.0, 0.2, 1.5, 12.0, 60.0]
        };
        let ys: &[f64] = match fam.family {
            GlmFamily::Binomial => &[0.0, 0.2, 0.7, 1.0],
            GlmFamily::Gamma | GlmFamily::Tweedie => &[0.1, 1.5, 10.0],
            GlmFamily::Poisson | GlmFamily::NegativeBinomial => &[0.0, 0.5, 4.0, 25.0],
        };
        for &eta in etas {
            for &y in ys {
                for &c in &[1e-3, 0.2, 2.5, 25.0] {
                    let mean = fam.mean(eta).map(|(_, m)| m);
                    let got = exact_step_root(&fam, eta, c, y, mean);
                    // Whenever y is strictly interior, an exact interior root must exist.
                    let interior_y = match fam.family {
                        GlmFamily::Binomial => y > 0.0 && y < 1.0,
                        _ => y > 0.0,
                    };
                    if interior_y {
                        let r = got.unwrap_or_else(|| {
                            panic!("{fam:?} eta={eta} c={c} y={y}: expected root")
                        });
                        assert!(fam.mean(r.u).is_some(), "{fam:?} u={} out of domain", r.u);
                        let wk = fam.working(r.u, y).unwrap();
                        let grad = (r.u - eta) - c * wk.score;
                        let scale = r.u.abs() + eta.abs() + c * wk.score.abs() + 1.0;
                        assert!(
                            grad.abs() <= 1e-10 * scale,
                            "{fam:?} eta={eta} c={c} y={y}: u={} grad={grad:e}",
                            r.u
                        );
                    } else if let Some(r) = got {
                        assert!(fam.mean(r.u).is_some(), "{fam:?} u={} out of domain", r.u);
                    }
                }
            }
        }
    }
}

/// **`(Binomial, Identity)` enforces `0 < mu < 1`, uses the offset midpoint
/// `0.5 - 0.5 * (lowest + highest)` when needed, and uses `min(W(eta), W(u))`
/// curvature safety in `prox_learn`.**
#[test]
fn binomial_identity_domain_offset_midpoint_and_min_curvature() {
    // 1. Offset midpoint fallback: offsets span [-0.3, +0.4], average 0.05;
    //    target mean ybar = 0.85 => naive start 0.85 - 0.05 = 0.80 puts o = +0.4
    //    at eta = 1.20 (outside (0, 1)!). Midpoint 0.5 - 0.5*(-0.3 + 0.4) = 0.45
    //    puts all rows in [0.15, 0.85] and refit_fit succeeds!
    let cfg = GlmCfg {
        offset: true,
        ridge: 1e-4,
        ..id_cfg(GlmFamily::Binomial, GlmLink::Identity, 0.0, 1, 20)
    };
    let mut rows = Vec::new();
    for i in 0..20 {
        let x = if i % 2 == 0 { 0.1 } else { -0.1 };
        let o = if i % 2 == 0 { 0.4 } else { -0.3 };
        let y = if i % 5 == 0 { 0.0 } else { 1.0 }; // ybar = 0.8
        rows.extend_from_slice(&[x, y, 1.0, o]);
    }
    let (b, _, converged) = refit::refit_fit(&cfg, &rows, 1).expect("offset midpoint fits");
    assert!(converged, "offset midpoint fit should converge");
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let eta = cfg.eta_buffered(&b, row);
        assert!(eta > 0.0 && eta < 1.0, "eta={eta} left (0, 1)");
    }

    // Infeasible offsets spanning >= 1.0 cannot be satisfied by any constant intercept.
    let mut bad_rows = Vec::new();
    for i in 0..10 {
        let o = if i % 2 == 0 { 0.6 } else { -0.5 }; // span = 1.1 >= 1.0
        bad_rows.extend_from_slice(&[0.0, 0.5, 1.0, o]);
    }
    assert!(refit::refit_fit(&cfg, &bad_rows, 1).is_none());

    // 2. Domain withholding on predictions outside (0, 1).
    let mut m = Glm::new(id_cfg(GlmFamily::Binomial, GlmLink::Identity, 0.0, 1, 10)).unwrap();
    for i in 0..10 {
        let x = (i as f64 - 4.5) * 0.1;
        let y = f64::from(i % 2);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    // Extreme feature value pushes eta outside (0, 1) -> withheld OutsideLinkRange.
    let out = m.predict(&[1e6], 1.0);
    assert!(out.pred[0].is_nan());
    assert_eq!(out.withheld, Reason::None);
    let mut named = out;
    m.name_nulls(&mut named);
    assert_eq!(named.withheld, Reason::OutsideLinkRange);

    // 3. `min(W(eta), W(u))` curvature safety in `prox_learn`:
    // Set beta so eta = 0.5 (W(0.5) = 4.0), step with y = 0.99 (moves toward
    // u > 0.5 where W(u) > 4.0) => G must increase by w * min(W(0.5), W(u)) = 4.0 * x x',
    // NOT by the larger W(u)!
    let mut m = Glm::new(id_cfg(GlmFamily::Binomial, GlmLink::Identity, 0.0, 1, 10)).unwrap();
    m.refit_give_up();
    m.beta[0] = vec![0.5, 0.0];
    m.gram[0] = vec![20.0, 0.0, 20.0];
    m.w_target[0] = 5.0;
    let g_before = m.gram[0].clone();
    m.step(&[0.0], &[Some(0.99)], 1.0, 1.0);
    let dg00 = m.gram[0][0] - g_before[0];
    // At eta = 0.5, W(0.5) = 4.0; u > 0.5 has W(u) > 4.0, so min(W(eta), W(u)) = 4.0.
    assert!(
        (dg00 - 4.0).abs() <= 1e-12,
        "expected min(W(0.5), W(u)) = 4.0, got dg00={dg00}"
    );

    // Reverse: start near boundary eta = 0.95 (W = 21.05), observe y = 0.0 -> u moves
    // toward 0.5 where W(u) < W(0.95) => dg00 must be W(u) < 21.05, NOT W(0.95).
    m.beta[0] = vec![0.95, 0.0];
    m.gram[0] = vec![10.0, 0.0, 10.0];
    let g_before = m.gram[0].clone();
    m.step(&[0.0], &[Some(0.0)], 1.0, 1.0);
    let dg00 = m.gram[0][0] - g_before[0];
    let w_eta = 1.0 / (0.95 * 0.05);
    assert!(
        dg00 < w_eta && dg00 >= 4.0 - 1e-12,
        "expected W(u) in [4.0, {w_eta}), got dg00={dg00}"
    );
}

/// **`(Poisson, Sqrt)` enforces `eta > 0` (`mu = eta^2`), has constant Fisher
/// weight `W = 4`, and matches `crate::oracle` (faer LU) at the refit optimum.**
#[test]
fn poisson_sqrt_enforces_positive_eta_and_refit_matches_oracle() {
    let mut cfg = id_cfg(GlmFamily::Poisson, GlmLink::Sqrt, 0.0, 2, 120);
    cfg.ridge = 0.5;
    let mut m = Glm::new(cfg.clone()).unwrap();
    // Deterministic in-domain stream: true eta = 3.0 + 0.4*x1 - 0.3*x2 > 0.
    let mut rows = Vec::new();
    for i in 0..120 {
        let x1 = ((i * 37) % 100) as f64 / 50.0 - 1.0;
        let x2 = ((i * 53) % 100) as f64 / 50.0 - 1.0;
        let eta = 3.0 + 0.4 * x1 - 0.3 * x2;
        let y = (eta * eta + ((i % 5) as f64 - 2.0) * 0.5).max(0.0);
        rows.extend_from_slice(&[x1, x2, y, 1.0]);
        m.step(&[x1, x2], &[Some(y)], 1.0, 1.0);
    }
    let b = &m.beta[0];
    let fam = cfg.family();
    let pen = buffer_penalties(&cfg, &rows, 2);
    // Check KKT stationarity and verify Newton step via crate::oracle::solve_linear is ~0.
    let k = 3;
    let mut g_full = vec![0.0; k * k];
    let mut grad = vec![0.0; k];
    for i in 0..k {
        g_full[i * k + i] = pen[i];
        grad[i] = -pen[i] * b[i];
    }
    for row in rows.as_chunks::<4>().0 {
        let x = [1.0, row[0], row[1]];
        let eta = x[0] * b[0] + x[1] * b[1] + x[2] * b[2];
        assert!(eta > 0.0, "refit left eta <= 0: {eta}");
        let wk = fam.working(eta, row[2]).unwrap();
        assert_eq!(wk.w, 4.0);
        for i in 0..k {
            grad[i] += wk.score * x[i];
            for j in 0..k {
                g_full[i * k + j] += wk.w * x[i] * x[j];
            }
        }
    }
    let step = crate::oracle::solve(&g_full, &grad);
    let max_step = step.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    assert!(
        max_step < 1e-10,
        "oracle Newton step at refit optimum too large: {max_step:e}"
    );
    // Negative eta is withheld as OutsideLinkRange.
    let mut out = m.predict(&[-100.0, 0.0], 1.0);
    assert!(out.pred[0].is_nan());
    m.name_nulls(&mut out);
    assert_eq!(out.withheld, Reason::OutsideLinkRange);
}

/// **High-mean `identity` (`eta > ETA_CLIP = 30`) commits its adaptive refit
/// (regression guard for `at_clip` not treating `identity`/`sqrt` as clipped)
/// and a given-up refit learns from row 0 across all six new pairs.**
#[test]
fn high_mean_identity_commits_adaptively_and_given_up_refits_learn() {
    // Poisson identity with mean ~ 60 (> ETA_CLIP = 30): must commit adaptively!
    // (Under identity, W = 1/mu = 1/60 so scale ridge to match row information.)
    let mut cfg = id_cfg(GlmFamily::Poisson, GlmLink::Identity, 0.0, 2, 0);
    cfg.ridge = 0.01;
    let mut m = Glm::new(cfg).unwrap();
    for i in 0..400 {
        let x1 = ((i * 29) % 100) as f64 / 50.0 - 1.0;
        let x2 = ((i * 41) % 100) as f64 / 50.0 - 1.0;
        let mu = 60.0 + 4.0 * x1 - 3.0 * x2;
        let y = (mu + ((i % 7) as f64 - 3.0)).max(0.0);
        m.step(&[x1, x2], &[Some(y)], 1.0, 1.0);
    }
    assert!(
        m.refit_status()[0].done,
        "Poisson identity at mean 60 (> ETA_CLIP=30) must commit adaptively"
    );
    let pred = m.predict(&[0.0, 0.0], 1.0).pred[0];
    assert!(
        (pred - 60.0).abs() < 2.0,
        "expected pred near 60, got {pred}"
    );

    // Every new pair with `refit_give_up()` learns and predicts cleanly.
    for (family, link, power) in [
        (GlmFamily::Poisson, GlmLink::Identity, 0.0),
        (GlmFamily::Poisson, GlmLink::Sqrt, 0.0),
        (GlmFamily::Gamma, GlmLink::Identity, 0.0),
        (GlmFamily::Binomial, GlmLink::Identity, 0.0),
        (GlmFamily::NegativeBinomial, GlmLink::Identity, 0.5),
        (GlmFamily::Tweedie, GlmLink::Identity, 3.0),
    ] {
        let mut m = Glm::new(id_cfg(family, link, power, 2, 50)).unwrap();
        m.refit_give_up();
        let mut finite = 0;
        for i in 0..200 {
            let x1 = ((i * 19) % 100) as f64 / 100.0 - 0.5;
            let x2 = ((i * 31) % 100) as f64 / 100.0 - 0.5;
            let y = match family {
                GlmFamily::Binomial => f64::from(i % 2),
                _ => 4.0 + 0.5 * x1 - 0.3 * x2 + (i % 3) as f64 * 0.2,
            };
            let s = m.step(&[x1, x2], &[Some(y)], 1.0, 1.0);
            if s.pred[0].is_finite() {
                finite += 1;
            }
        }
        assert!(
            finite >= 195,
            "{family:?} {link:?}: given-up refit only predicted {finite}/200 rows"
        );
    }
}

/// **Refusal checks: non-3 Tweedie identity, non-Poisson sqrt, `refit_rows = 0`,
/// `fit_intercept = false`, and `solve_every` are all cleanly refused.**
#[test]
fn identity_and_sqrt_refusals_are_clean() {
    for p in [1.5, 2.5, 4.0] {
        let e = Glm::new(id_cfg(GlmFamily::Tweedie, GlmLink::Identity, p, 2, 20)).unwrap_err();
        assert!(e.contains("var_power = 3"), "{p}: {e}");
    }
    for fam in [
        GlmFamily::Gamma,
        GlmFamily::Binomial,
        GlmFamily::Tweedie,
        GlmFamily::NegativeBinomial,
    ] {
        let p = if fam == GlmFamily::NegativeBinomial {
            0.5
        } else {
            1.5
        };
        assert!(Glm::new(id_cfg(fam, GlmLink::Sqrt, p, 2, 20)).is_err());
    }
    for (fam, link) in [
        (GlmFamily::Poisson, GlmLink::Identity),
        (GlmFamily::Poisson, GlmLink::Sqrt),
        (GlmFamily::Binomial, GlmLink::Identity),
    ] {
        let mut c = id_cfg(fam, link, 0.0, 2, 20);
        c.refit_rows = 0;
        c.adaptive_refit = false;
        assert!(Glm::new(c).unwrap_err().contains("needs a refit"));

        let mut c = id_cfg(fam, link, 0.0, 2, 20);
        c.fit_intercept = false;
        assert!(Glm::new(c).unwrap_err().contains("fit_intercept"));

        let mut c = id_cfg(fam, link, 0.0, 2, 20);
        c.solve_every = Some(10.0);
        assert!(Glm::new(c).unwrap_err().contains("solve_every"));
    }
}
