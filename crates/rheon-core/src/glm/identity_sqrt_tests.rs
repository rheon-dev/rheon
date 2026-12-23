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
        se_gate: Default::default(),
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

/// **Wide-bracket, tiny-weight (`eta <= 0`), and large-scale (`y ~ 1e120..1e200`)
/// identity proximal roots match 160-digit exact roots within 3 ulps without
/// hitting `PROX_PASSES`.**
#[test]
fn identity_prox_roots_match_high_precision_on_wide_small_weight_and_large_scale() {
    let gamma = Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap();
    let nb = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap();
    let nb_big_a =
        Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1e200).unwrap();
    let ig = Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap();
    let binom = Family::new("glm", GlmFamily::Binomial, GlmLink::Identity, 0.0).unwrap();

    struct Case<'a> {
        label: &'a str,
        fam: &'a Family,
        eta: f64,
        c: f64,
        y: f64,
        exact: f64,
        max_ulps: f64,
        max_passes: u32,
    }
    let cases = [
        // Moderate finite IG cases where unsafeguarded convex Newton crawled 0.75x/pass.
        Case {
            label: "ig_moderate_zero_eta",
            fam: &ig,
            eta: 0.0,
            c: 4.525_074e-10,
            y: 1.166_295_1e7,
            exact: 2.695_308_815_127_614_4e-1,
            max_ulps: 3.0,
            max_passes: 20,
        },
        Case {
            label: "ig_moderate_pos_eta",
            fam: &ig,
            eta: 1.878_6e-4,
            c: 1.386_6e-11,
            y: 5.940_0e6,
            exact: 9.531_222_715_360_771e-2,
            max_ulps: 3.0,
            max_passes: 24,
        },
        // Rule 9 small weights (c = 1e-15, 1e-31, 1e-50) with eta <= 0.
        Case {
            label: "gamma_w1e-15_neg_eta",
            fam: &gamma,
            eta: -0.5,
            c: 1e-15,
            y: 2.0,
            exact: 6.324_554_820_336_841e-8,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "gamma_w1e-31_neg_eta",
            fam: &gamma,
            eta: -0.5,
            c: 1e-31,
            y: 2.0,
            exact: 6.324_555_320_336_754e-16,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "gamma_w1e-50_neg_eta",
            fam: &gamma,
            eta: -0.5,
            c: 1e-50,
            y: 2.0,
            exact: 2e-25,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "gamma_w1e-50_zero_eta",
            fam: &gamma,
            eta: 0.0,
            c: 1e-50,
            y: 2.0,
            exact: 2.714_417_616_594_906_7e-17,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_w1e-15_neg_eta",
            fam: &nb,
            eta: -0.5,
            c: 1e-15,
            y: 2.0,
            exact: 3.999_999_999_999_944e-15,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_w1e-31_neg_eta",
            fam: &nb,
            eta: -0.5,
            c: 1e-31,
            y: 2.0,
            exact: 4e-31,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_w1e-50_neg_eta",
            fam: &nb,
            eta: -0.5,
            c: 1e-50,
            y: 2.0,
            exact: 4e-50,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_w1e-50_zero_eta",
            fam: &nb,
            eta: 0.0,
            c: 1e-50,
            y: 2.0,
            exact: 1.414_213_562_373_095_2e-25,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "ig_w1e-15_neg_eta",
            fam: &ig,
            eta: -0.5,
            c: 1e-15,
            y: 2.0,
            exact: 1.587_380_053_950_672_6e-5,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "ig_w1e-31_neg_eta",
            fam: &ig,
            eta: -0.5,
            c: 1e-31,
            y: 2.0,
            exact: 7.368_062_996_828_371e-11,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "ig_w1e-50_neg_eta",
            fam: &ig,
            eta: -0.5,
            c: 1e-50,
            y: 2.0,
            exact: 3.419_951_893_353_394e-17,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "ig_w1e-50_zero_eta",
            fam: &ig,
            eta: 0.0,
            c: 1e-50,
            y: 2.0,
            exact: 3.760_603_093_086_217e-13,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "binom_w1e-15_neg_eta",
            fam: &binom,
            eta: -0.5,
            c: 1e-15,
            y: 0.5,
            exact: 9.999_999_999_999_971e-16,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "binom_w1e-50_neg_eta",
            fam: &binom,
            eta: -0.5,
            c: 1e-50,
            y: 0.5,
            exact: 1e-50,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "binom_w1e-50_zero_eta",
            fam: &binom,
            eta: 0.0,
            c: 1e-50,
            y: 0.5,
            exact: 7.071_067_811_865_476e-26,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "binom_w1e-30_eta_one",
            fam: &binom,
            eta: 1.0,
            c: 1e-30,
            y: 0.5,
            exact: 9.999_999_999_999_993e-1,
            max_ulps: 3.0,
            max_passes: 16,
        },
        // Large-s overflow safety (s^2 / s^3 / alpha*s would overflow without staged division).
        Case {
            label: "gamma_large_s_1e200",
            fam: &gamma,
            eta: 0.0,
            c: 1e300,
            y: 1e200,
            exact: 4.641_588_833_612_779e166,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_large_s_1e200",
            fam: &nb,
            eta: 0.0,
            c: 1e300,
            y: 1e200,
            exact: 4.641_588_833_612_779e166,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "nb_large_alpha_s_inf",
            fam: &nb_big_a,
            eta: 0.0,
            c: 1e300,
            y: 1e200,
            exact: 1e100,
            max_ulps: 3.0,
            max_passes: 16,
        },
        Case {
            label: "ig_large_s_1e120",
            fam: &ig,
            eta: 0.0,
            c: 1e300,
            y: 1e120,
            exact: 9.999_999_999_999_998e104,
            max_ulps: 3.0,
            max_passes: 16,
        },
        // Non-convex IG with tiny c (exercises r1 analytical bracket).
        Case {
            label: "ig_nonconvex_tiny_c",
            fam: &ig,
            eta: 10.0,
            c: 1e-30,
            y: 1.0,
            exact: 10.0,
            max_ulps: 3.0,
            max_passes: 10,
        },
    ];

    for case in cases {
        let r = exact_step_root(
            case.fam,
            case.eta,
            case.c,
            case.y,
            case.fam.mean(case.eta).map(|(_, m)| m),
        )
        .unwrap_or_else(|| panic!("{}: expected root, got None", case.label));
        assert!(
            r.passes < PROX_PASSES && r.passes <= case.max_passes,
            "{}: took {} passes (cap {}, PROX_PASSES={PROX_PASSES})",
            case.label,
            r.passes,
            case.max_passes
        );
        let ulps = (r.u - case.exact).abs() / (f64::EPSILON * case.exact.abs());
        assert!(
            ulps <= case.max_ulps,
            "{}: got {:.17e}, exact {:.17e}, err {ulps:.3} ulps > {}",
            case.label,
            r.u,
            case.exact,
            case.max_ulps
        );
    }
}

/// **Ordinary steady-stream identity rows close in <= 6 passes (not 52 passes
/// of alternating one-sided bisection).**
#[test]
fn identity_steady_stream_prox_roots_converge_in_few_passes() {
    let gamma = Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap();
    let nb = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap();
    let ig = Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap();
    let binom = Family::new("glm", GlmFamily::Binomial, GlmLink::Identity, 0.0).unwrap();

    let cases: &[(&str, &Family, f64, f64, f64, f64)] = &[
        ("gamma", &gamma, 10.0, 1e-4, 1.0, 9.999_990_999_992_8),
        ("nb", &nb, 10.0, 1e-4, 1.0, 9.999_991_818_176_476),
        ("ig", &ig, 10.0, 1e-4, 1.0, 9.999_999_099_999_847),
        ("binom", &binom, 0.6, 1e-4, 0.3, 5.998_750_650_553_852e-1),
    ];

    for &(label, fam, eta, c, y, exact) in cases {
        let r = exact_step_root(fam, eta, c, y, fam.mean(eta).map(|(_, m)| m)).unwrap();
        assert!(
            r.passes <= 6,
            "{label} steady-stream row took {} passes (expected <= 6)",
            r.passes
        );
        let ulps = (r.u - exact).abs() / (f64::EPSILON * exact.abs());
        assert!(
            ulps <= 3.0,
            "{label}: got {:.17e}, exact {:.17e}, err {ulps:.3} ulps",
            r.u,
            exact
        );
    }
}

/// **End-to-end Rule 9 tiny-weight rows (`w = 1e-15`, `w = 1e-50`) at `eta <= 0`
/// and moderate finite IG steps incur zero `solve_failures` on `Glm`.**
#[test]
fn identity_small_weight_rows_with_nonpositive_eta_incur_zero_solve_failures() {
    for (family, power, y) in [
        (GlmFamily::Gamma, 0.0, 2.0),
        (GlmFamily::NegativeBinomial, 1.0, 2.0),
        (GlmFamily::Tweedie, 3.0, 2.0),
        (GlmFamily::Binomial, 0.0, 0.5),
    ] {
        for eta0 in [-0.5, 0.0] {
            for w in [1e-15, 1e-50] {
                let mut m = Glm::new(id_cfg(family, GlmLink::Identity, power, 1, 10)).unwrap();
                m.refit_give_up();
                m.beta[0] = vec![eta0, 0.0];
                m.gram[0] = vec![10.0, 0.0, 10.0];
                m.w_target[0] = 5.0;
                m.step(&[0.0], &[Some(y)], 1.0, w);
                assert_eq!(
                    m.solve_failures(),
                    0,
                    "{family:?} eta0={eta0} w={w:e}: spurious solve_failure"
                );
                assert!(
                    m.beta[0].iter().all(|v| v.is_finite()),
                    "{family:?} eta0={eta0} w={w:e}: non-finite beta {:?}",
                    m.beta[0]
                );
                assert!(
                    m.beta[0][0] > eta0,
                    "{family:?} eta0={eta0} w={w:e}: prox_learn did not step toward y={y} (beta={:?})",
                    m.beta[0]
                );
            }
        }
    }

    // Moderate finite IG row (eta = 0, q = 1/11, w = 4.9775814e-9 => c = 4.525074e-10, y = 1.1662951e7).
    let mut m = Glm::new(id_cfg(GlmFamily::Tweedie, GlmLink::Identity, 3.0, 1, 10)).unwrap();
    m.refit_give_up();
    m.beta[0] = vec![0.0, 0.0];
    m.gram[0] = vec![10.0, 0.0, 10.0];
    m.w_target[0] = 5.0;
    m.step(&[0.0], &[Some(1.166_295_1e7)], 1.0, 4.977_581_4e-9);
    assert_eq!(m.solve_failures(), 0, "moderate IG row hit solve_failures");
    assert!(m.beta[0].iter().all(|v| v.is_finite()));
    assert!(
        m.beta[0][0] > 0.25,
        "moderate IG row moved to wrong beta={:?}",
        m.beta[0]
    );
}

/// **`nb_identity_root` preserves full double precision in the `c ≈ eta`
/// cancellation zone (`alpha = 1, eta = 1, c = 1, y = 1e-10..1e-60`) via the
/// Sterbenz-gated Horner form.**
#[test]
fn nb_identity_cancellation_near_c_eq_eta_stays_within_three_ulps() {
    let nb1 = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap();
    let nb10 = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 10.0).unwrap();

    let cases: &[(&str, &Family, f64, f64, f64, f64)] = &[
        (
            "nb_c_eq_eta_y1e-10",
            &nb1,
            1.0,
            1.0,
            1e-10,
            4.641_588_833_612_779e-4,
        ),
        (
            "nb_c_eq_eta_y1e-20",
            &nb1,
            1.0,
            1.0,
            1e-20,
            2.154_434_690_031_883_8e-7,
        ),
        ("nb_c_eq_eta_y1e-60", &nb1, 1.0, 1.0, 1e-60, 1e-20),
        (
            "nb_c_gt_eta_y1e-20",
            &nb1,
            1.0,
            1.0 + 1e-12,
            1e-20,
            9.998_111_728_429_543e-9,
        ),
        (
            "nb_c_lt_eta_y1e-20",
            &nb1,
            1.0,
            1.0 - 1e-12,
            1e-20,
            1.004_952_039_603_09e-6,
        ),
        ("nb_alpha10_c_eq_eta_y1e-60", &nb10, 1.0, 1.0, 1e-60, 0.9),
        (
            "nb_alpha10_c_gt_eta_y1e-60",
            &nb10,
            1.0,
            1.0 + 1e-12,
            1e-60,
            8.999_999_999_998_889e-1,
        ),
    ];

    for &(label, fam, eta, c, y, exact) in cases {
        let r = exact_step_root(fam, eta, c, y, fam.mean(eta).map(|(_, m)| m))
            .unwrap_or_else(|| panic!("{label}: expected root, got None"));
        assert!(
            r.passes < PROX_PASSES,
            "{label}: exhausted PROX_PASSES ({})",
            r.passes
        );
        let ulps = (r.u - exact).abs() / (f64::EPSILON * exact.abs());
        assert!(
            ulps <= 3.0,
            "{label}: got {:.17e}, exact {:.17e}, err {ulps:.3} ulps",
            r.u,
            exact
        );
    }
}

/// **Rescaled monotone (`eta < y`, `ch` underflow) and lower-root solvers keep
/// `IG(1, 1e-30, 1e100)`, `Gamma(0, w=1e-90, y=1e250)`, and `IG(1, 1e-100, 1e-120)`
/// accurate to `<= 3 ulps` and prevent `+1e25` Gram spikes in `Glm`.**
#[test]
fn rescaled_monotone_and_lower_root_avoid_ch_underflow_and_gram_spikes() {
    let gamma = Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap();
    let nb = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap();
    let ig = Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap();

    let cases: &[(&str, &Family, f64, f64, f64, f64)] = &[
        (
            "ig_eta1_c1e-30_y1e100",
            &ig,
            1.0,
            1e-30,
            1e100,
            3.162_277_660_168_379_5e17,
        ),
        (
            "gamma_eta0_c1e-90_y1e250",
            &gamma,
            0.0,
            1e-90,
            1e250,
            2.154_434_690_031_884e53,
        ),
        ("nb_eta0_c1e-100_y1e250", &nb, 0.0, 1e-100, 1e250, 1e50),
        (
            "ig_lower_underflow_y1e-120",
            &ig,
            1.0,
            1e-100,
            1e-120,
            1e-120,
        ),
        (
            "ig_a1_zero_lower_wins_y1e-201",
            &ig,
            1e150,
            1e100,
            1e-201,
            1e-201,
        ),
    ];

    for &(label, fam, eta, c, y, exact) in cases {
        let r = exact_step_root(fam, eta, c, y, fam.mean(eta).map(|(_, m)| m))
            .unwrap_or_else(|| panic!("{label}: expected root, got None"));
        assert!(
            r.passes < PROX_PASSES,
            "{label}: exhausted PROX_PASSES ({})",
            r.passes
        );
        let ulps = (r.u - exact).abs() / (f64::EPSILON * exact.abs());
        assert!(
            ulps <= 3.0,
            "{label}: got {:.17e}, exact {:.17e}, err {ulps:.3} ulps",
            r.u,
            exact
        );
    }

    // Direct `Glm::prox_learn` on `Gamma(eta0 = 0.0, w = 1e-90, q = 1.0, y = 1e250)`:
    // before rescaling, `u` collapsed to ~2.225e-58 and injected `cw = w / u^2 ≈ +2.02e25`
    // into `gram[0][0]`, permanently freezing `beta`.
    let mut m = Glm::new(id_cfg(GlmFamily::Gamma, GlmLink::Identity, 0.0, 1, 10)).unwrap();
    m.refit_give_up();
    m.beta[0] = vec![0.0, 0.0];
    m.gram[0] = vec![0.0, 0.0, 0.0];
    m.w_target[0] = 5.0;
    m.ensure_work();
    m.work.x.copy_from_slice(&[1.0, 0.0]);
    m.work.pen = vec![0.0, 1.0];
    m.work.ridge = Some(1.0);
    let g_before = m.gram[0][0];
    assert!(
        m.prox_learn(0, 1e-90, 1e250, 0.0, None, false, 0.0),
        "Gamma(0, w=1e-90, q=1, y=1e250) prox_learn should succeed"
    );
    assert_eq!(m.solve_failures(), 0, "Gamma tiny-weight large-y failed");
    assert!(m.beta[0].iter().all(|v| v.is_finite()));
    let dg00 = m.gram[0][0] - g_before;
    assert!(
        (0.0..1e-100).contains(&dg00),
        "Gamma(0, w=1e-90, y=1e250) spiked gram[0][0] by dg00={dg00:e} (beta={:?})",
        m.beta[0]
    );
    let expected_gamma = 2.154_434_690_031_884e53;
    let ulps = (m.beta[0][0] - expected_gamma).abs() / (f64::EPSILON * expected_gamma);
    assert!(
        ulps <= 3.0,
        "Gamma prox_learn beta[0][0]={:.17e} vs expected {:.17e} ({ulps:.3} ulps)",
        m.beta[0][0],
        expected_gamma
    );

    // End-to-end `Glm::step` within `INPUT_BOUND = 1e100`:
    // (a) `IG(eta0 = 1.0, w = 1e-30, y = 1e100)` (`q = 1 / (10 + 5/6)`): `ch = c / y^3 = 0` without rescale.
    let mut m_ig = Glm::new(id_cfg(GlmFamily::Tweedie, GlmLink::Identity, 3.0, 1, 10)).unwrap();
    m_ig.refit_give_up();
    m_ig.beta[0] = vec![1.0, 0.0];
    m_ig.gram[0] = vec![10.0, 0.0, 10.0];
    m_ig.w_target[0] = 5.0;
    let g_before_ig = m_ig.gram[0][0];
    m_ig.step(&[0.0], &[Some(1e100)], 1.0, 1e-30);
    assert_eq!(m_ig.solve_failures(), 0);
    let expected_ig = 1.743_048_508_002_861e17;
    let ulps_ig = (m_ig.beta[0][0] - expected_ig).abs() / (f64::EPSILON * expected_ig);
    assert!(
        ulps_ig <= 3.0,
        "IG step beta[0][0]={:.17e} vs expected {:.17e} ({ulps_ig:.3} ulps)",
        m_ig.beta[0][0],
        expected_ig
    );
    assert!(m_ig.gram[0][0] - g_before_ig < 1e-80);

    // (b) `Gamma(eta0 = 0.0, w = 1e-100, y = 1e100)` with `gram = 1e20` (`ch = 1e-320` underflow).
    let mut m_g = Glm::new(id_cfg(GlmFamily::Gamma, GlmLink::Identity, 0.0, 1, 10)).unwrap();
    m_g.refit_give_up();
    m_g.beta[0] = vec![0.0, 0.0];
    m_g.gram[0] = vec![1e20, 0.0, 1e20];
    m_g.w_target[0] = 5.0;
    let g_before_g = m_g.gram[0][0];
    m_g.step(&[0.0], &[Some(1e100)], 1.0, 1e-100);
    assert_eq!(m_g.solve_failures(), 0);
    let expected_g_step = 2.154_434_690_031_883_8e-7;
    let ulps_g = (m_g.beta[0][0] - expected_g_step).abs() / (f64::EPSILON * expected_g_step);
    assert!(
        ulps_g <= 3.0,
        "Gamma step beta[0][0]={:.17e} vs expected {:.17e} ({ulps_g:.3} ulps)",
        m_g.beta[0][0],
        expected_g_step
    );
    assert!(m_g.gram[0][0] - g_before_g < 1e-80);
}

/// **Infinite `ch` and extreme negative `eh` (near `-1.7e308`) never evaluate
/// `0.0 * inf = NaN` and stay within `<= 3 ulps` across Gamma, NB, and IG.**
#[test]
fn infinite_ch_and_extreme_negative_eh_never_produce_nan_or_wrong_root() {
    let gamma = Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap();
    let nb = Family::new("glm", GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0).unwrap();
    let ig = Family::new("glm", GlmFamily::Tweedie, GlmLink::Identity, 3.0).unwrap();

    let cases: &[(&str, &Family, f64, f64, f64, f64)] = &[
        // eh = -1.7e308 and ch = +inf: rescaled monotone path solves exact non-y root.
        (
            "gamma_eh_neg1p7e308_ch_inf",
            &gamma,
            -1.7e307,
            1e308,
            0.1,
            0.098_355_454_767_956_05,
        ),
        (
            "nb_eh_neg1p7e308_ch_inf",
            &nb,
            -1.7e307,
            1e308,
            0.1,
            0.084_434_227_694_794_21,
        ),
        (
            "ig_eh_neg1p7e308_ch_inf",
            &ig,
            -1.7e307,
            1e308,
            0.1,
            0.099_830_861_149_952_35,
        ),
        // eh = -1.7e308 and ch = +inf with c >> |eta|: exact root is y.
        (
            "nb_eh_neg1p7e308_y_exact",
            &nb,
            -1.7e208,
            1e308,
            1e-100,
            1e-100,
        ),
        // Direct ch.is_infinite() with moderate eh (eh = 1.0 and eh = -1e100): exact y, 0 passes.
        ("gamma_ch_inf_pos_eh", &gamma, 1e-200, 1e100, 1e-201, 1e-201),
        ("nb_ch_inf_pos_eh", &nb, 1e-200, 1e100, 1e-201, 1e-201),
        ("ig_ch_inf_pos_eh", &ig, 1e-200, 1e100, 1e-201, 1e-201),
        ("gamma_ch_inf_neg_eh", &gamma, -1.0, 1e250, 1e-100, 1e-100),
        ("nb_ch_inf_neg_eh", &nb, -1.0, 1e250, 1e-100, 1e-100),
        ("ig_ch_inf_neg_eh", &ig, -1.0, 1e250, 1e-100, 1e-100),
    ];

    for &(label, fam, eta, c, y, exact) in cases {
        let r = exact_step_root(fam, eta, c, y, fam.mean(eta).map(|(_, m)| m))
            .unwrap_or_else(|| panic!("{label}: expected root, got None"));
        assert!(
            r.u.is_finite() && r.mu.is_finite(),
            "{label}: non-finite {r:?}"
        );
        assert!(
            r.passes < PROX_PASSES,
            "{label}: exhausted PROX_PASSES ({})",
            r.passes
        );
        let ulps = (r.u - exact).abs() / (f64::EPSILON * exact.abs());
        assert!(
            ulps <= 3.0,
            "{label}: got {:.17e}, exact {:.17e}, err {ulps:.3} ulps",
            r.u,
            exact
        );
    }
}

/// **Pure safe-Rust IEEE-754 `frexp_f64` / `ldexp_f64` / `scaled_ratio` round-trip
/// exact normals and subnormals, round ties to even into subnormals, and avoid
/// intermediate overflow/underflow.**
#[test]
fn safe_ieee754_frexp_ldexp_and_scaled_ratio_are_bit_exact() {
    let tiny = f64::from_bits(1);
    let max_subnormal = f64::from_bits((1u64 << 52) - 1);
    for x in [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        0.75,
        2.0,
        std::f64::consts::PI,
        -std::f64::consts::E,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        tiny,
        -tiny,
        max_subnormal,
        -max_subnormal,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let (m, e) = prox::frexp_f64(x);
        if x != 0.0 && x.is_finite() {
            assert!(
                m.abs() >= 0.5 && m.abs() < 1.0,
                "frexp({x:e}) mantissa {m} out of [0.5, 1)"
            );
            assert_eq!(m.is_sign_negative(), x.is_sign_negative());
        }
        let back = prox::ldexp_f64(m, e);
        assert_eq!(back.to_bits(), x.to_bits(), "round-trip failed for {x:e}");
    }
    // Ties-to-even at the smallest subnormal boundary:
    // 0.5 * 2^-1074 = 2^-1075 (exact tie between 0 and 2^-1074) -> rounds to even (0.0).
    assert_eq!(prox::ldexp_f64(0.5, -1074).to_bits(), 0.0_f64.to_bits());
    // (0.5 + 2^-53) * 2^-1074 > 2^-1075 -> rounds up to 2^-1074 = tiny.
    let just_above_half = f64::from_bits(0.5_f64.to_bits() + 1);
    assert_eq!(
        prox::ldexp_f64(just_above_half, -1074).to_bits(),
        tiny.to_bits()
    );
    // Overflow and deep underflow preserve sign.
    assert_eq!(prox::ldexp_f64(0.75, 1025), f64::INFINITY);
    assert_eq!(prox::ldexp_f64(-0.75, 1025), f64::NEG_INFINITY);
    assert_eq!(prox::ldexp_f64(0.75, -1076).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        prox::ldexp_f64(-0.75, -1076).to_bits(),
        (-0.0_f64).to_bits()
    );

    // Overflow/underflow-free `scaled_ratio`:
    // (1e-90 * 1e250) / (1e53)^3 = 1e160 / 1e159 = 10.0, even though (1e250)^3 would overflow.
    let r = prox::scaled_ratio(&[1e-90, 1e250], &[1e53, 1e53, 1e53]);
    assert!((r - 10.0).abs() <= 4.0 * f64::EPSILON * 10.0, "got {r}");
    // (1e300 * 1e300) / (1e300 * 1e300) = 1.0 despite numerator/denominator overflowing f64.
    assert_eq!(prox::scaled_ratio(&[1e300, 1e300], &[1e300, 1e300]), 1.0);
    // (1e-300 * 1e-300) / (1e-300 * 1e-300) = 1.0 despite products underflowing f64.
    assert_eq!(
        prox::scaled_ratio(&[1e-300, 1e-300], &[1e-300, 1e-300]),
        1.0
    );
    // Subnormal round-trip inside scaled_ratio.
    assert_eq!(prox::scaled_ratio(&[tiny, 2.0], &[tiny]), 2.0);
    assert_eq!(prox::scaled_ratio(&[0.0, 1e300], &[1e-300]), 0.0);
}
