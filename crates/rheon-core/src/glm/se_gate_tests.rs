//! `glm`'s linear-predictor SE gate `s²(x) = φ ρ x̃'(G + P)⁻¹ x̃ ≤ c²` and
//! bank noise-gate statistic `error_inflation = √(1 + W(η̂(x)) ρ q(x))`
//! (PLAN 693).

use super::tests::{cfg_of, stream_of};
use super::*;

fn unpack_dense(packed: &[f64], pen: &[f64], p0: f64, k: usize) -> Vec<f64> {
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut v = packed[at(i, j)];
            if i == j {
                v += if i == 0 { p0 } else { pen[i] };
            }
            a[i * k + j] = v;
            a[j * k + i] = v;
        }
    }
    a
}

fn oracle_matrix_and_pen(m: &Glm, j: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = m.cfg.k_total();
    let nf = m.cfg.n_features;
    let mut pen = Vec::with_capacity(k);
    penalties_into(
        &m.cfg,
        m.ridge_now(j),
        &m.x_square[j * nf..(j + 1) * nf],
        &mut pen,
    );
    let p0 = if m.cfg.fit_intercept && m.gram[j][0] < RESCALE_MIN_G00 {
        m.cfg.ridge
    } else {
        pen[0]
    };
    let g_dense = unpack_dense(&m.gram[j], &vec![0.0; k], 0.0, k);
    let a = unpack_dense(&m.gram[j], &pen, p0, k);
    let mut p_eff = pen;
    if !p_eff.is_empty() {
        p_eff[0] = p0;
    }
    (a, g_dense, p_eff)
}

fn oracle_q(m: &Glm, j: usize, x: &[f64]) -> f64 {
    let k = m.cfg.k_total();
    let (a, _, _) = oracle_matrix_and_pen(m, j);
    let mut x_aug = Vec::with_capacity(k);
    if m.cfg.fit_intercept {
        x_aug.push(1.0);
    }
    x_aug.extend_from_slice(x);
    crate::oracle::quad_form(&a, &x_aug)
}

fn oracle_q_from_lower(l: &[f64], k: usize, fit_intercept: bool, x: &[f64]) -> f64 {
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = 0.0;
            for r in 0..=j {
                s += l[at(i, r)] * l[at(j, r)];
            }
            a[i * k + j] = s;
            a[j * k + i] = s;
        }
    }
    let mut x_aug = Vec::with_capacity(k);
    if fit_intercept {
        x_aug.push(1.0);
    }
    x_aug.extend_from_slice(x);
    crate::oracle::quad_form(&a, &x_aug)
}

pub(super) fn oracle_edf(m: &Glm, j: usize) -> f64 {
    let k = m.cfg.k_total();
    let (a, g, _) = oracle_matrix_and_pen(m, j);
    let inv = crate::oracle::inverse(&a);
    let mut tr = 0.0;
    for i in 0..k {
        for c in 0..k {
            tr += g[i * k + c] * inv[c * k + i];
        }
    }
    tr
}

/// Test-first reproduction (Q8): Poisson stream of mean `0.05` (`W̄ = 0.05`)
/// has a query row with `q(x) ≈ 78.5` (`W̄ · q ≈ 3.93 ≤ 4`, so 691's
/// dimensionless cut serves it even though `s²(x) = 78.5`, `SE(η̂) ≈ 8.9`).
/// The SE gate on `η`'s own scale must withhold it as `NotIdentified`.
#[test]
fn poisson_rare_event_at_691_cut_is_withheld() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1e-6,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 200)
    })
    .unwrap();
    for i in 0..200 {
        let x = if i % 2 == 0 { 1.0 } else { -1.0 };
        m.step(&[x], &[Some(0.05)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let q = oracle_q(&m, 0, &[28.0]);
    let wbar = m.gram[0][0] / m.w_target[0];
    assert!(
        q > 75.0 && wbar * q < 4.0,
        "setup: expected s² > 75 and W̄·q < 4, got q={q}, W̄={wbar}"
    );
    let step = m.predict_reported(&[28.0], &[None], 1.0);
    assert!(
        step.pred[0].is_nan() && step.withheld == crate::Reason::NotIdentified,
        "rare-event Poisson row with s²={q:.1} was not withheld: {step:?}"
    );
}

/// Test-first reproduction (Q8): balanced binomial (`p = 0.5`, `W̄ = 0.25`)
/// has a query row with `q(x) ≈ 14.6` (`W̄ · q ≈ 3.65 ≤ 4`, so 691 serves a
/// row whose log-odds SE is `≈ 3.8`, probability anywhere in `0.02..0.98`).
/// The SE gate on `η`'s own scale must withhold it as `NotIdentified`.
#[test]
fn balanced_binomial_at_691_cut_is_withheld() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1e-6,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Binomial, 1, 0)
    })
    .unwrap()
    .unlevelled();
    for i in 0..200 {
        let x = if i % 2 == 0 { 1.0 } else { -1.0 };
        m.step(&[x], &[Some(0.5)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let q = oracle_q(&m, 0, &[27.0]);
    let wbar = m.gram[0][0] / m.w_target[0];
    assert!(
        q > 12.0 && wbar * q < 4.0,
        "setup: expected s² > 12 and W̄·q < 4, got q={q}, W̄={wbar}"
    );
    let step = m.predict_reported(&[27.0], &[None], 1.0);
    assert!(
        step.pred[0].is_nan() && step.withheld == crate::Reason::NotIdentified,
        "balanced binomial row with s²={q:.1} was not withheld: {step:?}"
    );
}

/// Test-first reproduction (Q8 item 4): a feature constant at `3.0` for 25
/// rows and then queried at `100.0` carries prior variance `97² / R ≈ 9,409`
/// under the `A` form (`q`), whereas 691's `A G A` form read `v ≈ 0.04` and
/// served it.
#[test]
fn flat_feature_first_move_is_withheld_by_a_form() {
    let mut flat = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 25, 11).iter().enumerate() {
        flat.step(
            &[x[0], 3.0],
            &[Some(*y)],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let q = oracle_q(&flat, 0, &[0.0, 100.0]);
    assert!(
        (q - 97.0 * 97.0).abs() < 2.0,
        "expected prior variance ~9409, got {q}"
    );
    let jump = flat.predict_reported(&[0.0, 100.0], &[None], 1.0);
    assert!(
        jump.pred[0].is_nan() && jump.withheld == crate::Reason::NotIdentified,
        "flat-then-100 row with s²={q:.1} was not withheld: {jump:?}"
    );
}

/// Test-first reproduction (Q8): `Glm` answers `error_inflation_into`,
/// `error_inflation_gate_into`, and `row_error_inflation_into`.
#[test]
fn glm_answers_error_inflation_trait_methods() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 40, 5).iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    assert_eq!(out.len(), 1);
    assert!(out[0].is_finite() && out[0] >= 1.0);

    assert!(m.row_error_inflation_into(&[0.5, -0.3], 1.0, &mut out));
    assert_eq!(out.len(), 1);
    assert!(out[0].is_finite() && out[0] >= 1.0);

    let mut gate = Vec::new();
    assert!(m.error_inflation_gate_into(&[0.5, -0.3], 1.0, &mut gate, 2.0));
    assert_eq!(gate, out);
}

/// Exact oracle (Q8): `row_quad` from cached / fresh / cadence-held Cholesky
/// factors matches `crate::oracle::quad_form` (LU on `G + P`) across per-row
/// steps, cadence held factors, save/restore, intercept on/off, and all three
/// `standardize` modes.
#[test]
fn row_quad_matches_oracle_lu_across_modes_cadence_and_restore() {
    let data = stream_of(GlmFamily::Poisson, 3, 45, 17);
    let qx = [0.75, -1.25];
    for standardize in [Some(true), Some(false), None] {
        for fit_intercept in [true, false] {
            for hl in [f64::INFINITY, 25.0] {
                let mut m = Glm::new(GlmCfg {
                    decay: Decay::Halflife(hl),
                    ridge: 1.5,
                    fit_intercept,
                    min_weight: 0.0,
                    standardize,
                    ..cfg_of(GlmFamily::Poisson, 2, 15)
                })
                .unwrap();
                for (t, (x, y)) in data.iter().enumerate() {
                    m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                    if t >= 2 && t % 7 == 0 {
                        let got = m.row_quad(0, &qx).expect("finite q");
                        let want = oracle_q(&m, 0, &qx);
                        let rel = (got - want).abs() / want.max(1.0);
                        assert!(
                            rel < 1e-12,
                            "std={standardize:?} int={fit_intercept} hl={hl} t={t}: got={got} want={want}"
                        );
                    }
                }
                // Save & restore must preserve `q`, `s²`, and `error_inflation`
                // to rounding (and `predict` to the bit).
                let restored = Glm::restore(&m.state()).unwrap();
                let q_live = m.row_quad(0, &qx).unwrap();
                let q_rest = restored.row_quad(0, &qx).unwrap();
                assert!((q_live - q_rest).abs() <= 1e-13 * q_live.max(1.0));
                assert_eq!(
                    m.predict(&qx, 1.0).pred[0].to_bits(),
                    restored.predict(&qx, 1.0).pred[0].to_bits()
                );
                let mut i_live = Vec::new();
                let mut i_rest = Vec::new();
                m.row_error_inflation_into(&qx, 1.0, &mut i_live);
                restored.row_error_inflation_into(&qx, 1.0, &mut i_rest);
                assert!((i_live[0] - i_rest[0]).abs() <= 1e-13 * i_live[0]);
            }
        }
    }

    // Cadence held factor: `row_quad` matches LU on `L_held L_heldᵀ`, and
    // zero-weight decay preserves `s² = ρ q` against `decay_share_held`.
    let mut cad = Glm::new(GlmCfg {
        decay: Decay::Halflife(12.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        solve_every: Some(50.0),
        max_rows_between_solves: Some(50),
        ..cfg_of(GlmFamily::Poisson, 2, 16)
    })
    .unwrap();
    for (t, (x, y)) in data.iter().enumerate() {
        cad.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert!(cad.on_cadence(0));
    let held = cad.schedule.as_ref().unwrap().held[0].as_ref().unwrap();
    let want_held = oracle_q_from_lower(&held.factor, cad.cfg.k_total(), true, &qx);
    let got_held = cad.row_quad(0, &qx).unwrap();
    assert!((got_held - want_held).abs() / want_held < 1e-12);
    let s2_before = cad.linear_predictor_var(0, &qx).unwrap();
    for _ in 0..40 {
        cad.step(&[0.0, 0.0], &[None], 1.0, 0.0);
    }
    let s2_after = cad.linear_predictor_var(0, &qx).unwrap();
    assert!(
        (s2_before - s2_after).abs() / s2_before < 1e-11,
        "cadence s² drifted across zero-weight decay: before={s2_before} after={s2_after}"
    );
    let cad_rest = Glm::restore(&cad.state()).unwrap();
    assert_eq!(
        cad.linear_predictor_var(0, &qx).unwrap().to_bits(),
        cad_rest.linear_predictor_var(0, &qx).unwrap().to_bits()
    );
}

/// Cross-model identity (Q8): under Gamma + log link, `W(η) = 1` identically,
/// so `G` is the plain weighted Gram `X'X` and `Glm::row_quad` equals
/// `Rls::row_gram_leverage_into` `h_unit` (and `row_error_inflation_into`
/// matches `Rls::row_error_inflation_into`) to rounding at matching penalty.
#[test]
fn gamma_log_link_q_and_error_inflation_equal_rls() {
    let delta = 2.5;
    let mut glm = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: delta,
        fit_intercept: false,
        min_weight: 0.0,
        standardize: Some(false),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap()
    .unlevelled();
    let mut rls = crate::Rls::new(crate::RlsCfg {
        n_features: 2,
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
        delta,
        fit_intercept: false,
        min_weight: 0.0,
        constraints: None,
        coef_prior: None,
    })
    .unwrap();
    let data = stream_of(GlmFamily::Gamma, 3, 50, 29);
    let qx = [1.3, -0.7];
    let (mut h_unit, mut g_inv_x, mut diag) = (Vec::new(), Vec::new(), Vec::new());
    let (mut infl_glm, mut infl_rls) = (Vec::new(), Vec::new());
    for (t, (x, y)) in data.iter().enumerate() {
        let d = if t == 0 { 0.0 } else { 1.0 };
        glm.step(&x[..2], &[Some(*y)], d, 1.0);
        rls.step(&x[..2], &[Some(*y)], d, 1.0);
        if t >= 3 {
            let q_glm = glm.row_quad(0, &qx).unwrap();
            assert!(rls.row_gram_leverage_into(
                &qx,
                0.0,
                false,
                &mut h_unit,
                &mut g_inv_x,
                &mut diag
            ));
            let rel_q = (q_glm - h_unit[0]).abs() / h_unit[0];
            assert!(rel_q < 1e-12, "t={t}: q_glm={q_glm} rls_h={}", h_unit[0]);

            assert!(glm.row_error_inflation_into(&qx, 0.0, &mut infl_glm));
            assert!(rls.row_error_inflation_into(&qx, 0.0, &mut infl_rls));
            let rel_i = (infl_glm[0] - infl_rls[0]).abs() / infl_rls[0];
            assert!(
                rel_i < 1e-12,
                "t={t}: infl_glm={} infl_rls={}",
                infl_glm[0],
                infl_rls[0]
            );
        }
    }
}

fn sample_stream(family: GlmFamily, link: GlmLink, n: usize, seed: u64) -> Vec<([f64; 2], f64)> {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 693);
    (0..n)
        .map(|_| {
            let x = [rng.normal(), rng.normal()];
            let y = match family {
                GlmFamily::Poisson | GlmFamily::NegativeBinomial => {
                    let mu = (0.5 + 0.3 * x[0] - 0.25 * x[1]).exp();
                    rng.poisson(mu)
                }
                GlmFamily::Binomial => {
                    let eta = 0.2 + 0.5 * x[0] - 0.4 * x[1];
                    let p = 1.0 / (1.0 + (-eta).exp());
                    if rng.f64() < p { 1.0 } else { 0.0 }
                }
                GlmFamily::Gamma => {
                    let mu = if link == GlmLink::Inverse {
                        1.0 / (1.5 + 0.1 * x[0].clamp(-2.0, 2.0) - 0.1 * x[1].clamp(-2.0, 2.0))
                    } else {
                        (0.4 + 0.25 * x[0] - 0.2 * x[1]).exp()
                    };
                    -0.5 * mu * (rng.f64().ln() + rng.f64().ln())
                }
                GlmFamily::Tweedie => {
                    let mu = if link == GlmLink::Power {
                        let eta = (1.5 + 0.1 * x[0].clamp(-2.0, 2.0) - 0.1 * x[1].clamp(-2.0, 2.0))
                            .max(0.2);
                        eta.powf(-2.0)
                    } else {
                        (0.4 + 0.25 * x[0] - 0.2 * x[1]).exp()
                    };
                    let n_p = rng.poisson(mu.sqrt()) as u64;
                    if n_p == 0 {
                        0.0
                    } else {
                        let mut s = 0.0;
                        for _ in 0..n_p {
                            s += -rng.f64().ln();
                        }
                        s * mu.sqrt()
                    }
                }
            };
            (x, y)
        })
        .collect()
}

/// One rule, two code paths (Q8): with `refit_rows = 0`, on the exact row
/// `Level::identified` passes, `s²(x̄)` at the features' weighted means equals
/// `Level::identified`'s variance `≤ 1/16`, and the next row at `x̄` is served.
#[test]
fn first_row_at_feature_means_matches_level_identified() {
    for (fam, seed) in [(GlmFamily::Poisson, 31), (GlmFamily::Binomial, 37)] {
        for hl in [f64::INFINITY, 30.0] {
            let mut m = Glm::new(GlmCfg {
                decay: Decay::Halflife(hl),
                ridge: 1.0,
                min_weight: 0.0,
                standardize: Some(true),
                ..cfg_of(fam, 2, 0)
            })
            .unwrap();
            let data = sample_stream(fam, fam.default_link(), 120, seed);
            let mut unlocked_at = None;
            for (t, (x, y)) in data.iter().enumerate() {
                let was_waiting = m.waits(0);
                m.step(x, &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                if was_waiting && !m.waits(0) {
                    unlocked_at = Some(t);
                    break;
                }
            }
            let t_id = unlocked_at.expect("level should identify");
            let x_bar = m.x_mean.clone();
            let s2_bar = m.linear_predictor_var(0, &x_bar).unwrap();
            // At `x̄`, `(G + P)⁻¹` on the intercept-only first pass has
            // `x̃_bar' G⁻¹ x̃_bar = 1 / G₀₀`, bounded by the trigamma observed-
            // count information `info_cap` (`obs_events - 0.5 ρ` for Poisson,
            // harmonic sum for Binomial), matching `Level::identified`'s exact
            // variance `≤ LEVEL_SE_CUT² = 1/16`.
            let rho = m.decay_share_now(0);
            let e = m.obs_events[0];
            let info_cap = match fam {
                GlmFamily::Poisson => e - 0.5 * rho,
                GlmFamily::Binomial => {
                    let e0 = m.w_target[0] - e;
                    1.0 / (1.0 / (e - 0.5 * rho) + 1.0 / (e0 - 0.5 * rho))
                }
                _ => unreachable!(),
            };
            let level_var = rho / info_cap.min(m.gram[0][0]);
            assert!(
                s2_bar <= level_var + 1e-12 && level_var <= 1.0 / 16.0 + 1e-12,
                "{fam:?} hl={hl} t={t_id}: s2_bar={s2_bar} level_var={level_var}"
            );
            let next = m.predict_reported(&x_bar, &[None], 1.0);
            assert!(
                next.pred[0].is_finite() && next.withheld == crate::Reason::None,
                "{fam:?} hl={hl}: first row at x_bar not served: {next:?}"
            );
        }
    }
}

/// Both sides of the SE limit along a ray from feature means + ungated twin
/// state identity (Q8): `s²(x̄ + t d)` is an exact quadratic in `t`; just
/// inside `t*` is served, just outside `t*` is withheld as `NotIdentified`,
/// and stepping the withheld row leaves the model state bit-identical to a
/// twin whose gate never ran.
#[test]
fn ray_crossing_both_sides_and_ungated_twin_state_identity() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(40.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 12)
    })
    .unwrap();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 25, 43).iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let x_bar = m.x_mean.clone();
    let dir = [0.6, -0.8];
    let at_t = |t: f64| [x_bar[0] + t * dir[0], x_bar[1] + t * dir[1]];
    let c = m.linear_predictor_var(0, &at_t(0.0)).unwrap();
    let p1 = m.linear_predictor_var(0, &at_t(1.0)).unwrap();
    let m1 = m.linear_predictor_var(0, &at_t(-1.0)).unwrap();
    let a = 0.5 * (p1 + m1) - c;
    let b = 0.5 * (p1 - m1);
    assert!(c < LINEAR_PRED_VAR_CUT && a > 0.0);
    let disc = b * b - 4.0 * a * (c - LINEAR_PRED_VAR_CUT);
    let t_star = (-b + disc.sqrt()) / (2.0 * a);
    let x_in = at_t(t_star * (1.0 - 1e-4));
    let x_out = at_t(t_star * (1.0 + 1e-4));
    assert!(m.linear_predictor_var(0, &x_in).unwrap() < LINEAR_PRED_VAR_CUT);
    assert!(m.linear_predictor_var(0, &x_out).unwrap() > LINEAR_PRED_VAR_CUT);

    let p_in = m.predict_reported(&x_in, &[None], 1.0);
    assert!(p_in.pred[0].is_finite() && p_in.withheld == crate::Reason::None);
    let p_out = m.predict_reported(&x_out, &[None], 1.0);
    assert!(p_out.pred[0].is_nan() && p_out.withheld == crate::Reason::NotIdentified);

    // Step `m` at `x_out` (withheld by SE gate) against a twin whose
    // `min_weight = 1e9` skips the prediction/gate branch altogether: learned
    // state must be bit-identical.
    let mut gated = m.clone();
    let mut ungated = m.clone();
    ungated.cfg.min_weight = 1e9;
    let s_gated = gated.step(&x_out, &[Some(3.0)], 1.0, 1.0);
    let s_ungated = ungated.step(&x_out, &[Some(3.0)], 1.0, 1.0);
    assert!(s_gated.pred[0].is_nan() && s_gated.withheld == crate::Reason::NotIdentified);
    assert!(s_ungated.pred[0].is_nan());
    ungated.cfg.min_weight = gated.cfg.min_weight;
    assert_eq!(gated.state(), ungated.state());
}

/// Oracle check for `error_inflation_into` (`√(1 + edf / n_kish)`),
/// `row_error_inflation_into` (`√(1 + W(η̂) ρ q)`), and
/// `error_inflation_gate_into` across all four families, links, and edge cases.
#[test]
fn error_inflation_matches_oracle_across_families_and_edge_cases() {
    // Before any row: `INFINITY`.
    let fresh = Glm::new(GlmCfg {
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    let mut buf = Vec::new();
    assert!(fresh.error_inflation_into(&mut buf));
    assert!(buf[0].is_infinite() && buf[0].is_sign_positive());
    assert!(fresh.row_error_inflation_into(&[0.1, 0.2], 1.0, &mut buf));
    assert!(buf[0].is_infinite() && buf[0].is_sign_positive());
    // Non-usable `x` yields `NaN`.
    assert!(fresh.row_error_inflation_into(&[f64::NAN, 0.2], 1.0, &mut buf));
    assert!(buf[0].is_nan());

    // Exact match against `oracle::inverse` across families and decay.
    let cases = [
        (GlmFamily::Poisson, GlmLink::Log, 1.0, f64::INFINITY),
        (GlmFamily::Poisson, GlmLink::Log, 1.0, 30.0),
        (GlmFamily::Binomial, GlmLink::Logit, 1.0, 25.0),
        (GlmFamily::Gamma, GlmLink::Log, 2.0, 20.0),
        (GlmFamily::Tweedie, GlmLink::Log, 1.5, f64::INFINITY),
        (GlmFamily::Gamma, GlmLink::Inverse, 2.0, f64::INFINITY),
        (GlmFamily::Tweedie, GlmLink::Power, 1.5, f64::INFINITY),
    ];
    let qx = [0.25, -0.35];
    for (fam, link, power, hl) in cases {
        let mut cfg = cfg_of(fam, 2, 20);
        cfg.link = link;
        cfg.var_power = power;
        cfg.decay = Decay::Halflife(hl);
        cfg.ridge = 1.5;
        cfg.min_weight = 0.0;
        cfg.standardize = Some(true);
        let mut m = Glm::new(cfg).unwrap();
        let data = sample_stream(fam, link, 45, 53);
        for (t, (x, y)) in data.iter().enumerate() {
            m.step(x, &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        // Summary `error_inflation_into` vs exact `√(1 + tr(G(G+P)⁻¹) / n_kish)`.
        assert!(m.error_inflation_into(&mut buf));
        let edf = oracle_edf(&m, 0);
        let n_kish = m.w_target[0] * m.w_target[0] / m.w_target_d2[0];
        let want_sum = (1.0 + edf / n_kish).sqrt();
        assert!(
            (buf[0] - want_sum).abs() / want_sum < 1e-11,
            "{fam:?}/{link:?}/hl={hl}: got={} want={want_sum}",
            buf[0]
        );
        // Row `row_error_inflation_into` vs `√(1 + W(η̂) ρ q)`.
        assert!(m.row_error_inflation_into(&qx, 1.0, &mut buf));
        let eta = dot_aug(&m.beta[0], &qx, true);
        let fam_obj = m.cfg.family();
        if predicted_mean(&fam_obj, eta).is_some()
            && let Some(wf) = fam_obj.fisher_weight(eta)
        {
            let rho = m.decay_share_now(0);
            // `s² = ρ q + (1 − ρ) a'P a`, `a = (G + P)⁻¹x̃`, by the oracle's LU.
            let (a_mat, _, p_eff) = oracle_matrix_and_pen(&m, 0);
            let a_vec = crate::oracle::solve(&a_mat, &[1.0, qx[0], qx[1]]);
            let prior: f64 = p_eff
                .iter()
                .zip(&a_vec)
                .skip(1)
                .map(|(p, a)| p * a * a)
                .sum();
            let q = oracle_q(&m, 0, &qx);
            let want_row = (1.0 + wf * (rho * q + (1.0 - rho) * prior)).sqrt();
            assert!(
                (buf[0] - want_row).abs() / want_row < 1e-11,
                "{fam:?}/{link:?}/hl={hl}: row got={} want={want_row}",
                buf[0]
            );
        }
    }

    // SE-gated row: `error_inflation_gate_into` yields `NaN` so `not_identified`
    // takes precedence, while `row_error_inflation_into` still reports the value.
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 25, 11).iter().enumerate() {
        m.step(
            &[x[0], 3.0],
            &[Some(*y)],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let mut row_v = Vec::new();
    let mut gate_v = Vec::new();
    m.row_error_inflation_into(&[0.0, 100.0], 1.0, &mut row_v);
    m.error_inflation_gate_into(&[0.0, 100.0], 1.0, &mut gate_v, 1.2);
    assert!(row_v[0].is_finite() && row_v[0] > 1.0);
    assert!(gate_v[0].is_nan());
}

/// Multi-target sparse target independence (PLAN 693): with `y0` present on
/// every row and `y1` present every 10th row, `y1`'s SE gate, cached Cholesky
/// factor (`l_cache[1]`), and `row_error_inflation_into` match both
/// `oracle_q` (LU on target 1's own `G + P`) and a single-target twin fed only
/// `y1`'s rows, with zero cross-target leakage from `y0`'s intervening steps.
#[test]
fn multi_target_sparse_target_se_gate_and_l_cache_are_independent() {
    for hl in [f64::INFINITY, 40.0] {
        let mut multi = Glm::new(GlmCfg {
            n_targets: 2,
            decay: Decay::Halflife(hl),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 1, 0)
        })
        .unwrap()
        .unlevelled();
        let mut solo = Glm::new(GlmCfg {
            n_targets: 1,
            decay: Decay::Halflife(hl),
            ridge: 1.0,
            min_weight: 0.0,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 1, 0)
        })
        .unwrap()
        .unlevelled();

        // Five sparse `y1` observations clustered tightly in `[0.2, 0.9]`,
        // while `y0` observes wide `[-2.0, 2.0]` features on every row.
        let sparse_x = [0.2_f64, 0.9, 0.8, 0.85, 0.25];
        for i in 0..46usize {
            let x: f64 = if i % 10 == 0 && i / 10 < sparse_x.len() {
                sparse_x[i / 10]
            } else {
                match i % 4 {
                    0 => -1.8,
                    1 => 1.8,
                    2 => -0.8,
                    _ => 0.85,
                }
            };
            let y0 = 2.0 * x.abs() + 0.1;
            let y1 = (i % 10 == 0 && i / 10 < sparse_x.len()).then_some(x.abs() + 0.1);
            let d = if i == 0 { 0.0 } else { 1.0 };
            let sm = multi.step(&[x], &[Some(y0), y1], d, 1.0);
            let ss = solo.step(&[x], &[y1], d, 1.0);
            assert_eq!(
                sm.pred[1].is_nan(),
                ss.pred[0].is_nan(),
                "hl={hl} i={i}: multi vs solo NaN mismatch"
            );
            if sm.pred[1].is_finite() {
                assert_eq!(
                    sm.pred[1].to_bits(),
                    ss.pred[0].to_bits(),
                    "hl={hl} i={i}: multi vs solo pred bit mismatch"
                );
            }
            if i >= 41 {
                let got_q = multi.row_quad(1, &[x]).unwrap();
                let want_q = oracle_q(&multi, 1, &[x]);
                assert!(
                    (got_q - want_q).abs() <= 1e-12 * want_q.max(1.0),
                    "hl={hl} i={i}: got_q={got_q} want_q={want_q}"
                );
                let mut im = Vec::new();
                let mut is = Vec::new();
                multi.row_error_inflation_into(&[x], 1.0, &mut im);
                solo.row_error_inflation_into(&[x], 1.0, &mut is);
                assert_eq!(im[1].to_bits(), is[0].to_bits());
            }
        }
        // Far out of `y1`'s support (`x = 100`) is withheld for sparse `y1` while
        // in-support `x = 0.85` is served; dense `y0` serves both near ones. The read is
        // the estimated dispersion times `s²`, which a nearer query (1.8)
        // passes where `y1`'s rows lie close to their fit; the solo twin
        // decides each alike.
        for far in [1.8, 3.0, 100.0] {
            let gated = multi.linear_predictor_var(1, &[far]).unwrap() > LINEAR_PRED_VAR_CUT;
            let out_step = multi.predict_reported(&[far], &[None, None], 1.0);
            let solo_step = solo.predict_reported(&[far], &[None], 1.0);
            assert!(far > 10.0 || out_step.pred[0].is_finite());
            assert_eq!(out_step.pred[1].is_nan(), gated, "hl={hl} x={far}");
            assert_eq!(solo_step.pred[0].is_nan(), gated, "hl={hl} x={far}");
        }
        let out_step = multi.predict_reported(&[100.0], &[None, None], 1.0);
        assert!(out_step.pred[1].is_nan());
        assert_eq!(out_step.withheld, crate::Reason::NotIdentified);
        let in_step = multi.predict_reported(&[0.85], &[None, None], 1.0);
        assert!(in_step.pred[0].is_finite() && in_step.pred[1].is_finite());
        assert_eq!(in_step.withheld, crate::Reason::None);
    }
}

/// Zero-weight row equivalence under the SE gate (PLAN 693): a zero-weight row
/// carrying a far `x` and `y` leaves `state()`, `linear_predictor_var`,
/// `row_error_inflation_into`, and every subsequent step bit-identical to the
/// same row with `y = None` (for both `d_clock = 0` and pure-decay `d_clock = 1`,
/// per-row and on a solve cadence).
#[test]
fn zero_weight_row_matches_null_target_bit_for_bit_under_se_gate() {
    for (hl, cadence, d_zero) in [
        (5.0, false, 0.0),
        (5.0, false, 1.0),
        (5.0, true, 1.0),
        (f64::INFINITY, false, 1.0),
    ] {
        let make = || {
            let mut cfg = cfg_of(GlmFamily::Poisson, 1, if cadence { 4 } else { 0 });
            cfg.decay = Decay::Halflife(hl);
            cfg.ridge = 1.0;
            cfg.min_weight = 0.0;
            cfg.standardize = Some(true);
            if cadence {
                cfg.solve_every = Some(20.0);
                cfg.max_rows_between_solves = Some(20);
            }
            let m = Glm::new(cfg).unwrap();
            if cadence { m } else { m.unlevelled() }
        };
        let mut with_y = make();
        let mut nulled = make();
        let n = 14usize;
        let at = 6usize;
        for i in 0..n {
            let x = 0.5 + 0.25 * i as f64 + 0.1 * if i % 2 == 0 { 1.0 } else { -1.0 };
            let y = if i < 2 { 0.0 } else { 1.0 };
            let (xi, yi_a, yi_b, d, w) = if i == at {
                (99.0, Some(1.0), None, d_zero, 0.0)
            } else {
                (x, Some(y), Some(y), if i == 0 { 0.0 } else { 1.0 }, 1.0)
            };
            let sa = with_y.step(&[xi], &[yi_a], d, w);
            let sb = nulled.step(&[xi], &[yi_b], d, w);
            assert_eq!(sa.withheld, sb.withheld, "hl={hl} cad={cadence} i={i}");
            assert_eq!(
                sa.pred[0].is_nan(),
                sb.pred[0].is_nan(),
                "hl={hl} cad={cadence} i={i}"
            );
            if sa.pred[0].is_finite() {
                assert_eq!(
                    sa.pred[0].to_bits(),
                    sb.pred[0].to_bits(),
                    "hl={hl} cad={cadence} i={i}"
                );
            }
            assert_eq!(
                with_y.state(),
                nulled.state(),
                "hl={hl} cad={cadence} i={i}"
            );
            if i > at {
                let va = with_y.linear_predictor_var(0, &[x]);
                let vb = nulled.linear_predictor_var(0, &[x]);
                assert_eq!(va.map(f64::to_bits), vb.map(f64::to_bits));
                let (mut ia, mut ib) = (Vec::new(), Vec::new());
                with_y.row_error_inflation_into(&[x], 1.0, &mut ia);
                nulled.row_error_inflation_into(&[x], 1.0, &mut ib);
                assert_eq!(ia[0].to_bits(), ib[0].to_bits());
            }
        }
    }
}

// Simple deterministic PRNG for calibration tests (SplitMix64 + Box-Muller / Knuth Poisson).
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-15);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn poisson(&mut self, lam: f64) -> f64 {
        if lam < 30.0 {
            let l = (-lam).exp();
            let mut k = 0u64;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.f64();
                if p <= l {
                    return (k - 1) as f64;
                }
            }
        } else {
            // Sum two smaller draws when `lam >= 30`.
            self.poisson(0.5 * lam) + self.poisson(0.5 * lam)
        }
    }
}

/// Extended 2,000-replicate calibration (Q8):
/// 1. Fixed `β`, no decay: empirical `Var(η̂(x_q))` vs mean `s²(x_q)`.
/// 2. Fixed `β`, with decay (`half_life = 40`): empirical `Var(η̂(x_q))` vs
///    mean `ρ q(x_q)` (proving `ρ` is required; unscaled `q` is ~2× too high).
/// 3. Prior-drawn `β ~ N(0, P⁻¹)`: empirical `MSE(η̂(x_q))` vs mean `A` form
///    (`q`) vs mean `A G A` form (`v`), cleanly separating `A` from `A G A`.
#[test]
#[ignore = "extended: 2,000-replicate glm SE calibration (Q8)"]
fn calibration_fixed_beta_decay_and_prior_a_vs_aga() {
    let n_rep = 2000;
    let qx = [1.2, -0.9];

    // Part 1 & 2: Fixed `β = [0.7, 0.3, -0.25]` on Poisson, with and without decay.
    let beta_true = [0.7, 0.3, -0.25];
    let eta_true = beta_true[0] + beta_true[1] * qx[0] + beta_true[2] * qx[1];
    for (label, hl, n_rows) in [
        ("no_decay", f64::INFINITY, 150usize),
        ("hl_40", 40.0, 250usize),
    ] {
        let mut rng = Rng(if hl.is_finite() { 69_302 } else { 69_301 });
        let mut etas = Vec::with_capacity(n_rep);
        let mut sum_s2 = 0.0;
        let mut sum_q = 0.0;
        for _ in 0..n_rep {
            let mut m = Glm::new(GlmCfg {
                decay: Decay::Halflife(hl),
                ridge: 1e-4,
                min_weight: 0.0,
                standardize: Some(true),
                ..cfg_of(GlmFamily::Poisson, 2, n_rows as u32)
            })
            .unwrap();
            for t in 0..n_rows {
                let x = [rng.normal(), rng.normal()];
                let eta = beta_true[0] + beta_true[1] * x[0] + beta_true[2] * x[1];
                let y = rng.poisson(eta.exp());
                m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            etas.push(dot_aug(&m.beta[0], &qx, true));
            sum_s2 += m.linear_predictor_var(0, &qx).unwrap();
            sum_q += m.row_quad(0, &qx).unwrap();
        }
        let mean_eta = etas.iter().sum::<f64>() / n_rep as f64;
        let emp_var = etas.iter().map(|e| (e - mean_eta).powi(2)).sum::<f64>() / (n_rep - 1) as f64;
        let emp_mse = etas.iter().map(|e| (e - eta_true).powi(2)).sum::<f64>() / n_rep as f64;
        let mean_s2 = sum_s2 / n_rep as f64;
        let mean_q = sum_q / n_rep as f64;
        let ratio = emp_var / mean_s2;
        eprintln!(
            "cal[{label}]: emp_var={emp_var:.5} emp_mse={emp_mse:.5} mean_s2={mean_s2:.5} mean_q={mean_q:.5} ratio={ratio:.3}"
        );
        assert!(
            (0.85..=1.18).contains(&ratio),
            "cal[{label}]: emp_var/mean_s2={ratio:.3} out of [0.85, 1.18]"
        );
        if hl.is_finite() {
            // Unscaled `q` without `ρ` must overstate variance by > 1.6×.
            assert!(
                mean_q / emp_var > 1.6,
                "cal[{label}]: expected unscaled q / emp_var > 1.6, got {:.3}",
                mean_q / emp_var
            );
        }
    }

    // Part 3: Prior-drawn `β ~ N(0, P⁻¹)` separating `A` (`q`) from `A G A` (`v`).
    // Fixed design of 40 rows where `x0 ~ N(0, 1)` and `x1` has small spread
    // (`sd = 0.2`), `standardize = Some(false)`, `ridge = 20.0`, so on slope `x1`
    // the penalty `P₁ = 20` is much larger than `G₁₁ ≈ 3.2`: `A` reads
    // `~1 / 23.2` while `A G A` reads `~3.2 / 23.2²` (7× too small!).
    let mut rng = Rng(69_303);
    let n_rows = 40;
    let ridge: f64 = 20.0;
    let xs: Vec<[f64; 2]> = (0..n_rows)
        .map(|_| [rng.normal(), 0.2 * rng.normal()])
        .collect();
    let prior_sd = (1.0_f64 / ridge).sqrt();
    let q_prior = [0.0, 2.0];
    let mut sum_sq_err = 0.0;
    let mut sum_a = 0.0;
    let mut sum_aga = 0.0;
    for _ in 0..n_rep {
        let b0 = 0.7_f64;
        let b1 = prior_sd * rng.normal();
        let b2 = prior_sd * rng.normal();
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge,
            min_weight: 0.0,
            standardize: Some(false),
            ..cfg_of(GlmFamily::Poisson, 2, n_rows as u32)
        })
        .unwrap();
        for (t, x) in xs.iter().enumerate() {
            let eta: f64 = b0 + b1 * x[0] + b2 * x[1];
            let y = rng.poisson(eta.exp());
            m.step(x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let eta_hat = dot_aug(&m.beta[0], &q_prior, true);
        let eta_t = b0 + b1 * q_prior[0] + b2 * q_prior[1];
        sum_sq_err += (eta_hat - eta_t).powi(2);

        let q = m.row_quad(0, &q_prior).unwrap();
        // Compute `A G A = q - Σ_i P_i a_i²` where `a = (G + P)⁻¹ x̃`.
        let (a_mat, _, p_eff) = oracle_matrix_and_pen(&m, 0);
        let x_aug = [1.0, q_prior[0], q_prior[1]];
        let a_vec = crate::oracle::solve(&a_mat, &x_aug);
        let pen_term: f64 = p_eff.iter().zip(&a_vec).map(|(p, ai)| p * ai * ai).sum();
        let v = (q - pen_term).max(0.0);
        sum_a += q;
        sum_aga += v;
    }
    let emp_mse = sum_sq_err / n_rep as f64;
    let mean_a = sum_a / n_rep as f64;
    let mean_aga = sum_aga / n_rep as f64;
    let ratio_a = emp_mse / mean_a;
    let ratio_aga = emp_mse / mean_aga;
    eprintln!(
        "cal[prior_A_vs_AGA]: emp_mse={emp_mse:.5} mean_A={mean_a:.5} mean_AGA={mean_aga:.5} mse/A={ratio_a:.3} mse/AGA={ratio_aga:.3}"
    );
    assert!(
        (0.85..=1.18).contains(&ratio_a),
        "A form failed prior calibration: emp_mse/mean_A={ratio_a:.3}"
    );
    assert!(
        ratio_aga > 3.0,
        "expected A G A to severely understate prior MSE (>3x), got {ratio_aga:.3}"
    );
}
