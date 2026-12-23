//! Curvature re-reading after each exact step under the inverse and power
//! links (docs/PLAN.md task 593): after a pooled step `β₀ -> β₁`, the stored
//! Gram `G` (representing past rows at `β₀`) is rescaled by
//! `(β₀' G β₀ / β₁' G β₁)^(p / (2 (p - 1)))`, curing the stale-curvature lag
//! `~ ½ ln(N / n₀)` after the refit hands over to the one-pass recursion
//! without disturbing late outliers or extrapolated rare categories.

use super::prox_tests::{batch_with_se, canonical_cfg, canonical_stream, full, lcg};
use super::*;

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn gamma_cap_512() -> GlmCfg {
    GlmCfg {
        adaptive_refit: true,
        max_state_bytes: Some(8 * 512 * 4),
        ..canonical_cfg(GlmFamily::Gamma, GlmLink::Inverse, 0.0, 2, 0)
    }
}

fn tail_pred_drift(rows: &[(Vec<f64>, f64)], pred: &[f64], batch: &[f64], p1: f64) -> f64 {
    let tail = 2 * rows.len() / 3;
    let mut ratios = Vec::new();
    for (i, (x, _)) in rows.iter().enumerate().skip(tail) {
        let eta = dot_aug(batch, x, true);
        if eta > 0.0 && pred[i].is_finite() {
            ratios.push(pred[i] * eta.powf(1.0 / p1));
        }
    }
    median(ratios).ln().abs()
}

/// **Exact Gamma invariant `β' G β = w_target` and zero stale-curvature lag
/// on an intercept-only diluting outlier.** With 1 parameter (`k = 1`, `x̃ =
/// 1`), `G(β) = ∑ v_i / η²` satisfies `β' G(β) β = ∑ v_i` identically at
/// every `β`. After committing at 512 rows with `y₀ = 1e6`, rescaling `G` by
/// `(β₀' G β₀) / (β₁' G β₁)` moves `G` to `n₀ / η₁²` to machine precision,
/// eliminating the `½ ln(N / n₀)` lag against the batch fit.
#[test]
fn gamma_intercept_only_preserves_exact_curvature_invariant_without_lag() {
    let c = GlmCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        family: GlmFamily::Gamma,
        link: GlmLink::Inverse,
        var_power: 0.0,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 512,
        max_step: f64::INFINITY,
        refit_clock: None,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    };
    let mut s = 12345u64;
    let mut rows: Vec<(Vec<f64>, f64)> = (0..3000)
        .map(|_| (vec![0.0], -(lcg(&mut s).ln() + lcg(&mut s).ln())))
        .collect();
    rows[0].1 = 1e6;

    let mut m = Glm::new(c.clone()).unwrap();
    let mut pred = Vec::with_capacity(rows.len());
    for (i, (x, y)) in rows.iter().enumerate() {
        pred.push(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]);
        if i >= 512 {
            // Exact invariant: β' G β == w_target (each row added at W(u) when η rises).
            let bgb = quad_packed(&m.gram[0], &m.beta[0]);
            let w = m.w_target[0];
            assert!(
                (bgb - w).abs() <= 1e-10 * w,
                "row {i}: β' G β = {bgb:.6} vs w_target = {w:.6}"
            );
        }
    }
    let y_mean: f64 = rows.iter().map(|(_, y)| *y).sum::<f64>() / rows.len() as f64;
    let mu_got = 1.0 / m.beta[0][0];
    let rel_err = (mu_got - y_mean).abs() / y_mean;
    assert!(
        rel_err < 1e-3,
        "1D Gamma diluting outlier: got μ = {mu_got:.4}, batch ȳ = {y_mean:.4} (rel {rel_err:.4})"
    );
    let drift = tail_pred_drift(&rows, &pred, &[1.0 / y_mean, 0.0], 1.0);
    // Irreducible floor is ln(3000 / 2500) = 0.1823; pre-fix stale curvature gives ~0.88.
    assert!(
        drift < 0.25,
        "1D Gamma diluting outlier tail drift {drift:.4} (expected ~0.18, pre-fix ~0.88)"
    );
}

/// **A 10× level shift after the refit commits tracks the batch fit without
/// stale-curvature lag.** First 512 rows have mean ~20, rows 512..3000 have
/// mean ~2 (`k = 3`, Gamma inverse link, no decay). Without re-reading
/// curvature the committed rows stay at `W ≈ 400` while the truth moves to
/// `W ≈ 4`, leaving the final coefficients > 12 SEs from statsmodels and
/// tail predictions ~0.60 off in log-mean; with curvature rescaling the gap
/// stays under 1.5 SEs and tail drift under 0.16.
#[test]
fn level_shift_after_refit_has_no_stale_curvature_lag() {
    let c = gamma_cap_512();
    let mut worst_se: f64 = 0.0;
    let mut worst_drift: f64 = 0.0;
    for seed in 0..8u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 9999;
        let rows: Vec<(Vec<f64>, f64)> = (0..3000)
            .map(|i| {
                let x1 = 2.0 * lcg(&mut s) - 1.0;
                let x2 = 2.0 * lcg(&mut s) - 1.0;
                let level = if i < 512 { 20.0 } else { 2.0 };
                let mu = level / (1.0 + 0.2 * x1 - 0.1 * x2);
                let y = -0.5 * mu * (lcg(&mut s).ln() + lcg(&mut s).ln());
                (vec![x1, x2], y)
            })
            .collect();
        let (batch, se) = batch_with_se(&c, &rows);
        let mut m = Glm::new(c.clone()).unwrap();
        let pred: Vec<f64> = rows
            .iter()
            .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0).pred[0])
            .collect();
        let se_gap = m.beta[0]
            .iter()
            .zip(&batch)
            .zip(&se)
            .map(|((g, b), s)| (g - b).abs() / s)
            .fold(0.0_f64, f64::max);
        let drift = tail_pred_drift(&rows, &pred, &batch, 1.0);
        worst_se = worst_se.max(se_gap);
        worst_drift = worst_drift.max(drift);
    }
    assert!(
        worst_se < 1.5,
        "10x level shift worst SE gap {worst_se:.3} (pre-fix ~13)"
    );
    assert!(
        worst_drift < 0.16,
        "10x level shift worst tail drift {worst_drift:.3} (pre-fix ~0.63)"
    );
}

/// **`first_y_huge` past a 512-row cap tightens across Gamma (`p = 2`) and
/// Tweedie (`p = 1.5`, `p = 3`), with and without decay.**
#[test]
fn diluting_outlier_past_cap_tightens_across_powers_and_decays() {
    // Gamma inverse link, no decay: compare directly against stale curvature on the same 10 seeds.
    let c = gamma_cap_512();
    let mut drifts = Vec::new();
    let mut se_gaps = Vec::new();
    let mut stale_drifts = Vec::new();
    let mut stale_se_gaps = Vec::new();
    for seed in 0..10u64 {
        let mut rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 3000, 0.5, seed);
        rows[0].1 = 1e6;
        let (batch, se) = batch_with_se(&c, &rows);
        for (stale, d_out, s_out) in [
            (false, &mut drifts, &mut se_gaps),
            (true, &mut stale_drifts, &mut stale_se_gaps),
        ] {
            let mut m = Glm::new(c.clone()).unwrap();
            m.work.stale_curvature = stale;
            let pred: Vec<f64> = rows
                .iter()
                .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0).pred[0])
                .collect();
            s_out.push(
                m.beta[0]
                    .iter()
                    .zip(&batch)
                    .zip(&se)
                    .map(|((g, b), s)| (g - b).abs() / s)
                    .fold(0.0_f64, f64::max),
            );
            d_out.push(tail_pred_drift(&rows, &pred, &batch, 1.0));
        }
    }
    let med_drift = median(drifts);
    let med_se = median(se_gaps);
    let stale_med_drift = median(stale_drifts);
    let stale_med_se = median(stale_se_gaps);
    assert!(
        med_drift < 0.50 && stale_med_drift > 2.5 * med_drift,
        "Gamma first_y_huge (cap 512) median drift {med_drift:.3} vs stale {stale_med_drift:.3}"
    );
    assert!(
        med_se < 0.50 && stale_med_se > 1.5 * med_se,
        "Gamma first_y_huge (cap 512) median SE {med_se:.3} vs stale {stale_med_se:.3}"
    );

    // Tweedie p = 1.5 power link, 10x level shift past 512-row refit, no decay and with decay.
    for decay in [
        Decay::Halflife(f64::INFINITY),
        Decay::Halflife(300.0),
        Decay::Halflife(50.0),
    ] {
        let ct = GlmCfg {
            decay,
            refit_rows: 512,
            ..canonical_cfg(GlmFamily::Tweedie, GlmLink::Power, 1.5, 2, 512)
        };
        let mut s = 777u64;
        let rows: Vec<(Vec<f64>, f64)> = (0..3000)
            .map(|i| {
                let x1 = 2.0 * lcg(&mut s) - 1.0;
                let x2 = 2.0 * lcg(&mut s) - 1.0;
                let level = if i < 512 { 10.0 } else { 1.5 };
                let mu = level / (1.0 + 0.15 * x1 - 0.1 * x2).powi(2);
                let y = -0.5 * mu * (lcg(&mut s).ln() + lcg(&mut s).ln());
                (vec![x1, x2], y)
            })
            .collect();
        let mut m = Glm::new(ct.clone()).unwrap();
        let pred: Vec<f64> = rows
            .iter()
            .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0).pred[0])
            .collect();
        // Decayed batch oracle: weight row `i` by `lam^(n - 1 - i)`.
        let n = rows.len();
        let lam = decay.factor(1.0);
        let mut buf = Vec::with_capacity(n * 4);
        let (mut sw, mut swy) = (0.0, 0.0);
        for (i, (x, y)) in rows.iter().enumerate() {
            let v = lam.powi((n - 1 - i) as i32);
            buf.extend_from_slice(x);
            buf.push(*y);
            buf.push(v);
            sw += v;
            swy += v * *y;
        }
        let fam = ct.family();
        let flat = GlmCfg {
            ridge: 1e-300,
            ..ct.clone()
        };
        let start = vec![fam.start_eta(swy / sw), 0.0, 0.0];
        let batch = super::review_tests::batch(&flat, &buf, &start);
        let mut info = vec![0.0; 9];
        let mut pearson = 0.0;
        for (i, (x, y)) in rows.iter().enumerate() {
            let v = lam.powi((n - 1 - i) as i32);
            let xt = [1.0, x[0], x[1]];
            let wk = fam.working(dot_aug(&batch, x, true), *y).unwrap();
            for r in 0..3 {
                for c2 in 0..3 {
                    info[r * 3 + c2] += v * wk.w * xt[r] * xt[c2];
                }
            }
            let d = *y - wk.mu;
            pearson += v * d * d / fam.variance(wk.mu);
        }
        let phi = pearson / (sw - 3.0);
        let inv = crate::oracle::inverse(&info);
        let se: Vec<f64> = (0..3).map(|i| (phi * inv[i * 3 + i]).sqrt()).collect();
        let se_gap = m.beta[0]
            .iter()
            .zip(&batch)
            .zip(&se)
            .map(|((g, b), s)| (g - b).abs() / s)
            .fold(0.0_f64, f64::max);
        let drift = tail_pred_drift(&rows, &pred, &batch, 0.5);
        assert!(
            se_gap < 2.0 && drift < 0.20,
            "Tweedie p=1.5 ({decay:?}) level shift: se_gap={se_gap:.3}, drift={drift:.3}"
        );
    }
}

/// **Both sides of the pooled-leverage gate.** Just under
/// `w <= ADAPTIVE_H_CUT * (w + n)` the stored Gram is rescaled by
/// `(β₀' G β₀ / β₁' G β₁)^(p / (2 (p - 1)))` before adding the row; just
/// over it the quadratic step leaves the stored Gram unrescaled (protecting
/// extrapolated rows such as a rare category near `η = 0`).
#[test]
fn curvature_rescaling_respects_both_sides_of_the_leverage_gate() {
    for (family, link, p, p1) in [
        (GlmFamily::Gamma, GlmLink::Inverse, 2.0, 1.0),
        (GlmFamily::Tweedie, GlmLink::Power, 1.5, 0.5),
        (GlmFamily::Tweedie, GlmLink::Power, 3.0, 2.0),
    ] {
        let c = GlmCfg {
            adaptive_refit: true,
            ..canonical_cfg(family, link, p, 2, 0)
        };
        let rows = canonical_stream(family, p, 2, 600, 0.5, 2);
        let mut base = Glm::new(c.clone()).unwrap();
        for (x, y) in &rows {
            base.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert!(base.refit[0].done, "{family:?} {p}");

        let (x, y) = (vec![0.3, -0.2], 25.0);
        let probe_n = |w: f64| {
            let mut m = base.clone();
            m.step(&x, &[Some(y)], 1.0, w);
            m.work.pooled_n
        };
        let (mut lo, mut hi) = (1e-3, 1e6);
        assert!(lo <= ADAPTIVE_H_CUT * (lo + probe_n(lo)));
        assert!(hi > ADAPTIVE_H_CUT * (hi + probe_n(hi)));
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if mid <= ADAPTIVE_H_CUT * (mid + probe_n(mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let fam = c.family();
        let xt = [1.0, x[0], x[1]];
        let exp = 0.5 * (p1 + 1.0) / p1;
        for (w, expect_scaled) in [(lo, true), (hi, false)] {
            let mut m = base.clone();
            let b0 = m.beta[0].clone();
            let g0 = m.gram[0].clone();
            m.step(&x, &[Some(y)], 1.0, w);
            let b1 = &m.beta[0];
            let eta0 = dot_aug(&b0, &x, true);
            let eta1 = dot_aug(b1, &x, true);
            assert!(
                (eta1 - eta0).abs() > 1e-4,
                "{family:?} {p}: step too small to distinguish scaling"
            );
            let g0_full = full(&g0, 3, &[0.0, 0.0, 0.0]);
            let quad = |v: &[f64]| -> f64 {
                let mut acc = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        acc += v[i] * g0_full[i * 3 + j] * v[j];
                    }
                }
                acc
            };
            let gamma = if expect_scaled {
                (quad(&b0) / quad(b1)).powf(exp)
            } else {
                1.0
            };
            if expect_scaled {
                assert!(
                    (gamma - 1.0).abs() > 1e-4,
                    "{family:?} {p}: gamma too close to 1 ({gamma})"
                );
            }
            let wmin = fam
                .working(eta0, y)
                .unwrap()
                .w
                .min(fam.working(eta1, y).unwrap().w);
            for i in 0..3 {
                for j in 0..=i {
                    let want = gamma * g0[at(i, j)] + w * wmin * xt[i] * xt[j];
                    let got = m.gram[0][at(i, j)];
                    assert!(
                        (got - want).abs() <= 1e-11 * want.abs().max(g0[at(i, j)].abs()),
                        "{family:?} {p} scaled={expect_scaled}: G[{i},{j}] got {got:e} vs want {want:e}"
                    );
                }
            }
        }
    }
}

/// **`max_step` clamping, zero move (`y == μ₀`), and zero-weight rows.**
/// Under `max_step`, curvature rescaling reads the actual clamped `β₁`, not
/// the unclamped root `u`; when `y == μ₀` (`moved == 0`), `G` is not rescaled
/// (`γ = 1`); and a zero-weight row leaves `G` untouched (Rule 9).
#[test]
fn curvature_rescaling_handles_max_step_zero_move_and_zero_weight() {
    let c = GlmCfg {
        adaptive_refit: true,
        max_step: 1e-3,
        ..canonical_cfg(GlmFamily::Gamma, GlmLink::Inverse, 0.0, 2, 0)
    };
    let rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 600, 0.5, 5);
    let mut base = Glm::new(c.clone()).unwrap();
    // The commit by the leverage rules alone: a step cap of 1e-3 holds the
    // recursion back from every fit, which the replay would read.
    base.work.replay_off = true;
    for (x, y) in &rows {
        base.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(base.refit[0].done);

    // 1. Clamped step: `G` is rescaled by `q0 / q1` of the clamped `β₁`.
    let (x, y_big) = (vec![0.4, -0.3], 500.0);
    let mut m = base.clone();
    let b0 = m.beta[0].clone();
    let g0 = m.gram[0].clone();
    m.step(&x, &[Some(y_big)], 1.0, 1.0);
    let eta0 = dot_aug(&b0, &x, true);
    let eta1 = dot_aug(&m.beta[0], &x, true);
    assert!((eta1 - eta0).abs() <= 1e-3 + 1e-12);
    let q0 = quad_packed(&g0, &b0);
    let q1 = quad_packed(&g0, &m.beta[0]);
    let gamma = q0 / q1;
    let wmin = c
        .family()
        .working(eta0, y_big)
        .unwrap()
        .w
        .min(c.family().working(eta1, y_big).unwrap().w);
    let xt = [1.0, x[0], x[1]];
    for i in 0..3 {
        for j in 0..=i {
            let want = gamma * g0[at(i, j)] + wmin * xt[i] * xt[j];
            let got = m.gram[0][at(i, j)];
            assert!((got - want).abs() <= 1e-11 * want.abs().max(1.0));
        }
    }

    // 2. Zero-weight row: `G` and `β` are bit-identical.
    let mut mz = base.clone();
    mz.step(&x, &[Some(y_big)], 1.0, 0.0);
    assert_eq!(mz.gram[0], base.gram[0]);
    assert_eq!(mz.beta[0], base.beta[0]);

    // 3. Exact match `y == μ₀`: `γ = 1` (no rescaling of stored `G`).
    let mu0 = 1.0 / dot_aug(&base.beta[0], &x, true);
    let mut meq = base.clone();
    meq.step(&x, &[Some(mu0)], 1.0, 1.0);
    let w_at = c.family().working(1.0 / mu0, mu0).unwrap().w;
    for i in 0..3 {
        for j in 0..=i {
            let want = base.gram[0][at(i, j)] + w_at * xt[i] * xt[j];
            let got = meq.gram[0][at(i, j)];
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0));
        }
    }
}
