//! `tobit`'s recursion on its sums and its noise gate: a censored stretch
//! under a half-life, a surprising row, the exact decayed fit where no row
//! is censored, the gate against its definition, and the gate on the first
//! rows and after a gap (each a repro of the review of the first build,
//! PLAN 812's follow-up).

use super::tests::{cfg, normal, truth};
use super::*;
use crate::oracle;

/// A row of `k` standard normal features and its latent target, `1 + Σ
/// β_i x_i + shift + σ ε` with [`truth`]'s slopes and `σ = 1.5`.
fn draw(k: usize, s: &mut u64, shift: f64) -> (Vec<f64>, f64) {
    let x: Vec<f64> = (0..k).map(|_| normal(s)).collect();
    let lin: f64 = 1.0 + x.iter().zip(truth(k)).map(|(a, b)| a * b).sum::<f64>();
    (x, lin + shift + 1.5 * normal(s))
}

fn sigma(m: &Tobit) -> f64 {
    let c = m.coefficients();
    c[0][c[0].len() - 1]
}

/// D1: a stretch of 15 half-lives with every row at the limit leaves `σ`
/// bounded, and the fit comes back within a few hundred rows of the
/// stream's return. The step form ran `σ` to 1e7 and beyond, and its
/// frozen `1/θ²` held it there.
#[test]
fn a_censored_stretch_does_not_run_sigma_away() {
    for seed in 0..3u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xD1;
        let mut c = cfg(3, Some(0.0), None);
        c.decay = Decay::Halflife(100.0);
        let mut m = Tobit::new(c).unwrap();
        let mut learn = |m: &mut Tobit, shift: f64, n: usize| {
            for _ in 0..n {
                let (x, y) = draw(3, &mut s, shift);
                m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
            }
        };
        learn(&mut m, 0.0, 1500);
        assert!((sigma(&m) - 1.5).abs() < 0.3, "{seed}: {}", sigma(&m));
        let mut top = 0.0_f64;
        for _ in 0..15 {
            learn(&mut m, -12.0, 100);
            top = top.max(sigma(&m));
        }
        assert!(top < 15.0, "{seed}: sigma ran to {top}");
        learn(&mut m, 0.0, 300);
        let back = sigma(&m);
        assert!(
            (back - 1.5).abs() < 0.4,
            "{seed}: sigma {back} after the stretch"
        );
    }
}

/// D3: one exact row 100 standard deviations out, among 4,000: the
/// one-pass fit stays within a standard error of the batch fit of the same
/// rows. The step form cut the row's step at `θ/2` and dropped the rest of
/// its score, and ended 20 standard errors away.
#[test]
fn a_surprising_row_keeps_its_score() {
    for seed in 0..2u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xD3;
        let mut m = Tobit::new(cfg(3, Some(0.0), None)).unwrap();
        let mut rows = Vec::new();
        for i in 0..4001 {
            let (x, mut y) = draw(3, &mut s, 0.0);
            if i == 3000 {
                y = 1.0 + x.iter().zip(truth(3)).map(|(a, b)| a * b).sum::<f64>() + 150.0;
            }
            let y = y.max(0.0);
            m.step(&x, &[Some(y)], 1.0, 1.0);
            rows.push((x, y));
        }
        let buf = super::tests::buffer(&rows, Some(0.0), None);
        let d = m.cfg.design();
        let fit::Fit::Converged { psi, info, .. } =
            fit::fit(&d, &buf, 1.0, None, 4001.0, &mut fit::Work::default())
        else {
            panic!("no fit");
        };
        let gap = crate::refit_rule::replay(&info, &[], &m.psi[0], &psi, 1.0);
        assert!(gap < 1.0, "{seed}: {gap} squared standard errors");
    }
}

/// With no row censored the sums hold the exact rows' likelihood exactly,
/// so the fit is the decayed least-squares fit and its maximum-likelihood
/// spread, `σ² = Σv r²/Σv`, against `crate::oracle`'s LU.
#[test]
fn with_no_censored_row_the_fit_is_the_decayed_least_squares() {
    let (k, n, hl) = (3, 1500, 60.0);
    let mut s = 0xE0_u64;
    let mut c = cfg(k, Some(-1e9), None);
    c.decay = Decay::Halflife(hl);
    let mut m = Tobit::new(c).unwrap();
    let mut rows = Vec::new();
    for _ in 0..n {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        rows.push((x, y));
    }
    assert!(m.start[0].done);
    let q = k + 1;
    let (mut a, mut b) = (vec![0.0; q * q], vec![0.0; q]);
    let lam = 0.5_f64.powf(1.0 / hl);
    let v: Vec<f64> = (0..n).map(|i| lam.powi(n - 1 - i)).collect();
    for ((x, y), &vi) in rows.iter().zip(&v) {
        let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        for r in 0..q {
            b[r] += vi * z[r] * y;
            for c in 0..q {
                a[r * q + c] += vi * z[r] * z[c];
            }
        }
    }
    let beta = oracle::solve(&a, &b);
    let rss: f64 = rows
        .iter()
        .zip(&v)
        .map(|((x, y), &vi)| {
            let fit = beta[0] + x.iter().zip(&beta[1..]).map(|(a, b)| a * b).sum::<f64>();
            vi * (y - fit) * (y - fit)
        })
        .sum();
    let sig = (rss / v.iter().sum::<f64>()).sqrt();
    let got = &m.coefficients()[0];
    for (g, w) in got.iter().zip(beta.iter().chain([sig].iter())) {
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "{got:?} against {beta:?} {sig}"
        );
    }
}

/// The gate's two parts against their definitions (PLAN 854): the Fisher-
/// equivalent count `n_eff,gate = min(W²/Q, θ² piv_p² / (2u))` (verified via
/// `crate::oracle`'s LU on `I = G̃ + (nₑ/θ²) e_θe_θ'`), the exact `2 × 2`
/// `Cov(z'γ, ln θ)` parameterization, the exact `2 R_Tobit` predictive KL
/// verified against an independent Monte Carlo oracle, the Data-Processing
/// Inequality `0 ≤ 2 R_Tobit ≤ 2 R_uncensored`, and exact parity with `W²/Q`
/// and `u a'I⁻¹a` when uncensored.
#[test]
fn the_gate_reads_its_definition() {
    let (k, hl) = (2, 80.0);
    let mut s = 0xF2_u64;
    let mut c = cfg(k, Some(0.0), None);
    c.decay = Decay::Halflife(hl);
    let mut m = Tobit::new(c).unwrap();
    let lam = 0.5_f64.powf(1.0 / hl);
    let (mut w2, mut wt) = (0.0, 0.0);
    for i in 0..600 {
        let (x, y) = draw(k, &mut s, 0.0);
        let w = 0.5 + (i % 3) as f64;
        m.step(&x, &[Some(y.max(0.0))], 1.0, w);
        (w2, wt) = (lam * lam * w2 + w * w, lam * wt + w);
    }
    let x = [0.7, -1.2];
    let (np, p) = (k + 2, k + 1);
    let q = np as f64;
    let psi = &m.psi[0];
    let theta = psi[p];
    let u = w2 / wt;
    let mut info = vec![0.0; np * np];
    for r in 0..np {
        for c in 0..np {
            let (hi, lo) = if r >= c { (r, c) } else { (c, r) };
            info[r * np + c] = m.gram[0][fit::at(hi, lo)];
        }
    }
    info[p * np + p] += m.exact[0] / (theta * theta);

    // 1. `gate_bound` matches `q / (n_eff,gate - q - 1)` from `oracle::solve`.
    let mut e_p = vec![0.0; np];
    e_p[p] = 1.0;
    let inv_col_p = oracle::solve(&info, &e_p);
    let piv_p2 = 1.0 / inv_col_p[p];
    let n_eff_want = (wt * wt / w2).min((theta * theta * piv_p2) / (2.0 * u));
    let bound_want = q / (n_eff_want - q - 1.0);
    let mut avg = Vec::new();
    assert!(m.error_inflation_into(&mut avg));
    let avg_want = (1.0 + bound_want).sqrt();
    assert!(
        (avg[0] - avg_want).abs() <= 1e-12 * avg_want,
        "avg={} want={avg_want}",
        avg[0]
    );

    // 2. Exact `2 × 2` `Cov(z'γ, ln θ)` and `2 R_Tobit` vs Monte Carlo oracle.
    let g1 = [1.0, x[0], x[1], 0.0];
    let g2 = [0.0, 0.0, 0.0, 1.0 / theta];
    let i_g1 = oracle::solve(&info, &g1);
    let i_g2 = oracle::solve(&info, &g2);
    let var_g = u * g1.iter().zip(&i_g1).map(|(a, b)| a * b).sum::<f64>();
    let var_d = u * g2.iter().zip(&i_g2).map(|(a, b)| a * b).sum::<f64>();
    let cov_gd = u * g1.iter().zip(&i_g2).map(|(a, b)| a * b).sum::<f64>();
    let s_d = var_d.sqrt();
    let slope = cov_gd / var_d;
    let s_c = (var_g - slope * cov_gd).max(0.0).sqrt();
    let zg = psi[0] + x[0] * psi[1] + x[1] * psi[2];
    let a_p = zg - slope;
    let e_lo_hat = -zg;
    // Compare `row_error_inflation_into` against `gate::two_r_tobit` directly
    // from oracle's `2×2` covariance (verifies our size-p Cholesky solve).
    let two_r_oracle = gate::two_r_tobit(s_c, s_d, a_p, Some(e_lo_hat), None);
    let mut row_inf = Vec::new();
    assert!(m.row_error_inflation_into(&x, 1.0, &mut row_inf));
    let row_want = (1.0 + two_r_oracle).sqrt();
    assert!(
        (row_inf[0] - row_want).abs() <= 1e-12 * row_want,
        "row_inf={} want={row_want}",
        row_inf[0]
    );
    // DPI: `0 ≤ 2 R_Tobit ≤ 2 R_uncensored`.
    let upper = gate::two_r_uncensored(s_c, s_d, a_p);
    assert!(
        two_r_oracle >= 0.0 && two_r_oracle <= upper + 1e-12,
        "DPI violated: 2R={two_r_oracle} upper={upper}"
    );
    // At `limit = 1.0`, `error_inflation_gate_into` must return exact `√(1 + max(bound, 2 R_Tobit))`.
    let mut gate_exact = Vec::new();
    assert!(m.error_inflation_gate_into(&x, 1.0, &mut gate_exact, 1.0));
    let want_exact = (1.0 + bound_want.max(two_r_oracle)).sqrt();
    assert!(
        (gate_exact[0] - want_exact).abs() <= 1e-12 * want_exact,
        "gate_exact={} want={want_exact}",
        gate_exact[0]
    );
    // At `limit = √2`, certified DPI pass stays on the same side of `√2`.
    let mut gate_fast = Vec::new();
    assert!(m.error_inflation_gate_into(&x, 1.0, &mut gate_fast, 2f64.sqrt()));
    assert!((gate_fast[0] < 2f64.sqrt()) == (want_exact < 2f64.sqrt()));

    // 3. Independent Monte Carlo verification of `2 R_Tobit` on a high-uncertainty
    //    censored row (`s_c = 1.5, s_d = 0.25, e_L = 0.5, a_p = 0.6`).
    {
        let (mc_sc, mc_sd, mc_ap, mc_el) = (1.5_f64, 0.25_f64, 0.6_f64, 0.5_f64);
        let quad_val = gate::two_r_tobit(mc_sc, mc_sd, mc_ap, Some(mc_el), None);
        let ln_pl_hat = fit::ln_cdf(mc_el);
        let mut ms = 854_001_u64;
        let draws = 200_000usize;
        let mut kl_sum = 0.0;
        for _ in 0..draws {
            let z1 = normal(&mut ms);
            let z2 = normal(&mut ms);
            // Antithetic pair `(z1, z2)` and `(-z1, -z2)` cuts MC variance.
            for (zd, ze) in [(z1, z2), (-z1, -z2)] {
                let delta = mc_sd * zd;
                let eps = mc_sc * ze;
                let r = delta.exp();
                let r_inv = (-delta).exp();
                let shift = (-delta).exp_m1() * mc_ap + r_inv * eps;
                let el = r * mc_el + delta.exp_m1() * mc_ap - eps;
                let pl = crate::special::norm_cdf(el);
                let pe = crate::special::norm_cdf(-el);
                let mut kl = 0.0;
                if pl > 0.0 {
                    kl += pl * (fit::ln_cdf(el) - ln_pl_hat);
                }
                if pe > 1e-15 {
                    let phi_l = fit::density(el);
                    let m1 = phi_l;
                    let m2 = pe + el * phi_l;
                    kl += pe * (delta + 0.5 * shift * shift)
                        + r_inv * shift * m1
                        + 0.5 * (r_inv * r_inv - 1.0) * m2;
                }
                kl_sum += kl.max(0.0);
            }
        }
        let mc_val = 2.0 * kl_sum / (2.0 * draws as f64);
        assert!(
            (quad_val - mc_val).abs() < 0.02 * mc_val.max(1.0),
            "quad={quad_val:.6} mc={mc_val:.6}"
        );
    }

    // 4. All-exact parity: when no row is censored, `n_eff,gate == W²/Q` to `1e-11`,
    //    and with no limits and `s_d = 0`, `2 R_Tobit == u a' I⁻¹ a` identically.
    {
        let mut c_ex = cfg(2, Some(-100.0), None);
        c_ex.decay = Decay::Halflife(80.0);
        let mut m_ex = Tobit::new(c_ex).unwrap();
        let mut s_ex = 854_002_u64;
        for _ in 0..400 {
            let (xr, yr) = draw(2, &mut s_ex, 0.0);
            m_ex.step(&xr, &[Some(yr)], 1.0, 1.0);
        }
        let n_kish = m_ex.w_target[0] * m_ex.w_target[0] / m_ex.w2[0];
        let want_b = 4.0 / (n_kish - 5.0);
        let mut avg_ex = Vec::new();
        m_ex.error_inflation_into(&mut avg_ex);
        let got_b = avg_ex[0] * avg_ex[0] - 1.0;
        assert!(
            (got_b - want_b).abs() <= 1e-10 * want_b,
            "all-exact bound {got_b} vs {want_b}"
        );
        // Uncensored `s_d = 0` identity.
        assert!((gate::two_r_tobit(1.3, 0.0, 2.5, None, None) - 1.69).abs() < 1e-14);
    }
}

/// D2: the gate is shut on the first fits, which rest on a handful of rows,
/// open once the rows carry the fit, and shut again after a gap of 20
/// half-lives, while the rows since are few; a target with no fit reads
/// NaN, withheld under the model's own reason.
#[test]
fn the_gate_shuts_on_the_first_rows_and_after_a_gap() {
    let k = 3;
    let mut s = 0xD2_u64;
    let mut c = cfg(k, Some(0.0), None);
    c.decay = Decay::Halflife(200.0);
    let mut m = Tobit::new(c).unwrap();
    let x0 = [0.3, -0.2, 0.5];
    let gate = |m: &Tobit| {
        let mut out = Vec::new();
        m.error_inflation_gate_into(&x0, 1.0, &mut out, 2f64.sqrt());
        out[0]
    };
    assert!(gate(&m).is_nan());
    let mut first = None;
    for _ in 0..1500 {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
        if first.is_none() && m.started(0) {
            first = Some(gate(&m));
        }
    }
    let first = first.unwrap();
    assert!(first > 2f64.sqrt(), "the first fit's gate {first}");
    let settled = gate(&m);
    assert!(settled < 1.1, "after 1,500 rows {settled}");
    let (x, y) = draw(k, &mut s, 0.0);
    m.step(&x, &[Some(y.max(0.0))], 4000.0, 1.0);
    let after = gate(&m);
    assert!(after > 2f64.sqrt(), "one row after the gap {after}");
    for _ in 0..400 {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
    }
    assert!(gate(&m) < 1.2, "400 rows after the gap {}", gate(&m));
}

/// Where the root has no solution (no exact weight and a score that does
/// not push `θ` up), the fit stands and the solve is counted as failed, as
/// a factor that fails is.
#[test]
fn a_solve_with_no_root_keeps_the_fit_and_is_counted() {
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    let mut s = 7u64;
    // A start takes a fit within a few dozen rows; the bound makes a start
    // that never does fail here instead of running for ever.
    for _ in 0..1000 {
        if m.started(0) {
            break;
        }
        let (x, y) = draw(2, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
    }
    assert!(m.started(0));
    let (psi, failures) = (m.psi[0].clone(), m.solve_failures());
    m.exact[0] = 0.0;
    m.score[0].iter_mut().for_each(|v| *v = 0.0);
    m.solve(0);
    assert_eq!(m.psi[0], psi);
    assert_eq!(m.solve_failures(), failures + 1);
}

/// PLAN 854 (stale-`θ` spoof fix): when `exact == 0` and an outlier makes
/// `(L⁻¹ score)_p ≤ 0` so `fit::root` leaves `θ` stale beside an inflated
/// `L_pp`, `gate_bound` MUST return `∞` rather than spoofing `θ² piv_p² / (2u)`.
#[test]
fn gate_stale_theta_spoof_is_blocked() {
    let c = TobitCfg {
        n_features: 1,
        left: None,
        right: None,
        left_column: true,
        right_column: true,
        ..cfg(1, None, None)
    };
    let mut m = Tobit::new(c).unwrap();
    let d = m.cfg.design();
    let np = d.np();
    // Install a valid started state at `ψ = [0, 0, 1]` with `exact = 0`,
    // then feed 10 mild varying-limit censored rows + 1 extreme right-censored
    // outlier at `U = 50` (exact repro of stale-θ spoof: `(L⁻¹ h)_p ≤ 0`).
    m.psi[0] = vec![0.0, 0.0, 1.0];
    m.gram[0] = vec![0.0; np * (np + 1) / 2];
    m.score[0] = vec![0.0; np];
    m.exact[0] = 0.0;
    m.start[0].done = true;
    m.w_target[0] = 0.0;
    m.w2[0] = 0.0;
    let mut s = 8_541_u64;
    let mut w_buf = vec![0.0; np];
    for i in 0..10 {
        let x = normal(&mut s);
        let (lim, kind) = if i % 2 == 0 {
            (0.0, fit::LEFT)
        } else {
            (1.0, fit::RIGHT)
        };
        let r = fit::read_row(d.zg(&[x], &m.psi[0]), 1.0, lim, kind).unwrap();
        d.tilde(&[x], lim, &mut w_buf);
        fit::add_row(
            np,
            &r,
            1.0,
            &m.psi[0],
            &w_buf,
            &[],
            &mut m.gram[0],
            &mut m.score[0],
        );
        m.w_target[0] += 1.0;
        m.w2[0] += 1.0;
    }
    // Now add the extreme right-censored outlier at `U = 50.0` (`y* >= 50`),
    // driving `(L⁻¹ score)_p ≤ 0` so `fit::root` fails and leaves stale `θ = 1`.
    let r_out = fit::read_row(0.0, 1.0, 50.0, fit::RIGHT).unwrap();
    d.tilde(&[0.0], 50.0, &mut w_buf);
    fit::add_row(
        np,
        &r_out,
        1.0,
        &m.psi[0],
        &w_buf,
        &[],
        &mut m.gram[0],
        &mut m.score[0],
    );
    m.w_target[0] += 1.0;
    m.w2[0] += 1.0;
    let before_psi = m.psi[0].clone();
    m.solve(0);
    // `fit::root` refused (stale `θ = 1.0` untouched, `fac_ok = true` with huge `L_pp`).
    assert_eq!(m.psi[0], before_psi);
    assert!(m.work.fac_ok[0]);
    let lpp = m.work.fac[0][fit::at(np - 1, np - 1)];
    assert!(lpp > 10.0, "expected outlier-inflated L_pp, got {lpp}");
    let mut bound = Vec::new();
    m.error_inflation_into(&mut bound);
    assert!(
        bound[0].is_infinite(),
        "stale-theta spoof must stay gated: {bound:?}"
    );
    let mut g = Vec::new();
    m.error_inflation_gate_into(&[0.0, -1.0, 1.0], 1.0, &mut g, 2f64.sqrt());
    assert!(g[0].is_infinite(), "stale-theta gate must withhold: {g:?}");
}

/// PLAN 854: exact `2 × 2` `2 R_Tobit` handles confident deep-censored rows,
/// falsely confident rows, quadratic tail risk, high `σ` uncertainty at a
/// limit, two-limit rows at high `s_d`, and unordered limits (`NaN` ->
/// `OutsideLinkRange`).
#[test]
fn gate_exact_2r_tobit_handles_censored_confidence_sigma_uncertainty_and_two_limit() {
    // Uncensored baseline: `2 R_Tobit == s_c²` at `s_d = 0`.
    let unc = gate::two_r_tobit(1.0, 0.0, 0.0, None, None);
    assert!((unc - 1.0).abs() < 1e-12, "uncensored={unc}");

    // Confident censored (`-30σ`, `s_c = 2`, `s_d = 0.1`): served (`2 R << 1`).
    let conf = gate::two_r_tobit(2.0, 0.1, 0.0, Some(30.0), None);
    assert!(conf < 1e-6, "confident censored={conf}");

    // Falsely confident (`-10σ`, `s_c = 15`, `s_d = 0.2`): withheld (`2 R >> 1`).
    let false_conf = gate::two_r_tobit(15.0, 0.2, 0.0, Some(10.0), None);
    assert!(false_conf > 50.0, "falsely confident={false_conf}");

    // Overconfident quadratic tail (`-30σ`, `s_c = 11`, `s_d = 0.1`): withheld (`> 1`).
    let quad_tail = gate::two_r_tobit(11.0, 0.1, 0.0, Some(30.0), None);
    assert!(quad_tail > 4.0, "quad tail={quad_tail}");

    // At limit `L = 0, μ = 0`, small `s_c = 0.1`, high `s_d = 0.8`: withheld (`> 1`).
    let high_sig = gate::two_r_tobit(0.1, 0.8, 0.0, Some(0.0), None);
    assert!(high_sig > 1.2, "high sigma uncertainty={high_sig}");

    // Two-limit `[0, 2]` with `μ = 1` (`e_L = -1, e_U = 1`) and high `s_d = 0.9`:
    // finite, non-negative, and bounded by `two_r_uncensored` (DPI).
    let two_lim = gate::two_r_tobit(0.2, 0.9, 0.0, Some(-1.0), Some(1.0));
    let two_lim_up = gate::two_r_uncensored(0.2, 0.9, 0.0);
    assert!(
        two_lim.is_finite() && two_lim > 0.5 && two_lim <= two_lim_up + 1e-6,
        "two_lim={two_lim} upper={two_lim_up}"
    );

    // Unordered limits (`lo >= hi`) return `NaN` so `OutsideLinkRange` is preserved.
    let c = TobitCfg {
        left: None,
        right: None,
        left_column: true,
        right_column: true,
        ..cfg(1, None, None)
    };
    let mut m = Tobit::new(c).unwrap();
    let mut s = 8_542_u64;
    for _ in 0..250 {
        let x = normal(&mut s);
        let y = (0.5 + 0.8 * x + normal(&mut s)).clamp(0.0, 3.0);
        m.step(&[x, 0.0, 3.0], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
    let mut out = Vec::new();
    m.error_inflation_gate_into(&[0.2, 3.0, 1.0], 1.0, &mut out, 2f64.sqrt());
    assert!(
        out[0].is_nan(),
        "unordered limits gate must be NaN: {out:?}"
    );
    m.row_error_inflation_into(&[0.2, 3.0, 1.0], 1.0, &mut out);
    assert!(out[0].is_nan(), "unordered limits row must be NaN: {out:?}");
}

/// PLAN 854 end-to-end:
/// - all-at-fixed-`L` group stays `NotIdentified`;
/// - bracket-only stream (PLAN 853, zero exact rows) opens and serves;
/// - varying-limit censored-only stream (PLAN 854(b), zero exact rows) opens and serves;
/// - 97% censoring stream opens and serves confident deep-censored rows while
///   withholding extreme feature outliers;
/// - two-limit `[L, U]` stream and post-gap outlier rows behave cleanly;
/// - gate statistics stay invariant under `2^±10` weight scaling.
#[test]
fn gate_serves_brackets_varying_limits_97pct_and_withholds_all_at_limit_and_outliers() {
    let sq2 = 2f64.sqrt();

    // 1. All-at-fixed-L remains `NotIdentified`.
    {
        let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
        let mut s = 85_410_u64;
        for _ in 0..100 {
            m.step(&[normal(&mut s)], &[Some(0.0)], 1.0, 1.0);
        }
        assert!(!m.started(0));
        assert_eq!(m.own_reason(), Reason::NotIdentified);
    }

    // 2. Bracket-only stream (zero exact rows) opens and serves cleanly.
    {
        let mut c = TobitCfg {
            left: None,
            brackets: vec![true],
            ..cfg(2, None, None)
        };
        c.decay = Decay::Halflife(200.0);
        let mut m = Tobit::new(c).unwrap();
        let mut s = 85_420_u64;
        for _ in 0..400 {
            let (x, y) = draw(2, &mut s, 0.0);
            let lo = y.floor();
            m.step(&x, &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
        }
        assert!(m.started(0));
        assert_eq!(m.exact_w[0], 0.0);
        let mut gate_v = Vec::new();
        m.error_inflation_gate_into(&[0.2, -0.3], 1.0, &mut gate_v, sq2);
        assert!(
            gate_v[0] < sq2,
            "bracket-only gate should serve: {gate_v:?}"
        );
        // Post-gap outlier row must still be withheld.
        let (xo, yo) = draw(2, &mut s, 0.0);
        let lo = yo.floor();
        m.step(&xo, &[None, Some(lo), Some(lo + 1.0)], 4000.0, 1.0);
        m.error_inflation_gate_into(&[10.0, -10.0], 1.0, &mut gate_v, sq2);
        assert!(
            gate_v[0] > sq2,
            "post-gap outlier must withhold: {gate_v:?}"
        );
    }

    // 3. Varying-limit censored-only stream (`left_column`, zero exact rows,
    //    both LEFT and RIGHT rows via two columns) opens and serves.
    {
        let c = TobitCfg {
            left: None,
            right: None,
            left_column: true,
            right_column: true,
            ..cfg(1, None, None)
        };
        let mut m = Tobit::new(c).unwrap();
        let mut s = 85_430_u64;
        for _ in 0..500 {
            let x = normal(&mut s);
            let y_star = 0.5 + 0.8 * x + 1.2 * normal(&mut s);
            // Random cut `c_i`: observe `y* <= c_i` (LEFT at `lo=c_i`) or `y* >= c_i` (RIGHT at `hi=c_i`),
            // with the opposite limit far away so every row is censored (0 exact rows!).
            let cut = 0.5 + 0.8 * x + normal(&mut s);
            if y_star <= cut {
                m.step(&[x, cut, cut + 50.0], &[Some(cut)], 1.0, 1.0);
            } else {
                m.step(&[x, cut - 50.0, cut], &[Some(cut)], 1.0, 1.0);
            }
        }
        assert!(m.started(0));
        assert_eq!(m.exact_w[0], 0.0);
        let mut gate_v = Vec::new();
        m.error_inflation_gate_into(&[0.1, 0.0, 2.0], 1.0, &mut gate_v, sq2);
        assert!(
            gate_v[0] < sq2,
            "varying-limit censored-only stream should serve: {gate_v:?}"
        );
    }

    // 4. 97% censoring stream: starts, opens, serves confident deep-censored rows,
    //    and withholds extreme feature outliers.
    {
        let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
        let mut s = 85_440_u64;
        let mut exact_cnt = 0usize;
        for _ in 0..1_200 {
            let x = normal(&mut s);
            let y_star = -2.2 + 0.6 * x + normal(&mut s);
            if y_star > 0.0 {
                exact_cnt += 1;
            }
            m.step(&[x], &[Some(y_star.max(0.0))], 1.0, 1.0);
        }
        assert!(exact_cnt > 10 && exact_cnt < 80, "exact_cnt={exact_cnt}");
        assert!(m.started(0));
        let mut gate_v = Vec::new();
        m.error_inflation_gate_into(&[-5.0], 1.0, &mut gate_v, sq2);
        assert!(
            gate_v[0] < sq2,
            "confident deep-censored row should serve: {gate_v:?}"
        );
        // Huge positive feature pushes into exact region with massive uncertainty -> withheld.
        m.error_inflation_gate_into(&[50.0], 1.0, &mut gate_v, sq2);
        assert!(
            gate_v[0] > sq2,
            "extreme positive feature outlier should withhold: {gate_v:?}"
        );
    }

    // 5. Two-limit `[0, 3]` stream + `2^±10` weight-scale invariance of all gate reads.
    {
        let c = TobitCfg {
            decay: Decay::Halflife(150.0),
            ..cfg(2, Some(0.0), Some(3.0))
        };
        let mut m1 = Tobit::new(c.clone()).unwrap();
        let mut m_hi = Tobit::new(c.clone()).unwrap();
        let mut m_lo = Tobit::new(c).unwrap();
        let mut s = 85_450_u64;
        for _ in 0..300 {
            let (x, y) = draw(2, &mut s, 0.0);
            let yc = y.clamp(0.0, 3.0);
            m1.step(&x, &[Some(yc)], 1.0, 1.0);
            m_hi.step(&x, &[Some(yc)], 1.0, 1024.0);
            m_lo.step(&x, &[Some(yc)], 1.0, 1.0 / 1024.0);
        }
        assert!(m1.started(0));
        let (mut b1, mut bhi, mut blo) = (Vec::new(), Vec::new(), Vec::new());
        m1.error_inflation_into(&mut b1);
        m_hi.error_inflation_into(&mut bhi);
        m_lo.error_inflation_into(&mut blo);
        assert!((b1[0] - bhi[0]).abs() < 1e-12 && (b1[0] - blo[0]).abs() < 1e-12);
        for probe in [&[0.3, -0.5][..], &[6.0, -7.0][..]] {
            let (mut r1, mut rhi, mut rlo) = (Vec::new(), Vec::new(), Vec::new());
            m1.row_error_inflation_into(probe, 1.0, &mut r1);
            m_hi.row_error_inflation_into(probe, 1.0, &mut rhi);
            m_lo.row_error_inflation_into(probe, 1.0, &mut rlo);
            assert!(
                (r1[0] - rhi[0]).abs() < 1e-11 * r1[0].max(1.0)
                    && (r1[0] - rlo[0]).abs() < 1e-11 * r1[0].max(1.0),
                "probe={probe:?}: {r1:?} vs {rhi:?} vs {rlo:?}"
            );
        }
    }
}

/// PLAN 854: DPI fast path in `gate_combined` must only short-circuit when
/// `√(1 + upper) < limit` (matching `stream.rs`'s `r >= limit` withhold rule).
/// At exact boundaries where `√(1 + upper) == limit` (e.g. `limit = √2`,
/// `upper = 1.0`, or `limit = 1.5`, `upper = 1.25`), a confident censored row
/// whose true `√(1 + max(bound, 2 R_Tobit)) < limit` must not be falsely
/// withheld.
#[test]
fn gate_dpi_fast_path_respects_strict_limit_boundary() {
    let mut m = Tobit::new(cfg(1, Some(5.0), None)).unwrap();
    // Diagonal `G̃ = I_3`, `ψ = [0, 0, 1]` (`θ = 1`, `e_lo = 5.0` at every `x`,
    // `a_p = 0`), `w = w2 = 19` (`u = 1`, `n_kish = 19`, `q = 3` -> `bound = 0.2`),
    // and large `exact` so `s_d = 1e-20` (`n_fisher >> 19` and `upper == norm2`).
    m.start[0].done = true;
    m.psi[0] = vec![0.0, 0.0, 1.0];
    m.gram[0] = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    m.score[0] = vec![0.0, 0.0, 1.0];
    m.exact[0] = 1e40;
    m.w_target[0] = 19.0;
    m.w2[0] = 19.0;
    m.work.fac_ok[0] = false;

    let want_censored = (1.0 + 0.2_f64).sqrt();
    let sq2 = 2f64.sqrt();
    let mut out = Vec::new();

    // 1. Default `limit = √2`, `x = [0.0]` -> `bound = 0.2`, `upper = 1.0`,
    //    `r_upper = √2 == limit`: must evaluate exact `2 R_Tobit` and pass `< √2`.
    assert_eq!(gate::two_r_uncensored(1.0, 1e-20, 0.0), 1.0);
    assert!(m.error_inflation_gate_into(&[0.0], 1.0, &mut out, sq2));
    assert!(
        out[0] < sq2 && (out[0] - want_censored).abs() < 1e-12,
        "at limit=√2, upper=1.0: got {} want {want_censored}",
        out[0]
    );

    // 2. Exact binary boundary `limit = 1.5`, `x = [0.5]` -> `norm2 = 1.25`,
    //    `r_upper = (1 + upper).sqrt() == 1.5 == limit`: must fall through and pass `< 1.5`.
    assert!(m.error_inflation_gate_into(&[0.5], 1.0, &mut out, 1.5));
    assert!(
        out[0] < 1.5 && (out[0] - want_censored).abs() < 1e-12,
        "at limit=1.5, norm2=1.25: got {} want {want_censored}",
        out[0]
    );

    // 3. Exact `upper == 1.25` at `limit = 1.5` with nonzero `s_d = 0.05`
    //    (`piv_p = 20`, `n_fisher = 200 >> 19` -> `bound = 0.2` unchanged).
    {
        let mut m2 = m.clone();
        m2.exact[0] = 399.0;
        let d2 = 0.05_f64 * 0.05_f64;
        let sc2 = (1.25 - (2.0 * d2).exp_m1()) / (2.0 * d2).exp();
        let x_hit = (sc2 - 1.0).sqrt();
        let upper_hit = gate::two_r_uncensored((1.0 + x_hit * x_hit).sqrt(), 0.05, 0.0);
        assert_eq!((1.0 + upper_hit).sqrt(), 1.5);
        assert!(m2.error_inflation_gate_into(&[x_hit], 1.0, &mut out, 1.5));
        assert!(
            out[0] < 1.5 && (out[0] - want_censored).abs() < 1e-12,
            "at limit=1.5, upper={upper_hit}: got {} want {want_censored}",
            out[0]
        );
    }

    // 4. Strictly below `limit` (`limit = 1.5`, `x = [0.0]`, `upper = 1.0`,
    //    `r_upper = √2 < 1.5`): DPI fast path certifies and returns `√2 < 1.5`.
    assert!(m.error_inflation_gate_into(&[0.0], 1.0, &mut out, 1.5));
    assert!(
        out[0] < 1.5 && (out[0] - sq2).abs() < 1e-12,
        "DPI fast path should return √2 < 1.5: got {}",
        out[0]
    );

    // 5. Above `limit` (`limit = √2`, `x = [2.0]`, `upper = 5.0`, `r_upper = √6 > √2`):
    //    must fall through to exact `2 R_Tobit` so a confident deep-censored row passes.
    {
        let mut m3 = m.clone();
        m3.cfg.left = Some(15.0);
        assert!(m3.error_inflation_gate_into(&[2.0], 1.0, &mut out, sq2));
        assert!(
            out[0] < sq2 && (out[0] - want_censored).abs() < 1e-12,
            "deep-censored row with upper=5.0 must still pass: got {}",
            out[0]
        );
    }

    // 6. Huge finite `limit = 1e200` (where `limit * limit` would overflow):
    //    no overflow, certifies `r_upper = √2 < 1e200`.
    assert!(m.error_inflation_gate_into(&[0.0], 1.0, &mut out, 1e200));
    assert_eq!(out[0], sq2);
}

/// PLAN 854: `Tobit::recurse`'s overflow guard must stay active when
/// `fit_intercept == false` and `r.mid == true` with `w1 == 0` (guarding
/// `gram[p, p] += w * r.c2` and `score[p] += w * r.ht`), and must guard
/// `self.exact[j] += w * r.alpha`.
#[test]
fn recurse_overflow_guard_handles_mid_without_intercept_and_exact_weight() {
    // Case A: `fit_intercept = false`, narrow symmetric bracket `[-1, 1]` at
    // `θ = 1e-4` (`width = 2e-4 <= NARROW`, `midpoint = 0`, `x = [0]` -> `w1 = [0, 0]`,
    // `r.mid = true`, `r.c2 ≈ 1/3`). `gram[p, p] + w * r.c2` would overflow `f64::MAX`.
    let mut c = cfg(1, None, None);
    c.fit_intercept = false;
    c.brackets = vec![true];
    let mut m = Tobit::new(c).unwrap();
    m.start[0].done = true;
    m.psi[0] = vec![0.0, 1e-4];
    m.gram[0] = vec![1.0, 0.0, f64::MAX * 0.99];
    m.score[0] = vec![0.0, 0.0];
    m.exact[0] = 0.0;
    let before_fail = m.solve_failures();
    m.recurse(0, &[0.0], (-1.0, 1.0), fit::INTERVAL, 1e308);
    assert_eq!(m.solve_failures(), before_fail + 1);
    assert_eq!(m.gram[0][fit::at(1, 1)], f64::MAX * 0.99);
    assert!(m.gram[0].iter().all(|v| v.is_finite()));
    assert!(m.score[0].iter().all(|v| v.is_finite()));
    assert!(m.exact[0].is_finite());

    // Case B: `gram` and `score` updates stay finite; only `self.exact[0] + w * r.alpha`
    // would overflow `f64::MAX` and must be refused before mutating sums.
    let mut c2 = cfg(1, Some(-10.0), None);
    c2.fit_intercept = false;
    let mut m2 = Tobit::new(c2).unwrap();
    m2.start[0].done = true;
    m2.psi[0] = vec![0.0, 1e-4];
    m2.gram[0] = vec![1.0, 0.0, 1.0];
    m2.score[0] = vec![0.0, 0.0];
    m2.exact[0] = f64::MAX * 0.99;
    let before_fail2 = m2.solve_failures();
    m2.recurse(0, &[0.0], (0.0, 0.0), fit::EXACT, f64::MAX * 0.5);
    assert_eq!(m2.solve_failures(), before_fail2 + 1);
    assert!(m2.exact[0].is_finite());
    assert_eq!(m2.exact[0], f64::MAX * 0.99);
}
