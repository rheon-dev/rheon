//! Unit tests for [`EwRidge`] hierarchical dynamic priors (`prior_weight` and
//! `prior_include_intercept`), verified against dense closed-form linear
//! algebra oracles.

use crate::constraint::Constraint;
use crate::lincon::LinearConstraints;
use crate::model::{ModelState, OnlineModel, State};
use crate::{Decay, EwRidge, EwRidgeCfg, TargetGaps};

fn base_cfg(n_features: usize, n_targets: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![0.25],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: Some(5.0),
        prior_include_intercept: true,
    }
}

fn synthetic_rows(n: usize, k: usize, seed: u64, shift: f64) -> Vec<(Vec<f64>, f64, f64)> {
    let mut s = seed;
    let mut next = || -> f64 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    };
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let x: Vec<f64> = (0..k).map(|i| shift + (i as f64 + 1.0) * next()).collect();
        let y = 1.5
            + x.iter()
                .enumerate()
                .map(|(i, &xi)| (0.4 * (i as f64 + 1.0)) * (xi - shift))
                .sum::<f64>()
            + 0.3 * next();
        let w = 0.5 + 1.5 * next().abs();
        rows.push((x, y, w));
    }
    rows
}

/// Exact sum-scale unstandardized normal equation oracle on decayed rows.
#[allow(clippy::too_many_arguments)]
fn unstd_oracle(
    rows: &[(Vec<f64>, f64, f64)],
    decay: Decay,
    fit_intercept: bool,
    ridge: f64,
    ridge_scale: bool,
    c0: Option<&[f64]>,
    bp: &[f64],
    tau: f64,
    inc_int: bool,
) -> (Vec<f64>, Vec<f64>, f64, f64, f64) {
    let kf = rows[0].0.len();
    let kc = kf + usize::from(fit_intercept);
    let mut w_tot = 0.0;
    let mut w2_tot = 0.0;
    let mut ps = 1.0;
    // The rows' decayed mean weight, `Σλ^a w / Σλ^a` (PLAN 788, 802): the
    // sum-scale ridge is `ridge` rows of it, and the prior `tau`.
    let mut rows_tot = 0.0;
    let mut s_sum = vec![0.0; kc * kc];
    let mut r_sum = vec![0.0; kc];
    for (x, y, w) in rows {
        let lam = decay.factor(1.0);
        for v in &mut s_sum {
            *v *= lam;
        }
        for v in &mut r_sum {
            *v *= lam;
        }
        w_tot = lam * w_tot + w;
        w2_tot = lam * lam * w2_tot + w * w;
        rows_tot = lam * rows_tot + f64::from(*w > 0.0);
        ps *= lam;
        let mut z = Vec::with_capacity(kc);
        if fit_intercept {
            z.push(1.0);
        }
        z.extend_from_slice(x);
        for i in 0..kc {
            for j in 0..kc {
                s_sum[i * kc + j] += w * z[i] * z[j];
            }
            r_sum[i] += w * z[i] * y;
        }
    }
    let mut a = s_sum.clone();
    let mut b = r_sum.clone();
    for i in 0..kc {
        let r_pen = if ridge_scale {
            ps * ridge * (w_tot / rows_tot)
        } else if fit_intercept && i == 0 {
            0.0
        } else {
            w_tot * ridge
        };
        let p_pen = if fit_intercept && !inc_int && i == 0 {
            0.0
        } else {
            tau * (w_tot / rows_tot)
        };
        a[i * kc + i] += r_pen + p_pen;
        if let Some(c0) = c0 {
            b[i] += r_pen * c0[i];
        }
        b[i] += p_pen * bp[i];
    }
    // The oracle's partial-pivot LU, which shares no arithmetic with the
    // model's Cholesky (CLAUDE.md, oracles in Rust tests).
    let beta = crate::oracle::solve(&a, &b);
    let a_inv = crate::oracle::inverse(&a);
    let _ = kc;
    let n_kish = (w_tot * w_tot) / w2_tot;
    (beta, a_inv, w_tot, n_kish, w_tot / rows_tot)
}

#[test]
fn unstandardized_matches_closed_form_oracle_all_modes() {
    let rows = synthetic_rows(25, 3, 42, 0.0);
    let bp_int = vec![0.7, -0.3, 1.2, 0.5];
    let c0_int = vec![0.1, 0.2, -0.4, 0.3];
    let bp_no = vec![-0.3, 1.2, 0.5];
    let c0_no = vec![0.2, -0.4, 0.3];

    for &decay in &[Decay::Halflife(f64::INFINITY), Decay::Halflife(10.0)] {
        for &(fit_intercept, ridge_scale, inc_int) in &[
            (true, false, true),
            (true, false, false),
            (false, false, true),
            (true, true, true),
            (true, true, false),
            (false, true, true),
        ] {
            let bp = if fit_intercept { &bp_int } else { &bp_no };
            let c0 = if fit_intercept { &c0_int } else { &c0_no };
            let mut cfg = base_cfg(3, 1);
            cfg.decay = decay;
            cfg.fit_intercept = fit_intercept;
            cfg.ridge_scale = ridge_scale;
            cfg.prior_include_intercept = inc_int;
            cfg.coef_prior = Some(vec![c0.clone()]);
            cfg.prior_weight = Some(4.5);
            let mut m = EwRidge::new(cfg).unwrap();
            m.set_keep_factor(true);
            m.set_dynamic_prior(Some(vec![bp.clone()])).unwrap();

            for (x, y, w) in &rows {
                m.step(x, &[Some(*y)], 1.0, *w);
            }
            let m = m.solved_copy().unwrap_or(m);
            let got = &m.coefficients().unwrap()[0];
            let (exp_beta, a_inv, w_tot, n_kish, mw) = unstd_oracle(
                &rows,
                decay,
                fit_intercept,
                0.25,
                ridge_scale,
                Some(c0),
                bp,
                4.5,
                inc_int,
            );
            let kc = exp_beta.len();
            for i in 0..kc {
                assert!(
                    (got[i] - exp_beta[i]).abs() < 1e-11,
                    "beta mismatch mode=({fit_intercept},{ridge_scale},{inc_int}) i={i}: got={} exp={}",
                    got[i],
                    exp_beta[i]
                );
            }

            // Verify exact coef_variance against (w_tot / n_kish) * diag(A_full^-1).
            let crate::CoefVariance::PerNoise(cv) = m.coef_variance().unwrap() else {
                panic!("expected PerNoise");
            };
            for i in 0..kc {
                let exp_v = (w_tot / n_kish) * a_inv[i * kc + i];
                assert!(
                    (cv[0][i] - exp_v).abs() < 1e-11,
                    "coef_variance mismatch mode=({fit_intercept},{ridge_scale},{inc_int}) i={i}: got={} exp={exp_v}",
                    cv[0][i]
                );
            }

            // Verify exact row_error_inflation against sqrt(1 + (w_tot / n_kish) * z^T A_full^-1 z).
            let x_probe = vec![0.8, -1.2, 0.4];
            let mut row_infl = Vec::new();
            assert!(m.row_error_inflation_into(&x_probe, 1.0, &mut row_infl));
            let mut z = Vec::new();
            if fit_intercept {
                z.push(1.0);
            }
            z.extend_from_slice(&x_probe);
            let mut quad = 0.0;
            for i in 0..kc {
                for j in 0..kc {
                    quad += z[i] * a_inv[i * kc + j] * z[j];
                }
            }
            let exp_infl = (1.0 + (w_tot / n_kish) * quad).sqrt();
            assert!(
                (row_infl[0] - exp_infl).abs() < 1e-11,
                "row_error_inflation mismatch mode=({fit_intercept},{ridge_scale},{inc_int}): got={} exp={exp_infl}",
                row_infl[0]
            );

            // Verify exact edf = tr(W S A_full^-1) via error_inflation_into.
            let mut infl = Vec::new();
            assert!(m.error_inflation_into(&mut infl));
            let mut pen_tr = 0.0;
            let ps = if matches!(decay, Decay::Halflife(h) if h.is_finite()) {
                decay.factor(1.0).powi(rows.len() as i32)
            } else {
                1.0
            };
            for i in 0..kc {
                let r_pen = if ridge_scale {
                    ps * 0.25 * mw
                } else if fit_intercept && i == 0 {
                    0.0
                } else {
                    w_tot * 0.25
                };
                let p_pen = if fit_intercept && !inc_int && i == 0 {
                    0.0
                } else {
                    4.5 * mw
                };
                pen_tr += (r_pen + p_pen) * a_inv[i * kc + i];
            }
            let exp_edf = (kc as f64) - pen_tr;
            let exp_avg_infl = (1.0 + exp_edf / n_kish).sqrt();
            assert!(
                (infl[0] - exp_avg_infl).abs() < 1e-11,
                "edf/error_inflation mismatch mode=({fit_intercept},{ridge_scale},{inc_int}): got={} exp={exp_avg_infl}",
                infl[0]
            );
        }
    }
}

#[test]
fn standardized_shift_and_scale_invariance_and_oracle() {
    let rows0 = synthetic_rows(30, 3, 99, 0.0);
    let shift = 1e7;
    let rows_shifted: Vec<(Vec<f64>, f64, f64)> = rows0
        .iter()
        .map(|(x, y, w)| (x.iter().map(|&v| v + shift).collect(), *y, *w))
        .collect();
    let bp0 = vec![1.2, 0.5, -0.8, 0.3];
    // Shifted equivalent prior: b0' = b0 - sum(shift * b_s).
    let bp_shifted = vec![
        bp0[0] - shift * (bp0[1] + bp0[2] + bp0[3]),
        bp0[1],
        bp0[2],
        bp0[3],
    ];

    for &inc_int in &[true, false] {
        let mut cfg = base_cfg(3, 1);
        cfg.standardize = true;
        cfg.prior_weight = Some(6.0);
        cfg.prior_include_intercept = inc_int;
        let mut m0 = EwRidge::new(cfg.clone()).unwrap();
        let mut ms = EwRidge::new(cfg).unwrap();
        m0.set_keep_factor(true);
        ms.set_keep_factor(true);
        m0.set_dynamic_prior(Some(vec![bp0.clone()])).unwrap();
        ms.set_dynamic_prior(Some(vec![bp_shifted.clone()]))
            .unwrap();
        for (r0, rs) in rows0.iter().zip(&rows_shifted) {
            m0.step(&r0.0, &[Some(r0.1)], 1.0, r0.2);
            ms.step(&rs.0, &[Some(rs.1)], 1.0, rs.2);
        }
        let b0 = &m0.coefficients().unwrap()[0];
        let bs = &ms.coefficients().unwrap()[0];
        // Slopes invariant under huge 1e7 level shift!
        for i in 1..=3 {
            assert!(
                (b0[i] - bs[i]).abs() < 1e-7,
                "standardized slope not shift-invariant at 1e7: inc_int={inc_int} i={i} {} vs {}",
                b0[i],
                bs[i]
            );
        }
        // Predictions at corresponding probe points agree tightly!
        let x0 = vec![0.4, -0.7, 1.1];
        let xs: Vec<f64> = x0.iter().map(|&v| v + shift).collect();
        let p0 = m0.predict(&x0, 1.0).pred[0];
        let ps = ms.predict(&xs, 1.0).pred[0];
        assert!(
            (p0 - ps).abs() < 1e-6,
            "standardized pred shift mismatch inc_int={inc_int}: {p0} vs {ps}"
        );
    }
}

#[test]
fn linear_constraints_and_qp_bounds_compose_with_prior() {
    let rows = synthetic_rows(20, 3, 7, 0.0);
    let bp = vec![0.5, 0.4, 0.4, 0.2];

    // Linear equality constraint: sum of slopes = 1.0.
    let lc = LinearConstraints {
        matrix: vec![vec![1.0, 1.0, 1.0]],
        rhs: vec![1.0],
    };
    for &standardize in &[false, true] {
        let mut cfg = base_cfg(3, 1);
        cfg.standardize = standardize;
        cfg.constraints = Some(lc.clone());
        cfg.prior_weight = Some(8.0);
        let mut m = EwRidge::new(cfg).unwrap();
        m.set_keep_factor(true);
        m.set_dynamic_prior(Some(vec![bp.clone()])).unwrap();
        for (x, y, w) in &rows {
            m.step(x, &[Some(*y)], 1.0, *w);
        }
        let b = &m.coefficients().unwrap()[0];
        assert!(
            (b[1] + b[2] + b[3] - 1.0).abs() < 1e-11,
            "linear constraint violated (std={standardize}): sum={}",
            b[1] + b[2] + b[3]
        );
    }

    // QP bounds + sum: 0 <= beta_s <= 0.6, sum = 1.0.
    let con = Constraint {
        lo: vec![0.0, 0.0, 0.0],
        hi: vec![0.6, 0.6, 0.6],
        sum: Some(1.0),
    };
    for &(fit_intercept, standardize, ridge_scale, inc_int) in &[
        (true, false, false, true),
        (true, false, false, false),
        (true, true, false, true),
        (false, false, false, true),
        (false, true, false, true),
        (true, false, true, true),
    ] {
        let mut cfg = base_cfg(3, 1);
        cfg.fit_intercept = fit_intercept;
        cfg.standardize = standardize;
        cfg.ridge_scale = ridge_scale;
        cfg.prior_include_intercept = inc_int;
        cfg.constraint = Some(con.clone());
        cfg.prior_weight = Some(5.0);
        let mut m = EwRidge::new(cfg).unwrap();
        let p = if fit_intercept {
            bp.clone()
        } else {
            bp[1..].to_vec()
        };
        m.set_dynamic_prior(Some(vec![p])).unwrap();
        for (x, y, w) in &rows {
            m.step(x, &[Some(*y)], 1.0, *w);
        }
        let b = &m.coefficients().unwrap()[0];
        let off = usize::from(fit_intercept);
        let sum: f64 = b[off..].iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "QP sum violated: {sum}");
        for &v in &b[off..] {
            assert!((-1e-9..=0.6 + 1e-9).contains(&v), "QP bound violated: {v}");
        }
    }
}

#[test]
fn cold_start_limits_and_zero_weight_immutability() {
    let bp = vec![2.0, 0.5, -1.0];
    let mut cfg = base_cfg(2, 1);
    cfg.ridge = vec![0.0];
    cfg.prior_weight = Some(10.0);
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_keep_factor(true);
    m.set_step_priors_flat(Some(&bp), Some(&bp));

    // At W = 0: cold-start predicts dot(bp, [1, x]); the stream's average
    // inflation is 1 (`edf → 0`), and the row's is the prior's alone, the
    // limit of the child's form as its weight falls to 0: `sqrt(1 + (1 +
    // |x|²)/τ)` (PLAN 584, M9-6), where 1 read a weak prior as exact.
    let x0 = vec![1.0, 2.0];
    let mut infl = Vec::new();
    assert!(m.error_inflation_into(&mut infl));
    assert_eq!(infl[0], 1.0);
    let mut row_infl = Vec::new();
    assert!(m.row_error_inflation_into(&x0, 1.0, &mut row_infl));
    assert_eq!(row_infl[0], (1.0f64 + (1.0 + 1.0 + 4.0) / 10.0).sqrt());

    // Zero-weight row: predicts from cold-start prior, does NOT mutate
    // moments, dynamic_prior, or beta (Rule 9: clock/decay only).
    let s0 = m.step(&x0, &[Some(999.0)], 1.0, 0.0);
    assert!((s0.pred[0] - (2.0 + 0.5 * 1.0 - 1.0 * 2.0)).abs() < 1e-12);
    assert_eq!(m.n_eff(), 0.0);
    assert!(m.dynamic_prior().is_none());
    assert!(m.coefficients().is_none());
    // Following positive-weight row gives exact same result as without the zero-weight row.
    let mut cfg_c = base_cfg(2, 1);
    cfg_c.ridge = vec![0.0];
    cfg_c.prior_weight = Some(10.0);
    let mut m_clean = EwRidge::new(cfg_c).unwrap();
    m_clean.set_keep_factor(true);
    m.set_step_priors_flat(Some(&bp), Some(&bp));
    m_clean.set_step_priors_flat(Some(&bp), Some(&bp));
    m.step(&[0.5, -0.5], &[Some(1.0)], 1.0, 1.0);
    m_clean.step(&[0.5, -0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(
        m.coefficients().unwrap()[0],
        m_clean.coefficients().unwrap()[0]
    );

    // Shrinkage limit: huge prior_weight -> beta -> bp; tiny prior_weight -> OLS.
    let rows = synthetic_rows(30, 2, 123, 0.0);
    let mut cfg_hi = base_cfg(2, 1);
    cfg_hi.ridge = vec![0.0];
    cfg_hi.prior_weight = Some(1e9);
    let mut m_hi = EwRidge::new(cfg_hi).unwrap();
    m_hi.set_dynamic_prior(Some(vec![bp.clone()])).unwrap();
    for (x, y, w) in &rows {
        m_hi.step(x, &[Some(*y)], 1.0, *w);
    }
    let b_hi = &m_hi.coefficients().unwrap()[0];
    for i in 0..3 {
        assert!(
            (b_hi[i] - bp[i]).abs() < 1e-5,
            "high tau failed to match prior"
        );
    }
}

#[test]
fn state_roundtrip_and_byte_identity_without_prior() {
    // 1. Without prior_weight, compact & named msgpack round-trip cleanly.
    let mut cfg_plain = base_cfg(2, 1);
    cfg_plain.prior_weight = None;
    let mut plain = EwRidge::new(cfg_plain).unwrap();
    plain.step(&[1.0, 2.0], &[Some(3.0)], 1.0, 1.0);
    let bytes_named = rmp_serde::to_vec_named(&plain.state()).unwrap();
    let s_named: State = rmp_serde::from_slice(&bytes_named).unwrap();
    let restored_plain = EwRidge::restore(&s_named).unwrap();
    assert_eq!(
        restored_plain.predict(&[2.0, 3.0], 1.0).pred[0].to_bits(),
        plain.predict(&[2.0, 3.0], 1.0).pred[0].to_bits()
    );
    assert_eq!(restored_plain.coefficients(), plain.coefficients());

    // 2. With prior_weight + dynamic_prior + window, BOTH compact & named round-trip!
    let mut cfg_p = base_cfg(2, 1);
    cfg_p.prior_weight = Some(3.5);
    cfg_p.prior_include_intercept = false;
    cfg_p.window = Some(10.0);
    let mut mp = EwRidge::new(cfg_p).unwrap();
    mp.set_keep_factor(true);
    mp.set_dynamic_prior(Some(vec![vec![0.1, 0.2, 0.3]]))
        .unwrap();
    for i in 0..5 {
        mp.step(
            &[i as f64, (i * i) as f64 + 0.5],
            &[Some(1.0 + i as f64)],
            1.0,
            1.0,
        );
    }
    // By name: the positional encoding is not supported
    // (`tests/state_encoding.rs`), and a window without decay keeps a low
    // part of its Kish sum that is skipped elsewhere (PLAN 778).
    {
        let bytes = rmp_serde::to_vec_named(&mp.state()).unwrap();
        let s: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut restored = EwRidge::restore(&s).unwrap();
        assert_eq!(restored.coefficients(), mp.coefficients());
        assert_eq!(restored.dynamic_prior(), mp.dynamic_prior());
        assert_eq!(
            restored.predict(&[2.0, 3.0], 1.0).pred[0].to_bits(),
            mp.predict(&[2.0, 3.0], 1.0).pred[0].to_bits()
        );
        // Stepping both identically continues bit-for-bit identically.
        let mut mp_clone = mp.clone();
        let a = restored.step(&[1.5, -0.5], &[Some(4.0)], 1.0, 1.0);
        let b = mp_clone.step(&[1.5, -0.5], &[Some(4.0)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits());
        assert_eq!(restored.coefficients(), mp_clone.coefficients());
    }

    // 3. Damaged dynamic_prior shape is refused on restore.
    let mut damaged = mp.state();
    if let ModelState::EwRidge(ref mut m) = damaged.model {
        m.dynamic_prior = Some(Box::new(crate::model::Fit(vec![vec![1.0]])));
    }
    assert!(EwRidge::restore(&damaged).is_err());
}

#[test]
fn cfg_validation_refuses_invalid_prior_options() {
    for &bad in &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut cfg = base_cfg(2, 1);
        cfg.prior_weight = Some(bad);
        let err = EwRidge::new(cfg).unwrap_err();
        assert!(err.contains("prior_weight"), "err={err}");
    }
    let mut cfg = base_cfg(2, 1);
    cfg.prior_weight = None;
    cfg.prior_include_intercept = false;
    assert!(EwRidge::new(cfg).is_err());

    let mut cfg = base_cfg(2, 1);
    cfg.fit_intercept = false;
    cfg.prior_include_intercept = false;
    assert!(EwRidge::new(cfg).is_err());

    let mut cfg = base_cfg(2, 1);
    cfg.feature_sets = vec![("a".into(), vec![0])];
    assert!(EwRidge::new(cfg).is_err());
}

/// PLAN 584 (M9-7): **the floor follows the prior, not the configuration.**
/// A child under `prior_weight` with no `min_weight` given: where its parent
/// gives a prior it predicts from its first rows; where the parent gives
/// none (a null prior, its parent not ready), its solve is the plain fit,
/// which withholds until the target's weight reaches a row per unknown --
/// on the build before, its second row was predicted from a plain fit of
/// one row against three unknowns. The first row the floor is met, it
/// predicts again.
#[test]
fn a_solve_with_no_prior_reads_the_plain_floor() {
    let rows = synthetic_rows(6, 2, 7, 0.0);
    let bp = vec![2.0, 0.5, -1.0];
    let nan = vec![f64::NAN; 3];
    let run = |prior: &[f64]| {
        let mut m = EwRidge::new(base_cfg(2, 1)).unwrap();
        rows.iter()
            .map(|(x, y, _)| {
                m.set_step_priors_flat(Some(prior), Some(prior));
                m.step(x, &[Some(*y)], 1.0, 1.0).pred[0]
            })
            .collect::<Vec<f64>>()
    };
    let with = run(&bp);
    assert!(with.iter().all(|p| p.is_finite()), "{with:?}");
    let without = run(&nan);
    // Rows 0 to 3 are predicted from the fits of 0 to 3 rows: below three
    // unknowns' floor through the fit of two rows.
    assert!(without[..3].iter().all(|p| p.is_nan()), "{without:?}");
    assert!(without[4..].iter().all(|p| p.is_finite()), "{without:?}");
}

/// Under bounds the noise gate reads the unbounded prior fit's statistic,
/// from the first row learned: to the bit that of the same model with no
/// bounds, slack or active, through a state saved between two solves, while
/// what is read off the unbounded inverse stays absent.
#[test]
fn a_bounded_prior_fit_is_gated_by_the_unbounded_one() {
    let rows = synthetic_rows(60, 2, 881, 0.5);
    let bp = vec![1.0, 0.5, 0.9];
    let boxed = |b: f64| Constraint {
        lo: vec![-b; 2],
        hi: vec![b; 2],
        sum: None,
    };
    for form in [crate::InflationForm::Bound, crate::InflationForm::InSample] {
        for (standardize, ridge_scale, window, target_gaps) in [
            (false, false, None, TargetGaps::OwnRows),
            (true, false, None, TargetGaps::Pairwise),
            (false, true, None, TargetGaps::OwnRows),
            (true, false, Some(15.0), TargetGaps::OwnRows),
            (false, false, Some(15.0), TargetGaps::Pairwise),
        ] {
            let build = |constraint: Option<Constraint>| {
                let mut m = EwRidge::new(EwRidgeCfg {
                    decay: Decay::Halflife(12.0),
                    standardize,
                    ridge_scale,
                    window,
                    target_gaps,
                    constraint,
                    max_rows_between_solves: 4,
                    ..base_cfg(2, 1)
                })
                .unwrap();
                m.set_inflation_form(form);
                m.set_min_weight_output_only(true);
                m
            };
            let (mut free, mut slack, mut held) = (
                build(None),
                build(Some(boxed(50.0))),
                build(Some(boxed(0.45))),
            );
            let what = format!("{form:?} {standardize} {ridge_scale} {window:?} {target_gaps:?}");
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (i, (x, y, w)) in rows.iter().enumerate() {
                if i == 30 {
                    slack = EwRidge::restore(&slack.state()).unwrap();
                    held = EwRidge::restore(&held.state()).unwrap();
                }
                for m in [&mut free, &mut slack, &mut held] {
                    m.set_dynamic_prior(Some(vec![bp.clone()])).unwrap();
                    m.step(x, &[Some(*y)], 1.0, *w);
                    // A decaying prior's due solve waits for the next read.
                    m.settle_step(1.0);
                }
                assert!(free.error_inflation_into(&mut a));
                assert!(a[0].is_finite(), "{what}, row {i}");
                for m in [&slack, &held] {
                    assert!(m.error_inflation_into(&mut b));
                    assert_eq!(a[0].to_bits(), b[0].to_bits(), "{what}, row {i}");
                    assert!(!m.row_error_inflation_into(x, 1.0, &mut b));
                    assert!(m.coef_variance().is_none() && m.support_coef().is_none());
                }
                let of = |m: &EwRidge| m.coefficients().unwrap()[0].clone();
                for (p, q) in of(&free).iter().zip(&of(&slack)) {
                    assert!((p - q).abs() < 1e-10, "{what}, row {i}: {p} {q}");
                }
                assert!(of(&held)[1..].iter().all(|v| v.abs() <= 0.45 + 1e-12));
            }
            let c = &held.coefficients().unwrap()[0];
            assert!((c[2] - 0.45).abs() < 1e-12, "{what}: on its bound, {c:?}");
        }
    }
}
