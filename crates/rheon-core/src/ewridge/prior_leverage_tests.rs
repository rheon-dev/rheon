//! The Gram leverage Cook's distance and DFBETAS read under `prior_weight`
//! (review 2026-12-05, THY-11): the row enters the fit whose data have
//! decayed by the row's step and whose prior has not, so its leverage is
//! read against `λ·(data) + τ·(prior)`, not `λ·(data + prior)`.

use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(fit_intercept: bool, standardize: bool, ridge_scale: bool, pooled: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept,
        decay: Decay::Halflife(10.0),
        ridge: vec![0.0],
        feature_sets: vec![],
        standardize,
        ridge_scale,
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
        prior_weight: Some(10.0),
        prior_include_intercept: pooled,
    }
}

/// The decayed system in the coefficients' own units, written out: the rows'
/// weighted Gram over `[1, x]` (or `x`) at each row's decay and the read's
/// `λ`, and the prior's `τ Tᵀ P T`, `T` the map from the coefficients to the
/// ones the prior is placed on (the standardized, centred coefficients under
/// `standardize`) and `P` the identity, less the intercept where it is not
/// pooled. Its inverse is the oracle's (partial-pivot LU), no Cholesky.
fn oracle_inverse(c: &EwRidgeCfg, rows: &[([f64; 2], f64)], lam_read: f64, tau: f64) -> Vec<f64> {
    let k = c.n_features + usize::from(c.fit_intercept);
    let lam_row = 0.5f64.powf(1.0 / 10.0);
    let n = rows.len();
    let z_of = |x: &[f64; 2]| -> Vec<f64> {
        let mut z = Vec::with_capacity(k);
        if c.fit_intercept {
            z.push(1.0);
        }
        z.extend_from_slice(x);
        z
    };
    let mut g = vec![0.0; k * k];
    let (mut sw, mut m, mut m2) = (0.0, [0.0; 2], [0.0; 2]);
    for (t, (x, w)) in rows.iter().enumerate() {
        let wt = w * lam_row.powi((n - 1 - t) as i32) * lam_read;
        let z = z_of(x);
        for i in 0..k {
            for j in 0..k {
                g[i * k + j] += wt * z[i] * z[j];
            }
        }
        sw += wt;
        for i in 0..2 {
            m[i] += wt * x[i];
            m2[i] += wt * x[i] * x[i];
        }
    }
    let mean = [m[0] / sw, m[1] / sw];
    // `T`, row-major `k × k`.
    let mut t = vec![0.0; k * k];
    for i in 0..k {
        t[i * k + i] = 1.0;
    }
    if c.standardize {
        let off = usize::from(c.fit_intercept);
        for i in 0..2 {
            let s = if c.fit_intercept {
                (m2[i] / sw - mean[i] * mean[i]).sqrt()
            } else {
                (m2[i] / sw).sqrt()
            };
            t[(i + off) * k + i + off] = s;
            if c.fit_intercept {
                t[i + 1] = mean[i];
            }
        }
    }
    let pooled = |i: usize| !(c.fit_intercept && i == 0 && !c.prior_include_intercept);
    for i in 0..k {
        for j in 0..k {
            g[i * k + j] += tau
                * (0..k)
                    .filter(|&a| pooled(a))
                    .map(|a| t[a * k + i] * t[a * k + j])
                    .sum::<f64>();
        }
    }
    oracle::inverse(&g)
}

/// Every form the prior's solve takes -- centred with the intercept pooled
/// or not, standardized or not, through the origin, on the sum scale --
/// read on the next row (`λ` near 1) and after a gap of ten half-lives
/// (`λ = 2⁻¹⁰`): the row's leverage, `G⁻¹ x` and `diag(G⁻¹)` are the
/// written-out system's. Before, the prior was divided by `λ` with the
/// data, and after the gap a prior of 10 read as one of 10 240.
#[test]
fn the_gram_leverage_under_a_prior_decays_the_data_alone() {
    let tau = 10.0;
    let forms = [
        (true, false, false, true),
        (true, false, false, false),
        (true, true, false, true),
        (true, true, false, false),
        (false, false, false, true),
        (false, true, false, true),
        (true, false, true, true),
        (true, false, true, false),
    ];
    let runs = forms.iter().map(|&f| (f, false)).chain([
        ((true, false, false, true), true),
        ((true, true, false, true), true),
    ]);
    for ((fi, st, rs, pooled), con) in runs {
        let mut c = cfg(fi, st, rs, pooled);
        if con {
            c.constraints = Some(crate::lincon::LinearConstraints {
                matrix: vec![vec![1.0, 1.0]],
                rhs: vec![0.3],
            });
        }
        let k = 2 + usize::from(fi);
        let mut m = EwRidge::new(c.clone()).unwrap();
        m.set_keep_factor(true);
        m.set_dynamic_prior(Some(vec![vec![0.2; k]])).unwrap();
        let mut s = 7u64;
        let mut rows = Vec::new();
        for _ in 0..60 {
            let x = [3.0 + 2.0 * lcg(&mut s), 2.0 * lcg(&mut s) - 1.0];
            let w = 0.5 + lcg(&mut s);
            let y = 0.3 + 0.5 * x[0] - 0.2 * x[1] + (lcg(&mut s) - 0.5);
            m.step(&x, &[Some(y)], 1.0, w);
            rows.push((x, w));
        }
        let x = [4.5, 0.8];
        let mut z = Vec::new();
        if fi {
            z.push(1.0);
        }
        z.extend_from_slice(&x);
        for d in [1.0, 100.0] {
            let lam = 0.5f64.powf(d / 10.0);
            let mut inv = oracle_inverse(&c, &rows, lam, tau);
            if con {
                // `G_c⁻¹ = G⁻¹ − G⁻¹ Cᵀ (C G⁻¹ Cᵀ)⁻¹ C G⁻¹`, `C` the slopes' row.
                let cr: Vec<f64> = (0..k).map(|i| if i == 0 { 0.0 } else { 1.0 }).collect();
                let gc: Vec<f64> = (0..k)
                    .map(|i| (0..k).map(|j| inv[i * k + j] * cr[j]).sum())
                    .collect();
                let cgc: f64 = gc.iter().zip(&cr).map(|(a, b)| a * b).sum();
                for i in 0..k {
                    for j in 0..k {
                        inv[i * k + j] -= gc[i] * gc[j] / cgc;
                    }
                }
            }
            let gx: Vec<f64> = (0..k)
                .map(|i| (0..k).map(|j| inv[i * k + j] * z[j]).sum())
                .collect();
            let h_want: f64 = gx.iter().zip(&z).map(|(a, b)| a * b).sum();
            let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
            let what =
                format!("intercept {fi} std {st} ridge_scale {rs} pooled {pooled} con {con} d {d}");
            assert!(m.row_gram_leverage_into(&x, d, false, &mut h, &mut g, &mut dg));
            assert!(close(h[0], h_want), "{what}: h {} vs {h_want}", h[0]);
            assert!(m.row_gram_leverage_into(&x, d, true, &mut h, &mut g, &mut dg));
            assert!(close(h[0], h_want), "{what}: h {} vs {h_want}", h[0]);
            for i in 0..k {
                assert!(close(g[i], gx[i]), "{what}: G⁻¹x {g:?} vs {gx:?}");
                assert!(close(dg[i], inv[i * k + i]), "{what}: diag[{i}] {dg:?}");
            }
        }
    }
}

/// At a weight of 0 the fit is the prior's alone, `G = τ P` in the prior's
/// coordinates, so the row's leverage is `z'z / τ`: the row's error
/// inflation's `sqrt(1 + z'z / τ)` at the same row, where both were
/// absent from the Gram leverage, Cook's distance and DFBETAS.
#[test]
fn the_gram_leverage_at_weight_zero_is_the_priors() {
    let tau = 10.0;
    let c = cfg(true, false, false, true);
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    m.set_dynamic_prior(Some(vec![vec![0.2; 3]])).unwrap();
    let x = [4.5, 0.8];
    let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
    let mut infl = Vec::new();
    for _ in 0..2 {
        assert!(m.row_gram_leverage_into(&x, 1.0, true, &mut h, &mut g, &mut dg));
        assert!(m.row_error_inflation_into(&x, 1.0, &mut infl));
        let zz = 1.0 + (x[0] * x[0] + x[1] * x[1]);
        assert_eq!(h[0], zz / tau, "{h:?}");
        assert_eq!(infl[0], (1.0 + h[0]).sqrt(), "{infl:?}");
        assert_eq!(g, vec![1.0 / tau, x[0] / tau, x[1] / tau]);
        assert_eq!(dg, vec![1.0 / tau; 3]);
        // A row of weight 0 learns nothing; the fit is the prior's still.
        m.step(&x, &[Some(1.0)], 1.0, 0.0);
    }
}
