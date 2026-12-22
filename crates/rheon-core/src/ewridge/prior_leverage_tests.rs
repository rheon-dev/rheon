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

/// The rows' decayed mean weight, `Σ λ^a w / Σ λ^a`: the size of one of
/// `prior_weight`'s pseudo-rows.
fn mean_weight(rows: &[([f64; 2], f64)]) -> f64 {
    let lam = 0.5f64.powf(1.0 / 10.0);
    let (mut num, mut den) = (0.0, 0.0);
    for (_, w) in rows {
        num = lam * num + w;
        den = lam * den + f64::from(*w > 0.0);
    }
    num / den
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
        let m = m.solved_copy().unwrap_or(m);
        let x = [4.5, 0.8];
        let mut z = Vec::new();
        if fi {
            z.push(1.0);
        }
        z.extend_from_slice(&x);
        for d in [1.0, 100.0] {
            let lam = 0.5f64.powf(d / 10.0);
            let mut inv = oracle_inverse(&c, &rows, lam, tau * mean_weight(&rows));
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

/// The leverage read between solves, after the rows' mean weight has moved
/// a thousandfold up or down since the last one (PLAN 802): the kept system
/// holds the prior at the size it was solved at, `τ m_s`, and the read at
/// `τ m` now. Its `G` is `r · (the solve's data) + τ m P`, `r` the weight now
/// over the solve's, which the written-out system of the solve's rows gives.
/// Reading the kept prior at the size it has now took `(r − 1) τ (m − m_s)`
/// off the diagonal: under light rows followed by heavy ones the matrix was
/// not positive definite, and Cook's distance and DFBETAS went missing.
#[test]
fn the_gram_leverage_between_solves_reads_the_prior_at_its_size_now() {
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
    for (fi, st, rs, pooled) in forms {
        for (before, after) in [(1e-3, 1.0), (1.0, 1e-3), (1.0, 1.0)] {
            let mut c = cfg(fi, st, rs, pooled);
            c.solve_every = 1e9;
            c.max_rows_between_solves = 12;
            let k = 2 + usize::from(fi);
            let mut m = EwRidge::new(c.clone()).unwrap();
            m.set_keep_factor(true);
            m.set_dynamic_prior(Some(vec![vec![0.2; k]])).unwrap();
            let mut s = 7u64;
            let mut rows = Vec::new();
            // The first solve falls on row 1 and the next on rows 13 and 25.
            for i in 0..31 {
                let x = [3.0 + 2.0 * lcg(&mut s), 2.0 * lcg(&mut s) - 1.0];
                let w = (0.5 + lcg(&mut s)) * if i < 25 { before } else { after };
                let y = 0.3 + 0.5 * x[0] - 0.2 * x[1] + (lcg(&mut s) - 0.5);
                m.step(&x, &[Some(y)], 1.0, w);
                rows.push((x, w));
            }
            assert!(m.solved_copy().is_none(), "no solve is due");
            let lam = 0.5f64.powf(1.0 / 10.0);
            let weight = |rows: &[([f64; 2], f64)]| rows.iter().fold(0.0, |a, r| lam * a + r.1);
            let solved = &rows[..25];
            let r = lam * weight(&rows) / weight(solved);
            let inv = oracle_inverse(&c, solved, r, tau * mean_weight(&rows));
            let x = [4.5, 0.8];
            let mut z = if fi { vec![1.0] } else { Vec::new() };
            z.extend_from_slice(&x);
            let gx: Vec<f64> = (0..k)
                .map(|i| (0..k).map(|j| inv[i * k + j] * z[j]).sum())
                .collect();
            let h_want: f64 = gx.iter().zip(&z).map(|(a, b)| a * b).sum();
            let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
            let what = format!(
                "intercept {fi} std {st} ridge_scale {rs} pooled {pooled}, {before} then {after}"
            );
            assert!(m.row_gram_leverage_into(&x, 1.0, true, &mut h, &mut g, &mut dg));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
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

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0) || (a.is_nan() && b.is_nan())
}

/// The row against the prior alone, in every form it takes, by its closed
/// form (`G = τ I`, so `h = z'z / τ`, `G⁻¹ x = z / τ`, `diag G⁻¹ = 1/τ`): the
/// row `[1, x]` or `x`; under `standardize` the level alone, 0 and NaN for
/// the slopes, whose prior is on a scale not yet seen; and under a
/// constraint `C β = r` the projected inverse `I/τ − Cᵀ C / (τ |C|²)`.
#[test]
fn the_cold_read_is_the_priors_closed_form_in_every_form() {
    let tau = 10.0;
    let x = [4.5, 0.8];
    let nan = f64::NAN;
    for fit_intercept in [true, false] {
        let off = usize::from(fit_intercept);
        let k = 2 + off;
        let z: Vec<f64> = if fit_intercept {
            vec![1.0, x[0], x[1]]
        } else {
            vec![x[0], x[1]]
        };
        let zz: f64 = z.iter().map(|v| v * v).sum();
        for standardize in [false, true] {
            let mut c = cfg(fit_intercept, standardize, false, true);
            c.prior_weight = Some(tau);
            let m = EwRidge::new(c).unwrap();
            let read = m.prior_cold_read(&x, tau, true).unwrap();
            let (gx, dg) = read.vecs.unwrap();
            if standardize {
                let level = if fit_intercept { 1.0 / tau } else { 0.0 };
                assert_eq!(read.h, level);
                let mut want = vec![nan; k];
                if fit_intercept {
                    want[0] = 1.0 / tau;
                }
                for (got, want) in gx.iter().zip(&want).chain(dg.iter().zip(&want)) {
                    assert!(close(*got, *want), "{gx:?} {dg:?} {want:?}");
                }
            } else {
                assert_eq!(read.h, zz / tau);
                assert_eq!(gx, z.iter().map(|v| v / tau).collect::<Vec<_>>());
                assert_eq!(dg, vec![1.0 / tau; k]);
            }
            let bare = m.prior_cold_read(&x, tau, false).unwrap();
            assert_eq!(bare.h, read.h);
            assert!(bare.vecs.is_none());
            assert!(m.prior_cold_read(&[x[0], f64::NAN], tau, true).is_none());
        }
        // `β_1 + β_2 = 0.3` on the slopes.
        let mut c = cfg(fit_intercept, false, false, true);
        c.prior_weight = Some(tau);
        c.constraints = Some(crate::lincon::LinearConstraints {
            matrix: vec![vec![1.0, 1.0]],
            rhs: vec![0.3],
        });
        let m = EwRidge::new(c).unwrap();
        let cr: Vec<f64> = (0..k).map(|i| if i < off { 0.0 } else { 1.0 }).collect();
        let cc: f64 = cr.iter().map(|v| v * v).sum();
        let inv = |i: usize, j: usize| f64::from(i == j) / tau - cr[i] * cr[j] / (tau * cc);
        let read = m.prior_cold_read(&x, tau, true).unwrap();
        let (gx, dg) = read.vecs.unwrap();
        let h: f64 = (0..k)
            .map(|i| z[i] * (0..k).map(|j| inv(i, j) * z[j]).sum::<f64>())
            .sum();
        assert!(close(read.h, h), "{} {h}", read.h);
        for i in 0..k {
            let g: f64 = (0..k).map(|j| inv(i, j) * z[j]).sum();
            assert!(close(gx[i], g), "{gx:?} at {i}");
            assert!(close(dg[i], inv(i, i)), "{dg:?} at {i}");
        }
    }
}

/// Two targets and two ridges, the second target with no row: its slots
/// (2 and 3, `target · combos + combo`) read the prior alone and the first
/// target's, kept nowhere, stay NaN, with the vectors in their own `k`-wide
/// places. A decay that has run to 0, or a minimum weight not met, or a row
/// that is not a number, leaves every slot NaN.
#[test]
fn a_target_with_no_weight_reads_the_prior_in_its_own_slots() {
    let tau = 10.0;
    let x = [4.5, 0.8];
    let k = 3;
    let mut c = cfg(true, false, false, true);
    c.n_targets = 2;
    c.ridge = vec![0.1, 1.0];
    c.prior_weight = Some(tau);
    let mut m = EwRidge::new(c.clone()).unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2; k], vec![0.3; k]]))
        .unwrap();
    let mut s = 11u64;
    for _ in 0..30 {
        let r = [3.0 + 2.0 * lcg(&mut s), 2.0 * lcg(&mut s) - 1.0];
        m.step(&r, &[Some(0.5 + r[0] - r[1] + lcg(&mut s)), None], 1.0, 1.0);
    }
    let zz = 1.0 + x[0] * x[0] + x[1] * x[1];
    let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
    assert!(m.row_gram_leverage_into(&x, 1.0, true, &mut h, &mut g, &mut dg));
    assert_eq!((h.len(), g.len(), dg.len()), (4, 4 * k, 4 * k));
    for slot in 0..2 {
        assert!(h[slot].is_nan(), "{h:?}");
        assert!(g[slot * k..(slot + 1) * k].iter().all(|v| v.is_nan()));
    }
    for slot in 2..4 {
        assert_eq!(h[slot], zz / tau, "{h:?}");
        assert_eq!(
            g[slot * k..(slot + 1) * k],
            [1.0 / tau, x[0] / tau, x[1] / tau]
        );
        assert_eq!(dg[slot * k..(slot + 1) * k], [1.0 / tau; 3]);
    }
    assert!(g[..2 * k].iter().chain(&dg[..2 * k]).all(|v| v.is_nan()));
    // Without the vectors only `h` is written.
    assert!(m.row_gram_leverage_into(&x, 1.0, false, &mut h, &mut g, &mut dg));
    assert!(h[..2].iter().all(|v| v.is_nan()));
    assert_eq!(h[2..], [zz / tau; 2]);
    // The decay run to nothing, a weight under `min_weight`, a row that is
    // not a number: nothing read.
    assert!(m.row_gram_leverage_into(&x, 1e6, true, &mut h, &mut g, &mut dg));
    assert!(h.iter().all(|v| v.is_nan()), "{h:?}");
    assert!(m.row_gram_leverage_into(&[x[0], f64::NAN], 1.0, true, &mut h, &mut g, &mut dg));
    assert!(h[2..].iter().all(|v| v.is_nan()), "{h:?}");
    let mut late = m.clone();
    std::sync::Arc::make_mut(&mut late.cfg).min_weight = 1e9;
    assert!(late.row_gram_leverage_into(&x, 1.0, true, &mut h, &mut g, &mut dg));
    assert!(h.iter().all(|v| v.is_nan()), "{h:?}");
}

/// The prior read refuses a system it cannot read, one at a time: a scale or
/// a decayed weight that is 0, negative, infinite or NaN, and a pooled
/// intercept whose weight is not positive; and reads the one it can.
#[test]
fn the_prior_gram_read_refuses_what_it_cannot_form() {
    let tau = 10.0;
    let c = cfg(true, false, false, true);
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    m.set_dynamic_prior(Some(vec![vec![0.2; 3]])).unwrap();
    let mut s = 3u64;
    for _ in 0..40 {
        let x = [3.0 + 2.0 * lcg(&mut s), 2.0 * lcg(&mut s) - 1.0];
        m.step(&x, &[Some(0.5 + x[0] - x[1] + lcg(&mut s))], 1.0, 1.0);
    }
    let (sys, _, _) = m.kept_system(0).unwrap();
    let sys = sys.clone();
    assert!(sys.centred && sys.intercept_weight.is_some());
    let x = [4.5, 0.8];
    let w = sys.scale;
    assert!(
        m.prior_gram_read(&sys, &x, None, 0.9 * w, tau, true)
            .is_some()
    );
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut bent = sys.clone();
        bent.scale = bad;
        assert!(
            m.prior_gram_read(&bent, &x, None, 0.9 * w, tau, true)
                .is_none(),
            "scale {bad}"
        );
        assert!(
            m.prior_gram_read(&sys, &x, None, bad, tau, true).is_none(),
            "decayed weight {bad}"
        );
    }
    // A system that kept no column reads the intercept alone, and still
    // refuses a scale that is not above 0.
    let mut empty = sys.clone();
    empty.z.clear();
    empty.s.clear();
    empty.mean.clear();
    empty.a = Default::default();
    assert!(
        m.prior_gram_read(&empty, &x, None, 0.9 * w, tau, true)
            .is_some()
    );
    empty.scale = 0.0;
    assert!(
        m.prior_gram_read(&empty, &x, None, 0.9 * w, tau, true)
            .is_none()
    );
    for bad in [0.0, -1.0, f64::NAN] {
        let mut bent = sys.clone();
        bent.intercept_weight = Some(bad);
        assert!(
            m.prior_gram_read(&bent, &x, None, 0.9 * w, tau, true)
                .is_none(),
            "intercept weight {bad}"
        );
    }
}
