//! PLAN 678: the one pass reads each slope's penalty from its feature's
//! spread at the rows' raw weights, as the refit and the batch definition
//! do, where it read the spread at the sides' weights its sums hold.

use super::tests::stream_of;
use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(k: usize, tau: f64, ridge: f64, icpt: bool) -> ExpectileCfg {
    ExpectileCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: icpt,
        decay: Decay::Lam(0.995),
        expectile: tau,
        ridge,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
        adaptive_refit: false,
        solve_every: None,
        max_rows_between_solves: None,
        standardize: true,
    }
}

/// `n` rows of [`stream_of`]'s, the features shifted off 0 (so a mean
/// square is not a spread) and spread unevenly, each with a weight in
/// `[0.25, 2.25)`.
fn weighted(k: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64, f64)> {
    let mut s = seed ^ 678;
    stream_of(k, n, seed)
        .into_iter()
        .map(|(x, y)| {
            let x: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, v)| 1.5 + (i as f64 + 1.0) * v)
                .collect();
            (x, y, 0.25 + 2.0 * lcg(&mut s))
        })
        .collect()
}

/// The penalty's diagonal in sums form, `r V s_i`, `V = Σ v` and `s_i`
/// each penalized column's spread at the raw weights `v` (about its
/// weighted mean beside an intercept, its mean square without one; 1 where
/// it is 0), 0 on the intercept: the definition, from the oracle's sums.
fn penalty(rows: &[(Vec<f64>, f64, f64)], ridge: f64, icpt: bool) -> Vec<f64> {
    let p = rows[0].0.len();
    let big_v = oracle::sum(rows.iter().map(|r| r.2));
    let mut pen = vec![0.0; p];
    for (q, pq) in pen.iter_mut().enumerate().skip(usize::from(icpt)) {
        let mean = if icpt {
            oracle::dot(rows.iter().map(|r| (r.2, r.0[q]))) / big_v
        } else {
            0.0
        };
        let spread = oracle::sum(rows.iter().map(|r| r.2 * (r.0[q] - mean).powi(2))) / big_v;
        *pq = ridge * big_v * if spread > 0.0 { spread } else { 1.0 };
    }
    pen
}

/// The penalized WLS fit of rows `(z, y, v)` with each row on the side
/// `sides` gives it (`true` above the fit, weighing `τ`), by faer's LU on
/// the sums form: `(Σ v a z z' + diag(pen)) β = Σ v a z y`.
fn wls_at(rows: &[(Vec<f64>, f64, f64)], sides: &[bool], tau: f64, pen: &[f64]) -> Vec<f64> {
    let p = rows[0].0.len();
    let (mut g, mut c) = (vec![0.0; p * p], vec![0.0; p]);
    for ((z, y, v), &up) in rows.iter().zip(sides) {
        let w = v * if up { tau } else { 1.0 - tau };
        for i in 0..p {
            for j in 0..p {
                g[i * p + j] += w * z[i] * z[j];
            }
            c[i] += w * z[i] * y;
        }
    }
    for i in 0..p {
        g[i * p + i] += pen[i];
    }
    oracle::solve(&g, &c)
}

fn sides_at(rows: &[(Vec<f64>, f64, f64)], b: &[f64]) -> Vec<bool> {
    rows.iter()
        .map(|(z, y, _)| y - oracle::dot(z.iter().copied().zip(b.iter().copied())) > 0.0)
        .collect()
}

/// The penalized expectile regression of rows `(z, y, v)` by its
/// definition: the minimiser of `Σ v a(r) r² + r V Σ s_i β_i²`
/// ([`penalty`]), the WLS fit at the sides its own residuals give
/// ([`wls_at`]), iterated from `start` until no side changes; and those
/// sides. The loss is strictly convex under a ridge, so that fixed point
/// is its one minimiser.
fn batch(
    rows: &[(Vec<f64>, f64, f64)],
    tau: f64,
    ridge: f64,
    icpt: bool,
    start: &[f64],
) -> (Vec<f64>, Vec<bool>) {
    let pen = penalty(rows, ridge, icpt);
    let mut sides = sides_at(rows, start);
    for _ in 0..200 {
        let b = wls_at(rows, &sides, tau, &pen);
        let now = sides_at(rows, &b);
        if now == sides {
            return (b, sides);
        }
        sides = now;
    }
    panic!("the batch fit's sides did not settle");
}

/// How far the fit `b` stands from the batch fit `want`, in the batch
/// fit's own sampling error: the RMS of the fitted values' gap at the
/// rows' weights, in residual scales, over `√(p / n_kish)`.
fn in_sampling_errors(rows: &[(Vec<f64>, f64, f64)], b: &[f64], want: &[f64]) -> f64 {
    let p = want.len() as f64;
    let v = oracle::sum(rows.iter().map(|r| r.2));
    let v2 = oracle::sum(rows.iter().map(|r| r.2 * r.2));
    let fitted = |z: &[f64], c: &[f64]| oracle::dot(z.iter().copied().zip(c.iter().copied()));
    let scale = (oracle::sum(
        rows.iter()
            .map(|(z, y, w)| w * (y - fitted(z, want)).powi(2)),
    ) / v)
        .sqrt();
    let gap = (oracle::sum(
        rows.iter()
            .map(|(z, _, w)| w * (fitted(z, b) - fitted(z, want)).powi(2)),
    ) / v)
        .sqrt();
    gap / scale / (p / (v * v / v2)).sqrt()
}

/// The rows as `(x̃, y, v)`, each weight decayed to the last row.
fn decayed(rows: &[(Vec<f64>, f64, f64)], lam: f64, icpt: bool) -> Vec<(Vec<f64>, f64, f64)> {
    let n = rows.len();
    rows.iter()
        .enumerate()
        .map(|(i, (x, y, w))| {
            let z = icpt.then_some(1.0).into_iter().chain(x.iter().copied());
            (z.collect(), *y, w * lam.powi((n - 1 - i) as i32))
        })
        .collect()
}

/// **One row after a refit the one pass is the batch fit.** The refit
/// fits the first rows exactly and rebuilds the sums at the sides it
/// converges to; the next row joins them on the side its residual gives.
/// The one pass's normal equations are then the penalized WLS fit's at
/// those sides, penalty and all, so the two are one fit to rounding; and
/// where the batch fit of every row puts each row on that same side, that
/// is the batch fit. Under a ridge that binds (0.3), on weighted rows
/// under decay, with and without an intercept, at a low and a high level.
/// Before PLAN 678 the one pass read the penalty from the spreads at the
/// sides' weights, and on these rows stood 0.005 to 0.74 of the batch
/// fit's sampling error from it on that row (0.17 at most beside an
/// intercept; measured 2026-12-06 with the old penalty put back), and from
/// the WLS fit at its own sides by up to 0.2 relative. Now it is that WLS
/// fit to 3e-15, the batch fit to 3e-15 where the sides agree (20 of 32),
/// and where a row near the fit trades sides in the batch fit, within
/// 0.01 of its sampling error.
#[test]
fn one_row_after_a_refit_the_one_pass_is_the_batch_fit() {
    let (k, refit, ridge, lam) = (2usize, 60u32, 0.3, 0.995);
    let (mut agree, mut cases, mut worst) = (0, 0, 0.0_f64);
    for icpt in [true, false] {
        for tau in [0.2, 0.9] {
            for seed in 0..8u64 {
                let rows = weighted(k, refit as usize + 1, seed);
                let run = |n: usize| {
                    let mut c = cfg(k, tau, ridge, icpt);
                    c.refit_rows = refit;
                    let mut m = Expectile::new(c).unwrap();
                    for (x, y, w) in &rows[..n] {
                        m.step(x, &[Some(*y)], 1.0, *w);
                    }
                    assert!(m.refit_status()[0].done, "the refit ran");
                    m.coefficients()[0].clone()
                };
                let (before, got) = (run(refit as usize), run(rows.len()));
                let held = decayed(&rows, lam, icpt);
                let rel = |a: &[f64], b: &[f64]| {
                    a.iter()
                        .zip(b)
                        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
                        / b.iter().fold(0.0_f64, |m, y| m.max(y.abs()))
                };
                // The one pass's sides: the refit's for its rows, and the
                // last row's at the fit before it, the refit's.
                let sides = sides_at(&held, &before);
                let at_sides = wls_at(&held, &sides, tau, &penalty(&held, ridge, icpt));
                let what = format!("icpt {icpt}, tau {tau}, seed {seed}");
                assert!(
                    rel(&got, &at_sides) < 1e-9,
                    "{what}: {got:?} against {at_sides:?}"
                );
                let (want, batch_sides) = batch(&held, tau, ridge, icpt, &got);
                cases += 1;
                worst = worst.max(in_sampling_errors(&held, &got, &want));
                if batch_sides == sides {
                    agree += 1;
                    assert!(rel(&got, &want) < 1e-9, "{what}: {got:?} against {want:?}");
                }
            }
        }
    }
    assert!(agree * 2 >= cases, "{agree} of {cases}");
    assert!(worst <= 0.02, "{worst}");
}

/// The moments the penalty reads are the rows' at their raw weights: each
/// feature's weighted mean and spread about it, its mean square without
/// an intercept, decayed (the oracle's sums), through a refit and the one
/// pass after it, on weighted rows.
#[test]
fn the_moments_are_the_rows_at_their_raw_weights() {
    let (k, lam) = (3usize, 0.995);
    for icpt in [true, false] {
        for refit in [0u32, 40] {
            let rows = weighted(k, 150, 5);
            let mut c = cfg(k, 0.85, 0.1, icpt);
            c.refit_rows = refit;
            let mut m = Expectile::new(c).unwrap();
            for (x, y, w) in &rows {
                m.step(x, &[Some(*y)], 1.0, *w);
            }
            let held = decayed(&rows, lam, icpt);
            let v = oracle::sum(held.iter().map(|r| r.2));
            let off = usize::from(icpt);
            let mom = &m.raw_moments[0];
            for i in 0..k {
                let q = i + off;
                let mean = oracle::dot(held.iter().map(|r| (r.2, r.0[q]))) / v;
                let about = if icpt { mean } else { 0.0 };
                let spread = oracle::sum(held.iter().map(|r| r.2 * (r.0[q] - about).powi(2))) / v;
                if icpt {
                    assert!(
                        (mom[i] - mean).abs() < 1e-12 * (1.0 + mean.abs()),
                        "mean {i}"
                    );
                }
                let got = mom[if icpt { k + i } else { i }];
                assert!(
                    (got - spread).abs() < 1e-11 * spread,
                    "icpt {icpt}, refit {refit}, feature {i}: {got} against {spread}"
                );
            }
        }
    }
}

/// At `τ = 1/2` every side weighs 1/2 and `S = W/2` to the bit, so the
/// moments at the raw weights are the side-weighted sums' own means and
/// diagonal, bit for bit, on the one pass and after an explicit refit:
/// the penalty, and every output, is the one the spreads at the sides'
/// weights gave.
#[test]
fn at_one_half_the_moments_are_the_sums_to_the_bit() {
    let k = 3usize;
    for icpt in [true, false] {
        for refit in [0u32, 40] {
            let mut c = cfg(k, 0.5, 0.2, icpt);
            c.refit_rows = refit;
            let mut m = Expectile::new(c).unwrap();
            for (i, (x, y, w)) in weighted(k, 120, 9).iter().enumerate() {
                m.step(x, &[Some(*y)], 1.0, *w);
                let (g, mom) = (&m.gram[0], &m.raw_moments[0]);
                for f in 0..k {
                    let (mean, diag) = if icpt {
                        (g[at(f + 1, 0)], g[at(f + 1, f + 1)])
                    } else {
                        (0.0, g[at(f, f)])
                    };
                    let (got_mean, got) = if icpt {
                        (mom[f], mom[k + f])
                    } else {
                        (0.0, mom[f])
                    };
                    // To the bit up to and on the refit's row (and on the
                    // one pass without one); after it `S` is the rows'
                    // sum where `W` ran on, which part in their last bits.
                    if refit == 0 || i < refit as usize {
                        assert_eq!(got_mean.to_bits(), mean.to_bits(), "row {i} mean {f}");
                        assert_eq!(got.to_bits(), diag.to_bits(), "row {i} spread {f}");
                    } else {
                        assert!((got_mean - mean).abs() <= 1e-15 * (1.0 + mean.abs()));
                        assert!((got - diag).abs() <= 1e-14 * diag, "row {i} spread {f}");
                    }
                }
            }
        }
    }
}

/// The moments are kept where the penalty reads them, and only there: at
/// a ridge of 0 and under a window the state writes none (its bytes those
/// of a state that never had them), and the byte count says so.
#[test]
fn the_moments_are_kept_under_a_ridge_alone() {
    let key = |m: &Expectile| {
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        bytes.windows(11).any(|w| w == b"raw_moments")
    };
    let run = |c: ExpectileCfg| {
        let mut m = Expectile::new(c).unwrap();
        for (x, y, w) in weighted(2, 30, 3) {
            m.step(&x, &[Some(y)], 1.0, w);
        }
        m
    };
    assert!(key(&run(cfg(2, 0.8, 1e-6, true))));
    assert!(!key(&run(cfg(2, 0.8, 0.0, true))));
    let mut w = cfg(2, 0.8, 1e-6, true);
    w.decay = Decay::Lam(1.0);
    w.window_rows = Some(10);
    assert!(!key(&run(w)));
    // Bytes: `2 n_features` a target beside an intercept, `n_features`
    // without one, at a ridge above 0 outside a window; else none.
    assert_eq!(Expectile::moments_bytes(3, 2, true, false, 1e-6), 8 * 2 * 6);
    assert_eq!(
        Expectile::moments_bytes(3, 2, false, false, 1e-6),
        8 * 2 * 3
    );
    assert_eq!(Expectile::moments_bytes(3, 2, true, false, 0.0), 0);
    assert_eq!(Expectile::moments_bytes(3, 2, true, true, 1e-6), 0);
    let c = cfg(3, 0.8, 1e-6, true);
    assert_eq!(
        c.sums_bytes(),
        Expectile::sums_bytes(3, 1, true, false) + 8 * 6
    );
}

/// A state of schema 72 keeps no raw moments: it loads with them seeded
/// from the side-weighted sums it holds, so its penalty, and its fit, at
/// the load are the ones it was saved with; a state of a later schema under
/// a ridge without them is damaged.
#[test]
fn a_state_of_72_loads_with_its_moments_seeded_from_its_sums() {
    for icpt in [true, false] {
        let mut m = Expectile::new(cfg(2, 0.8, 0.3, icpt)).unwrap();
        for (x, y, w) in weighted(2, 80, 4) {
            m.step(&x, &[Some(y)], 1.0, w);
        }
        let mut old = m.clone();
        old.raw_moments = Vec::new();
        let mut st = old.state();
        st.schema_version = 72;
        let loaded = Expectile::restore(&st).unwrap();
        let g = &m.gram[0];
        let want: Vec<f64> = if icpt {
            vec![g[at(1, 0)], g[at(2, 0)], g[at(1, 1)], g[at(2, 2)]]
        } else {
            vec![g[at(0, 0)], g[at(1, 1)]]
        };
        assert_eq!(loaded.raw_moments, vec![want], "icpt {icpt}");
        // The penalty at the load reads the sides' spreads, `C_ii` (the
        // mean squares without an intercept): the solve from the loaded
        // sums is the oracle's of `(C + r (W/S) diag(C)) β = c`.
        let mut again = loaded.clone();
        again.ensure_work();
        again.solve(0);
        let pen = 0.3 * again.w_target[0] / again.s[0];
        let (off, q) = (usize::from(icpt), 2);
        let mut a = vec![0.0; q * q];
        for i in 0..q {
            for j in 0..q {
                a[i * q + j] = g[at(i.max(j) + off, i.min(j) + off)];
            }
            a[i * q + i] *= 1.0 + pen;
        }
        let want = oracle::solve(&a, &m.cross[0][off..]);
        for (i, w) in want.iter().enumerate() {
            let got = again.beta[0][i + off];
            assert!(
                (got - w).abs() < 1e-12 * (1.0 + w.abs()),
                "icpt {icpt}: {got} against {w}"
            );
        }
        st.schema_version = crate::SCHEMA_VERSION;
        assert!(
            Expectile::restore(&st).is_err(),
            "icpt {icpt}: current without"
        );
    }
}
