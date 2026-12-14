//! The digit limit on `krls`'s solves (docs/PLAN.md task 677): the window's
//! certificate, its pivot test and the long way on both sides of each
//! threshold; the pivot floor; the reported stream (a linear kernel on
//! features near `1e10` at ridge 1) withheld with no atom lost; a tiny ridge
//! over a well-conditioned kernel matrix still served; the ALD admission's
//! rounding bound; and the decayed dictionary's solve. Matrix results come
//! from `crate::oracle` (faer's partial-pivot LU).

use super::digits::{
    self, CERTIFICATE_OFF, CERTIFIED, FLOORED, LONG_WAY, PIVOT_FLOOR, kernel_rounding,
    ridge_certifies,
};
use super::tests::{batch_kernel_ridge, lcg};
use super::*;
use crate::Reason;
use crate::oracle;
use crate::solve::digit_limit;

const U: f64 = f64::EPSILON / 2.0;

fn counter(c: &'static std::thread::LocalKey<std::cell::Cell<u64>>) -> u64 {
    c.with(std::cell::Cell::get)
}

fn window_cfg(kernel: KernelKind, k: usize, ridge: f64, rows: usize, intercept: bool) -> KrlsCfg {
    KrlsCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: intercept,
        kernel,
        gamma: None,
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge,
        max_atoms: None,
        ald_threshold: None,
        window_rows: Some(rows),
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: Some(64 << 20),
    }
}

fn ald_cfg(kernel: KernelKind, k: usize, ridge: f64, threshold: f64, decay: Decay) -> KrlsCfg {
    KrlsCfg {
        max_atoms: Some(100),
        ald_threshold: Some(threshold),
        window_rows: None,
        decay,
        emit_n_atoms: true,
        fit_intercept: false,
        ..window_cfg(kernel, k, ridge, 1, false)
    }
}

/// `n` rows of `k` features each `U(0.5, 1.5) · scale`, and `y = 2.5 Σx /
/// scale + U(-1, 1)`: the reported stream at `scale = 1e10`.
fn scaled_rows(n: usize, k: usize, scale: f64, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut s = seed;
    let xs: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..k).map(|_| (1.0 + 0.5 * lcg(&mut s)) * scale).collect())
        .collect();
    let ys = xs
        .iter()
        .map(|x| 2.5 * x.iter().sum::<f64>() / scale + lcg(&mut s))
        .collect();
    (xs, ys)
}

fn step(m: &mut Krls, x: &[f64], y: f64, w: f64) -> Step {
    m.step(x, &[Some(y)], 1.0, w)
}

/// The kernel ridge prediction at `x` from rows `lo..hi`, by the oracle.
fn oracle_at(cfg: &KrlsCfg, xs: &[Vec<f64>], ys: &[f64], ws: &[f64], x: &[f64]) -> f64 {
    let yr: Vec<Vec<f64>> = ys.iter().map(|&y| vec![y]).collect();
    batch_kernel_ridge(
        cfg.kernel_eval(),
        xs,
        &yr,
        ws,
        cfg.ridge,
        cfg.fit_intercept,
        x,
    )[0]
}

/// The certificate's threshold on `ρ` at `m` rows of a window of at most
/// `rows_max` (the module docs of `digits`): the larger of the limit's
/// `2 √m / limit(m)` and the rounding's `2.75 m β`.
fn threshold(m: usize, rows_max: usize, c_k: f64) -> f64 {
    let (o, most) = (m as f64, rows_max.max(m) as f64);
    let beta = U * (c_k + 2.0 * (o + 4.0) + 2.0 * (3.0 * o + 1.0) + 16.0 * most * most + 24.0);
    (2.0 * o.sqrt() / digit_limit(m)).max(2.75 * o * beta)
}

/// T0, the certificate, a factor of 2 either side of its threshold at 2, 16
/// and 100 rows: above it the certificate decides (its counter moves, the
/// long way's does not) and below it the long way runs; on both sides the
/// predictions and reasons are the long way's to the bit, the certificate
/// switched off.
#[test]
fn the_certificate_decides_only_where_the_long_way_agrees() {
    for rows in [2usize, 16, 100] {
        let c_k = kernel_rounding(
            window_cfg(KernelKind::Rbf, 3, 1.0, rows, false).kernel_eval(),
            3,
        );
        let thr = threshold(rows, rows, c_k);
        assert!(ridge_certifies(2.0 * thr, rows, rows, c_k), "{rows}");
        assert!(!ridge_certifies(0.5 * thr, rows, rows, c_k), "{rows}");
        let mut s = 677u64 + rows as u64;
        let n = rows + 6;
        let xs: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..3).map(|_| 2.0 * lcg(&mut s)).collect())
            .collect();
        let ys: Vec<f64> = xs.iter().map(|x| x[0].sin() + x[1] * x[2]).collect();
        for factor in [2.0, 0.5] {
            // rbf: `a = 1 + r`, so `ρ = r / (1 + r)` at unit weights.
            let rho = factor * thr;
            let ridge = rho / (1.0 - rho);
            let cfg = window_cfg(KernelKind::Rbf, 3, ridge, rows, false);
            let run = |off: bool| {
                CERTIFICATE_OFF.with(|c| c.set(off));
                let (c0, l0) = (counter(&CERTIFIED), counter(&LONG_WAY));
                let mut m = Krls::new(cfg.clone()).unwrap();
                let out: Vec<(u64, Reason)> = (0..n)
                    .map(|i| {
                        let st = step(&mut m, &xs[i], ys[i], 1.0);
                        (st.pred[0].to_bits(), st.withheld)
                    })
                    .collect();
                CERTIFICATE_OFF.with(|c| c.set(false));
                (out, counter(&CERTIFIED) - c0, counter(&LONG_WAY) - l0)
            };
            let (on, certified, long) = run(false);
            let (off, _, long_off) = run(true);
            assert_eq!(on, off, "rows {rows} factor {factor}");
            assert!(long_off > 0);
            if factor > 1.0 {
                assert!(certified > 0 && long == 0, "{rows}: {certified} {long}");
            } else {
                // The full windows' solves miss the certificate; the first
                // rows' smaller windows may meet it.
                assert!(long > 0, "{rows}: {certified} {long}");
            }
            // Inside the limit on every read after the first row.
            assert!(on[1..].iter().all(|(_, r)| *r == Reason::None), "{rows}");
        }
    }
}

/// T1, the pivot test: a pivot of `H` at the limit's reciprocal is past
/// it, the next double above is passed on to the rest of the long way, at
/// orders 1, 2, 16 and 100 and with a diagonal far from 1.
#[test]
fn a_pivot_at_the_limits_reciprocal_is_past_it() {
    for m in [1usize, 2, 16, 100] {
        for scale in [1.0, 1e20, 3e-7] {
            let recip = 1.0 / digit_limit(m);
            let a = vec![scale; m];
            let at = (recip * scale).sqrt();
            let mut l = vec![0.0; m * (m + 1) / 2];
            for j in 0..m {
                l[j * (j + 1) / 2 + j] = scale.sqrt();
            }
            let last = (m - 1) * m / 2 + m - 1;
            l[last] = at;
            assert!(digits::pivot_past(&l, &a), "{m} {scale}");
            l[last] = at.next_up();
            assert!(!digits::pivot_past(&l, &a), "{m} {scale}");
            // A NaN diagonal is past.
            let mut nan = a.clone();
            nan[0] = f64::NAN;
            assert!(digits::pivot_past(&l, &nan));
        }
    }
}

/// The limit itself, on a window whose `H` has a closed-form inverse: `m`
/// equal rows of a linear kernel, `x = c`, give `H = (1 1ᵀ + ρ I)/(1 + ρ)`,
/// `ρ = r / c²`, and `‖H⁻¹‖₁ = (1 + ρ)/ρ · (1 + (m − 2)/(m + ρ))`. Ridges that
/// put it at half the limit and at twice it: served (and the oracle's
/// number), withheld (`ill_conditioned`).
#[test]
fn the_window_is_withheld_past_the_limit_and_served_inside_it() {
    for m in [4usize, 16] {
        let c = 1e3f64;
        let limit = digit_limit(m);
        let norm = |rho: f64| (1.0 + rho) / rho * (1.0 + (m as f64 - 2.0) / (m as f64 + rho));
        // Solve `norm(ρ) = target` by bisection on a log scale.
        let rho_at = |target: f64| {
            let (mut lo, mut hi) = (1e-30f64, 1.0f64);
            for _ in 0..200 {
                let mid = (lo * hi).sqrt();
                if norm(mid) > target {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            hi
        };
        for (target, served) in [(0.5 * limit, true), (2.0 * limit, false)] {
            let ridge = rho_at(target) * c * c;
            let cfg = window_cfg(KernelKind::Linear, 1, ridge, m, false);
            let mut model = Krls::new(cfg.clone()).unwrap();
            let mut s = 99u64;
            let ys: Vec<f64> = (0..=m).map(|_| lcg(&mut s)).collect();
            for &y in &ys[..m] {
                step(&mut model, &[c], y, 1.0);
            }
            let st = step(&mut model, &[c], ys[m], 1.0);
            if served {
                assert_eq!(st.withheld, Reason::None, "m {m}");
                let rows = vec![vec![c]; m];
                let want = oracle_at(&cfg, &rows, &ys[..m], &vec![1.0; m], &[c]);
                // Both sides carry `u ‖H⁻¹‖₁` of the residual, about `1/(3m)`
                // here at worst; the mean of `y` is the fit's scale.
                assert!(
                    (st.pred[0] - want).abs() < 0.05,
                    "m {m}: {} {want}",
                    st.pred[0]
                );
            } else {
                assert!(st.pred[0].is_nan(), "m {m}");
                assert_eq!(st.withheld, Reason::IllConditioned, "m {m}");
            }
        }
    }
}

/// The floor: a pivot one double above `4ε a` is stored as computed, its
/// row untouched; one at or below it as `max(r/w, 4ε a)`, its row scaled
/// where its squared norm and the floored pivot would exceed `a`, so that
/// they sum to `a`, and left alone where they do not.
#[test]
fn the_floor_keeps_a_pivot_above_it_and_floors_one_at_it() {
    for (reg, a) in [(1.0f64, 1e20f64 + 1.0), (1e-30, 3.0), (2.5, 7.0)] {
        let floor = PIVOT_FLOOR * a;
        let f = reg.max(floor);
        let z0 = [0.6 * a.sqrt(), 0.8 * a.sqrt()];
        let zz: f64 = z0.iter().map(|v| v * v).sum();
        let mut z = z0;
        assert_eq!(
            digits::floored_pivot(floor.next_up(), reg, a, zz, &mut z),
            floor.next_up()
        );
        assert_eq!(z, z0);
        for s in [floor, 0.0, -1e9] {
            let mut z = z0;
            assert_eq!(digits::floored_pivot(s, reg, a, zz, &mut z), f);
            let held: f64 = z.iter().map(|v| v * v).sum::<f64>() + f;
            assert!((held - a).abs() <= 4.0 * f64::EPSILON * a, "{held} {a}");
            // A row far past its diagonal, as noise makes one.
            let mut z = [1e6 * a.sqrt(), -3e5 * a.sqrt()];
            let zz: f64 = z.iter().map(|v| v * v).sum();
            digits::floored_pivot(s, reg, a, zz, &mut z);
            let held: f64 = z.iter().map(|v| v * v).sum::<f64>() + f;
            assert!((held - a).abs() <= 4.0 * f64::EPSILON * a, "{held} {a}");
            // A row whose norm leaves room for the floor is kept.
            let mut z = [0.1 * a.sqrt(), 0.0];
            digits::floored_pivot(s, reg, a, 0.01 * a, &mut z);
            assert_eq!(z, [0.1 * a.sqrt(), 0.0]);
        }
    }
}

/// The reported stream: a linear kernel on 1 and 3 features near `1e10` at
/// ridge 1 and 1e4, windows of 2, 3, 8 and 16 rows, unit and unequal
/// weights. Every row is kept (`n_atoms` is `min(i, rows)` on every row,
/// where 2.1.0 lost rows), pivots are floored, and every read of a window
/// holding more rows than the kernel's rank is withheld as
/// `ill_conditioned`, the same across a save and load at every row, which
/// finds a floored pivot by its stored bits.
#[test]
fn the_reported_stream_keeps_every_row_and_is_withheld() {
    for k in [1usize, 3] {
        for ridge in [1.0, 1e4] {
            for rows in [2usize, 3, 8, 16] {
                for unequal in [false, true] {
                    let (xs, ys) = scaled_rows(60, k, 1e10, 643 + k as u64);
                    let mut s = 5u64;
                    let ws: Vec<f64> = (0..60)
                        .map(|_| if unequal { 1.5 + lcg(&mut s) } else { 1.0 })
                        .collect();
                    let cfg = window_cfg(KernelKind::Linear, k, ridge, rows, false);
                    let mut m = Krls::new(cfg).unwrap();
                    let floored = counter(&FLOORED);
                    for i in 0..60 {
                        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                        let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
                        let mut back = Krls::restore(&decoded).unwrap();
                        let st = step(&mut m, &xs[i], ys[i], ws[i]);
                        let sb = step(&mut back, &xs[i], ys[i], ws[i]);
                        assert_eq!(
                            st.extra,
                            Some(Extra::Krls {
                                n_atoms: i.min(rows) as f64
                            }),
                            "k {k} r {ridge} rows {rows} row {i}"
                        );
                        assert_eq!(st.withheld, sb.withheld);
                        assert_eq!(st.pred[0].to_bits(), sb.pred[0].to_bits());
                        // More rows than the kernel's rank, `k`: dependent
                        // to the rounding of `1e20` against the ridge.
                        if i.min(rows) > k {
                            assert!(st.pred[0].is_nan(), "k {k} r {ridge} rows {rows} row {i}");
                            assert_eq!(st.withheld, Reason::IllConditioned);
                        }
                    }
                    if rows > k {
                        assert!(counter(&FLOORED) > floored, "k {k} r {ridge} rows {rows}");
                    }
                }
            }
        }
    }
}

/// Recovery: 60 rows at scale `1e10`, then rows at scale 1. The window is
/// served again once its rows allow, and every row it serves is the
/// oracle's solve of that window's rows; once no large row is held every
/// row is served.
#[test]
fn a_window_whose_large_rows_leave_is_served_again() {
    for rows in [4usize, 16] {
        let (mut xs, mut ys) = scaled_rows(60, 1, 1e10, 1);
        let (xt, yt) = scaled_rows(80, 1, 1.0, 2);
        xs.extend(xt);
        ys.extend(yt);
        let cfg = window_cfg(KernelKind::Linear, 1, 1.0, rows, false);
        let mut m = Krls::new(cfg.clone()).unwrap();
        let mut served = 0;
        for i in 0..xs.len() {
            let st = step(&mut m, &xs[i], ys[i], 1.0);
            let lo = i.saturating_sub(rows);
            if st.withheld == Reason::None && i > 0 {
                served += 1;
                let want = oracle_at(&cfg, &xs[lo..i], &ys[lo..i], &vec![1.0; i - lo], &xs[i]);
                assert!(
                    (st.pred[0] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "rows {rows} row {i}: {} {want}",
                    st.pred[0]
                );
            } else if i > 0 {
                assert_eq!(st.withheld, Reason::IllConditioned);
                assert!(
                    lo < 60,
                    "rows {rows} row {i}: no large row held, but withheld"
                );
            }
        }
        assert!(served >= 80 - rows, "{served}");
        // The certificate decides as the long way does here too, where the
        // factor carries pushes made while large rows were held.
        let run = |off: bool| {
            CERTIFICATE_OFF.with(|c| c.set(off));
            let mut m = Krls::new(cfg.clone()).unwrap();
            let out: Vec<(u64, Reason)> = (0..xs.len())
                .map(|i| {
                    let st = step(&mut m, &xs[i], ys[i], 1.0);
                    (st.pred[0].to_bits(), st.withheld)
                })
                .collect();
            CERTIFICATE_OFF.with(|c| c.set(false));
            out
        };
        let certified = counter(&CERTIFIED);
        assert_eq!(run(false), run(true), "rows {rows}");
        assert!(counter(&CERTIFIED) > certified);
    }
}

/// No false refusal: a ridge far below the kernel's rounding over a kernel
/// matrix that is well conditioned is served, unfloored, and is the
/// oracle's. A linear kernel on five features near `1e10`, four rows,
/// ridge 1 (ridge over diagonal `1e-20`); a Laplacian kernel on 16 rows at
/// ridge `1e-18`.
#[test]
fn a_tiny_ridge_over_a_well_conditioned_kernel_matrix_is_served() {
    let cases = [
        (KernelKind::Linear, 5usize, 1.0, 4usize, 1e10),
        (KernelKind::Laplacian, 2, 1e-18, 16, 1.0),
    ];
    for (kernel, k, ridge, rows, scale) in cases {
        let (xs, ys) = scaled_rows(40, k, scale, 7);
        let xs: Vec<Vec<f64>> = if kernel == KernelKind::Laplacian {
            // Rows a unit apart, so the kernel matrix is well conditioned.
            xs.iter()
                .enumerate()
                .map(|(i, x)| x.iter().map(|v| v + 3.0 * i as f64).collect())
                .collect()
        } else {
            xs
        };
        let cfg = window_cfg(kernel, k, ridge, rows, false);
        let mut m = Krls::new(cfg.clone()).unwrap();
        let floored = counter(&FLOORED);
        for i in 0..xs.len() {
            let st = step(&mut m, &xs[i], ys[i], 1.0);
            if i == 0 {
                continue;
            }
            assert_eq!(st.withheld, Reason::None, "{kernel:?} row {i}");
            let lo = i.saturating_sub(rows);
            let want = oracle_at(&cfg, &xs[lo..i], &ys[lo..i], &vec![1.0; i - lo], &xs[i]);
            assert!(
                (st.pred[0] - want).abs() <= 1e-8 * (1.0 + want.abs()),
                "{kernel:?} row {i}: {} {want}",
                st.pred[0]
            );
        }
        assert_eq!(counter(&FLOORED), floored, "{kernel:?}");
    }
}

/// Invariance inside the withheld stretch: under `window_size`, with rows
/// that expire, a row of weight 0 and an intercept, a model saved and
/// loaded at every row predicts and names its reasons as the one that ran
/// on; and the reasons are `ill_conditioned` wherever a prediction is null
/// with rows held.
#[test]
fn the_verdict_is_a_function_of_the_rows_held() {
    for intercept in [false, true] {
        let mut cfg = window_cfg(KernelKind::Linear, 1, 1.0, 1, intercept);
        cfg.window_rows = None;
        cfg.window_clock = Some(6.5);
        let (mut xs, mut ys) = scaled_rows(30, 1, 1e10, 11);
        let (xt, yt) = scaled_rows(30, 1, 1.0, 12);
        xs.extend(xt);
        ys.extend(yt);
        let mut a = Krls::new(cfg.clone()).unwrap();
        let mut withheld = 0;
        for i in 0..xs.len() {
            let w = if i == 17 { 0.0 } else { 1.0 };
            let bytes = rmp_serde::to_vec_named(&a.state()).unwrap();
            let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
            let mut b = Krls::restore(&decoded).unwrap();
            for m in [&mut a, &mut b] {
                m.stamp_next(Stamp::from(i as f64));
            }
            let sa = a.step(&xs[i], &[Some(ys[i])], 1.0, w);
            let sb = b.step(&xs[i], &[Some(ys[i])], 1.0, w);
            assert_eq!(sa.pred[0].to_bits(), sb.pred[0].to_bits(), "row {i}");
            assert_eq!(sa.withheld, sb.withheld, "row {i}");
            if sa.withheld == Reason::IllConditioned {
                withheld += 1;
            }
        }
        assert!(withheld > 20, "{withheld}");
    }
}

/// The ALD admission's rounding bound, either side: a dictionary of atoms
/// `(1, 0)` and `(1, 1e-5)` (a weak second pivot) and the row `(0, 1)`,
/// whose coefficients on the atoms are `±1e5`: a residual twice the bound
/// is admitted, half of it is not, though both pass the threshold.
#[test]
fn an_ald_residual_must_stand_above_its_rounding() {
    let cfg = ald_cfg(
        KernelKind::Linear,
        2,
        1.0,
        0.0,
        Decay::Halflife(f64::INFINITY),
    );
    let kern = cfg.kernel_eval();
    let mut a = ald::AldState::new(&cfg);
    a.atoms = vec![1.0, 0.0, 1.0, 1e-5];
    a.l_d = vec![1.0, 1.0, 1e-5];
    let z = vec![0.0, 1.0];
    let knn = 1.0;
    let coef = 1e5f64;
    let lam = 1.0 + coef + coef * (1.0f64 + 1e-10).sqrt();
    let bound = 64.0 * f64::EPSILON * lam * lam;
    let mut tmp = Vec::new();
    assert!(a.clears_rounding(kern, 2, knn, 2.0 * bound, &z, &mut tmp));
    assert!(!a.clears_rounding(kern, 2, knn, 0.5 * bound, &z, &mut tmp));
    assert!(0.5 * bound > ALD_PIVOT_FLOOR * knn);
}

/// The planted pair: a linear kernel in two features whose second atom has a
/// relative pivot of `1e-10` holds two atoms, the space's rank, where 2.1.0
/// admitted a third of rounding; a degree-3 polynomial in three features at
/// threshold 0 never holds more atoms than its rank, 20.
#[test]
fn the_dictionary_never_exceeds_the_kernels_rank() {
    let mut s = 31u64;
    let cfg = ald_cfg(
        KernelKind::Linear,
        2,
        1.0,
        1e-11,
        Decay::Halflife(f64::INFINITY),
    );
    let mut m = Krls::new(cfg).unwrap();
    let mut rows = vec![vec![1.0, 0.0], vec![1.0, 1e-5]];
    rows.extend((0..400).map(|_| vec![2.0 * lcg(&mut s), 2.0 * lcg(&mut s)]));
    for x in &rows {
        step(&mut m, x, x[0] - x[1], 1.0);
    }
    assert_eq!(m.n_atoms(), 2);
    for seed in [1u64, 2, 3] {
        let mut s = seed;
        let cfg = KrlsCfg {
            degree: Some(3),
            gamma: Some(0.5),
            coef0: Some(1.0),
            ..ald_cfg(
                KernelKind::Poly,
                3,
                1.0,
                0.0,
                Decay::Halflife(f64::INFINITY),
            )
        };
        let mut m = Krls::new(cfg).unwrap();
        for _ in 0..400 {
            let x = [2.0 * lcg(&mut s), 2.0 * lcg(&mut s), 2.0 * lcg(&mut s)];
            step(&mut m, &x, x[0] * x[1] - x[2], 1.0);
            assert!(m.n_atoms() <= 20, "seed {seed}: {}", m.n_atoms());
        }
        assert_eq!(m.n_atoms(), 20, "seed {seed}");
    }
}

/// The decayed dictionary's solve, judged by the same limit: a linear
/// kernel on two features near `1e10`, half-life 2 rows, the second
/// direction absent for `gap` rows. At a gap of 60 the first row back is
/// served and is the weighted exact fit's (the oracle's primal solve); at
/// 100 to 140 it is withheld as `ill_conditioned`, where 2.1.0 served
/// numbers off by up to 13 or, at 140, withheld for `not_identified`.
#[test]
fn the_decayed_solve_is_withheld_past_the_limit() {
    for (gap, served) in [
        (60usize, true),
        (100, false),
        (110, false),
        (125, false),
        (140, false),
    ] {
        let mut s = 4u64;
        let n = gap + 12;
        let scale = 1e10;
        let mut xs = vec![[0.0f64; 2]; n];
        for (i, x) in xs.iter_mut().enumerate() {
            x[0] = (1.0 + 0.5 * lcg(&mut s)) * scale;
            if i < 6 || i >= gap + 6 {
                x[1] = (1.0 + 0.5 * lcg(&mut s)) * scale;
            }
        }
        let ys: Vec<f64> = xs
            .iter()
            .map(|x| (x[0] + 2.0 * x[1]) / scale + 0.1 * lcg(&mut s))
            .collect();
        let cfg = ald_cfg(KernelKind::Linear, 2, 1.0, 1e-3, Decay::Halflife(2.0));
        let lam = cfg.decay.factor(1.0);
        let mut m = Krls::new(cfg).unwrap();
        for i in 0..gap + 6 {
            step(&mut m, &xs[i], ys[i], 1.0);
        }
        let i = gap + 6;
        let st = step(&mut m, &xs[i], ys[i], 1.0);
        if served {
            assert_eq!(st.withheld, Reason::None, "gap {gap}");
            // The primal weighted ridge on the rows before, by the oracle.
            let mut a = [0.0f64; 4];
            let mut b = [0.0f64; 2];
            for (j, (x, y)) in xs[..i].iter().zip(&ys[..i]).enumerate() {
                let w = lam.powi((i - 1 - j) as i32);
                for p in 0..2 {
                    b[p] += w * x[p] * y;
                    for q in 0..2 {
                        a[2 * p + q] += w * x[p] * x[q];
                    }
                }
            }
            a[0] += 1.0;
            a[3] += 1.0;
            let beta = oracle::solve(&a, &b);
            let want = beta[0] * xs[i][0] + beta[1] * xs[i][1];
            assert!(
                (st.pred[0] - want).abs() < 1e-4,
                "gap {gap}: {} {want}",
                st.pred[0]
            );
        } else {
            assert!(st.pred[0].is_nan(), "gap {gap}: {}", st.pred[0]);
            assert_eq!(st.withheld, Reason::IllConditioned, "gap {gap}");
        }
    }
}

/// The ALD rounding bound, `max(64, m + 8) ε λ²` with `λ = √k(x, x) +
/// Σ |a_j| √k(d_j, d_j)`, `a = L_D⁻ᵀ z`: 60 atoms `s_j e_j` of a linear
/// kernel on 60 features (`s_j` of 1/2, 1 and 2, so the atoms' norms and the
/// factor differ), a `z` of dyadic numbers, so `λ` is exact. A residual a
/// hair over the bound is admitted and a hair under is not, and one at the
/// bound exactly is not (`>`); 60 atoms put `m + 8` above 64, where the sum
/// and the product with 8 part from the floor.
#[test]
fn the_ald_bound_is_its_formula_at_sixty_atoms() {
    let k = 60usize;
    let cfg = ald_cfg(
        KernelKind::Linear,
        k,
        1.0,
        0.0,
        Decay::Halflife(f64::INFINITY),
    );
    let kern = cfg.kernel_eval();
    let s = |j: usize| [0.5, 1.0, 2.0][j % 3];
    let mut a = ald::AldState::new(&cfg);
    a.atoms = vec![0.0; k * k];
    a.l_d = vec![0.0; k * (k + 1) / 2];
    for j in 0..k {
        a.atoms[j * k + j] = s(j);
        a.l_d[j * (j + 1) / 2 + j] = s(j);
    }
    let z: Vec<f64> = (0..k).map(|j| (j % 5 + 1) as f64 / 4.0).collect();
    let knn = 1.0f64;
    let lam = knn.sqrt() + z.iter().sum::<f64>();
    let mut tmp = Vec::new();
    for m in [k, 4] {
        let (atoms_m, z_m) = (&z[..m], z[..m].iter().sum::<f64>());
        let mut part = ald::AldState::new(&cfg);
        part.atoms = a.atoms[..m * k].to_vec();
        part.l_d = (0..m)
            .flat_map(|i| (0..=i).map(move |j| if i == j { s(i) } else { 0.0 }))
            .collect();
        let lam = if m == k { lam } else { knn.sqrt() + z_m };
        let bound = (m as f64 + 8.0).max(64.0) * f64::EPSILON * lam * lam;
        assert!(part.clears_rounding(kern, k, knn, bound * (1.0 + 1e-9), atoms_m, &mut tmp));
        assert!(!part.clears_rounding(kern, k, knn, bound * (1.0 - 1e-9), atoms_m, &mut tmp));
        assert!(!part.clears_rounding(kern, k, knn, bound, atoms_m, &mut tmp));
    }
}

/// The residual is compared with the threshold's share of `k(x, x)`, `delta
/// > thresh · knn`: atoms `(1, 0)` at threshold 1/2. The row `(0.5, 0.5)` has
/// `delta = 1/4 = thresh · knn` exactly, every number a power of two, and
/// is not admitted; `(0.3, 0.6)` has `delta = 0.36` over `0.5 · 0.45` (and
/// under `0.5 / 0.45`), and is.
#[test]
fn an_ald_row_is_admitted_only_over_its_thresholds_share() {
    let run = |x: [f64; 2]| {
        let cfg = ald_cfg(
            KernelKind::Linear,
            2,
            1.0,
            0.5,
            Decay::Halflife(f64::INFINITY),
        );
        let mut m = Krls::new(cfg).unwrap();
        step(&mut m, &[1.0, 0.0], 0.0, 1.0);
        assert_eq!(m.n_atoms(), 1);
        step(&mut m, &x, 1.0, 1.0);
        m.n_atoms()
    };
    assert_eq!(run([0.5, 0.5]), 1);
    assert_eq!(run([0.3, 0.6]), 2);
    // Just either side of the tie.
    assert_eq!(run([0.5, 0.5f64.next_up()]), 2);
    assert_eq!(run([0.5, 0.5f64.next_down()]), 1);
}

/// The decayed dictionary's solve reads the system's diagonal `S_ii + r`
/// from the packed `S`, not from a neighbour: `S = [[1e30, 0.9e15], [0.9e15,
/// 1]]` at ridge 1 is well conditioned once equilibrated (the second pivot
/// 1.19 of 2), and is served; read at the wrong entry, the second diagonal
/// would be `0.9e15` and its pivot past the limit.
#[test]
fn the_decayed_solve_reads_the_diagonal_of_the_packed_gram() {
    let cfg = ald_cfg(KernelKind::Linear, 2, 1.0, 0.5, Decay::Halflife(2.0));
    let mut a = ald::AldState::new(&cfg);
    a.atoms = vec![1.0, 0.0, 0.0, 1.0];
    a.l_d = vec![1.0, 0.0, 1.0];
    a.mat = vec![1e30, 0.9e15, 1.0];
    a.rhs = vec![0.0; 2];
    let (mut chol, mut tmp) = (Vec::new(), Vec::new());
    a.solve(&cfg, &mut chol, &mut tmp);
    assert!(!a.unsolved && !a.ill);
    assert_eq!(a.theta, vec![0.0; 2]);
    // And the diagonal is the Gram's entry plus the ridge, not their product:
    // `S = 2e15` at ridge `2e15` is a system of two well-conditioned
    // numbers, `4e15`, which a product `4e30` would put past the limit.
    let cfg = KrlsCfg {
        n_features: 1,
        ridge: 2e15,
        ..ald_cfg(KernelKind::Linear, 1, 2e15, 0.5, Decay::Halflife(2.0))
    };
    let mut a = ald::AldState::new(&cfg);
    a.atoms = vec![1.0];
    a.l_d = vec![1.0];
    a.mat = vec![2e15];
    a.rhs = vec![1.0];
    a.solve(&cfg, &mut Vec::new(), &mut Vec::new());
    assert!(!a.unsolved && !a.ill);
    assert!((a.theta[0] - 1.0 / 4e15).abs() <= 1e-12 / 4e15);
    // Nor their difference: `S = 1` at ridge 2 has a diagonal of 3, where
    // `S - r` would be -1, which no pivot is above.
    let cfg = KrlsCfg { ridge: 2.0, ..cfg };
    a.mat = vec![1.0];
    a.solve(&cfg, &mut Vec::new(), &mut Vec::new());
    assert!(!a.unsolved && !a.ill);
    assert!((a.theta[0] - 1.0 / 3.0).abs() <= 1e-15);
}

/// A system that does not factor is `ill_conditioned` only where it is
/// finite: a finite Gram and ridge whose sum is not positive definite is;
/// one holding an infinity, or under an infinite ridge, is not (an overflow,
/// not a condition).
#[test]
fn a_system_that_does_not_factor_is_ill_only_where_it_is_finite() {
    let cfg = ald_cfg(KernelKind::Linear, 1, 0.1, 0.5, Decay::Halflife(2.0));
    let solve = |mat: f64, ridge: f64| {
        let cfg = KrlsCfg {
            ridge,
            ..cfg.clone()
        };
        let mut a = ald::AldState::new(&cfg);
        a.atoms = vec![1.0];
        a.l_d = vec![1.0];
        a.mat = vec![mat];
        a.rhs = vec![0.0];
        a.solve(&cfg, &mut Vec::new(), &mut Vec::new());
        (a.unsolved, a.ill)
    };
    assert_eq!(solve(-5.0, 0.1), (true, true));
    assert_eq!(solve(f64::INFINITY, 0.1), (true, false));
    assert_eq!(solve(1.0, f64::INFINITY), (true, false));
    assert_eq!(solve(1.0, 0.1), (false, false));
}

/// A row learned late (PLAN 670) sits behind rows younger than it in the
/// window, and leaves by its own time, from the middle of the factor
/// (`WindowState::drop_at`): every read of a row in order is the oracle's
/// kernel ridge over the rows learned before it and under the window's
/// width old at it, whatever order they came in.
#[test]
fn a_late_row_leaves_the_window_by_its_own_time() {
    let cfg = KrlsCfg {
        window_rows: None,
        window_clock: Some(5.0),
        ..window_cfg(KernelKind::Rbf, 2, 0.5, 1, true)
    };
    let mut m = Krls::new(cfg.clone()).unwrap();
    let mut s = 670u64;
    let n = 24usize;
    let xs: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..2).map(|_| 2.0 * lcg(&mut s)).collect())
        .collect();
    let ys: Vec<f64> = xs.iter().map(|x| x[0].sin() + x[1]).collect();
    // Rows 6, 7 and 15 come three rows late.
    let order: Vec<usize> = vec![
        0, 1, 2, 3, 4, 5, 8, 9, 6, 10, 7, 11, 12, 13, 14, 16, 17, 18, 15, 19, 20, 21, 22, 23,
    ];
    let (mut newest, mut learned) = (0usize, Vec::new());
    let mut checked = 0;
    for &i in &order {
        m.stamp_next(crate::Stamp::from(i as f64));
        let d = i.saturating_sub(newest) as f64;
        let got = m.step(&xs[i], &[Some(ys[i])], d, 1.0);
        if i >= newest {
            let inside: Vec<usize> = learned
                .iter()
                .copied()
                .filter(|&j: &usize| (i - j) < 5)
                .collect();
            if inside.len() >= 2 {
                let sx: Vec<Vec<f64>> = inside.iter().map(|&j| xs[j].clone()).collect();
                let sy: Vec<f64> = inside.iter().map(|&j| ys[j]).collect();
                let want = oracle_at(&cfg, &sx, &sy, &vec![1.0; sx.len()], &xs[i]);
                let near = (got.pred[0] - want).abs() <= 1e-9 * (1.0 + want.abs());
                assert!(near, "row {i}: {} against {want}", got.pred[0]);
                assert_eq!(got.n_eff, inside.len() as f64, "row {i}");
                checked += 1;
            }
            newest = i;
        }
        learned.push(i);
    }
    assert!(checked > 12, "{checked}");
}
