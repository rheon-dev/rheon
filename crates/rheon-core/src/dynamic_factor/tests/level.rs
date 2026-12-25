//! The M-step on its own: the sums against two passes over the rows, the
//! regression against faer's LU, the origin's shift, the variance's equation
//! and the conditions on each, one test on each side.

use super::*;
use em::{Stats, tri};

/// One row a [`Stats`] is fed: its weight, its decay, its series and the
/// moments of the state.
#[derive(Clone)]
struct Fed {
    w: f64,
    lam: f64,
    y: Vec<f64>,
    a: Vec<f64>,
    p: Vec<f64>,
}

/// `rows` rows of an AR(1) state with a level, a covariance `B Bᵀ + 0.2 I`,
/// series that follow the first block, a fifth of the values null, weights
/// over a decade and every ninth row of weight 0.
fn feed(s: &Shape, rows: usize, lam: f64, seed: u64) -> Vec<Fed> {
    let mut d = Draws(seed);
    let m = s.m;
    let mut a = vec![0.0; m];
    let load: Vec<f64> = (0..s.n * s.r).map(|_| d.next()).collect();
    (0..rows)
        .map(|t| {
            a = (0..m)
                .map(|j| 0.9 * a[j] + 0.3 * (j % s.r) as f64 + 0.1 + d.next())
                .collect();
            let b: Vec<f64> = (0..m * m).map(|_| 0.3 * d.next()).collect();
            let mut p = mm(&b, &tr_of(&b, m, m), m, m, m);
            (0..m).for_each(|j| p[j * m + j] += 0.2);
            let y = (0..s.n)
                .map(|i| {
                    let v = 3.0
                        + i as f64
                        + (0..s.r).map(|j| load[i * s.r + j] * a[j]).sum::<f64>()
                        + d.next();
                    if d.next() < -0.85 { f64::NAN } else { v }
                })
                .collect();
            Fed {
                w: if t % 9 == 4 {
                    0.0
                } else {
                    (0.8 * d.next()).exp()
                },
                lam,
                y,
                a: a.clone(),
                p,
            }
        })
        .collect()
}

/// Parameters for the residuals the sums are fed: any will do.
fn some_fit(s: &Shape, seed: u64) -> Params {
    given(s.n, s.r, s.p, s.intercept, seed).fit(s.n)
}

/// The sums after `rows`, as the model feeds them.
fn fold(s: &Shape, rows: &[Fed], prm: &Params) -> Stats {
    let mut st = Stats::new(s);
    for row in rows {
        st.decay(row.lam);
        if row.w > 0.0 {
            st.add(s, row.w, &row.y, &row.a, &row.p, prm);
        }
    }
    st
}

/// Each row's weight as the last row reads it.
fn omegas(rows: &[Fed]) -> Vec<f64> {
    let mut carry = 1.0;
    let mut out: Vec<f64> = rows
        .iter()
        .rev()
        .map(|r| {
            let om = r.w * carry;
            carry *= r.lam;
            om
        })
        .collect();
    out.reverse();
    out
}

/// Series `i`'s sums by two passes over its rows, each exactly rounded:
/// `V, ȳ, f̄, C, M, G` (full, `r x r`, with `Σ ω P_ff`).
#[allow(clippy::type_complexity)]
fn two_pass(
    s: &Shape,
    rows: &[Fed],
    om: &[f64],
    i: usize,
) -> (f64, f64, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let on: Vec<(&Fed, f64)> = rows
        .iter()
        .zip(om)
        .filter(|(r, w)| !r.y[i].is_nan() && **w > 0.0)
        .map(|(r, w)| (r, *w))
        .collect();
    let v = oracle::sum(on.iter().map(|x| x.1));
    let mean = |of: &dyn Fn(&Fed) -> f64| {
        if s.intercept {
            oracle::dot(on.iter().map(|(r, w)| (*w, of(r)))) / v
        } else {
            0.0
        }
    };
    let yb = mean(&|r| r.y[i]);
    let fb: Vec<f64> = (0..s.r).map(|j| mean(&|r| r.a[j])).collect();
    let c = (0..s.r)
        .map(|j| oracle::dot3(on.iter().map(|(r, w)| (*w, r.y[i] - yb, r.a[j] - fb[j]))))
        .collect();
    let myy = oracle::dot3(on.iter().map(|(r, w)| (*w, r.y[i] - yb, r.y[i] - yb)));
    let mut g = vec![0.0; s.r * s.r];
    for j in 0..s.r {
        for l in 0..s.r {
            g[j * s.r + l] =
                oracle::dot3(on.iter().map(|(r, w)| (*w, r.a[j] - fb[j], r.a[l] - fb[l])))
                    + oracle::dot(on.iter().map(|(r, w)| (*w, r.p[j * s.m + l])));
        }
    }
    (v, yb, fb, c, myy, g)
}

fn near(got: &[f64], want: &[f64], tol: f64, scale: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * (scale + w.abs()),
            "{what}: {g} against {w}"
        );
    }
}

fn full(s: &Shape, st: &Stats, i: usize) -> Vec<f64> {
    let g = &st.gff[i * tri(s.r)..(i + 1) * tri(s.r)];
    (0..s.r * s.r)
        .map(|jl| {
            let (j, l) = (jl / s.r, jl % s.r);
            g[tri(j.max(l)) + j.min(l)]
        })
        .collect()
}

const SHAPES: [(usize, usize, usize, bool); 6] = [
    (4, 1, 1, true),
    (5, 2, 2, true),
    (6, 3, 1, true),
    (7, 5, 1, true),
    (8, 6, 1, true),
    (5, 2, 1, false),
];

#[test]
fn the_sums_are_the_two_pass_sums() {
    for (n, r, p, icpt) in SHAPES {
        let s = Shape::new(n, r, p, icpt);
        let rows = feed(&s, 260, 0.99, 31);
        let prm = some_fit(&s, 5);
        let st = fold(&s, &rows, &prm);
        let om = omegas(&rows);
        for i in 0..n {
            let (v, yb, fb, c, myy, g) = two_pass(&s, &rows, &om, i);
            near(&[st.vi[i]], &[v], 1e-12, 0.0, "V");
            near(&[st.ybar[i]], &[yb], 1e-12, 0.0, "the series' mean");
            near(
                &st.fbar[i * r..(i + 1) * r],
                &fb,
                1e-12,
                1.0,
                "the factors' mean",
            );
            near(&st.cyf[i * r..(i + 1) * r], &c, 1e-12, v, "C");
            near(&[st.myy[i]], &[myy], 1e-12, 0.0, "M");
            near(&full(&s, &st, i), &g, 1e-12, v, "G");
            if !icpt {
                assert_eq!(st.ybar[i], 0.0);
                assert!(st.fbar[i * r..(i + 1) * r].iter().all(|v| *v == 0.0));
            }
        }
        if !icpt {
            continue;
        }
        // A level of 1e9 on every series is in no sum about the means.
        let mut high = rows.clone();
        high.iter_mut()
            .for_each(|row| row.y.iter_mut().for_each(|v| *v += 1e9));
        let up = fold(&s, &high, &prm);
        near(&up.cyf, &st.cyf, 1e-6, 1.0, "C at 1e9");
        near(&up.myy, &st.myy, 1e-6, 0.0, "M at 1e9");
        assert_eq!(up.gff, st.gff, "G reads no series");
    }
}

#[test]
fn a_decay_scales_the_sums_and_leaves_the_means() {
    let s = Shape::new(4, 2, 1, true);
    let st = fold(&s, &feed(&s, 40, 1.0, 3), &some_fit(&s, 2));
    let mut half = st.clone();
    half.decay(0.5);
    for (h, w) in [
        (&half.aa, &st.aa),
        (&half.vi, &st.vi),
        (&half.cyf, &st.cyf),
        (&half.myy, &st.myy),
        (&half.gff, &st.gff),
        (&half.rss, &st.rss),
        (&half.lev, &st.lev),
    ] {
        assert!(h.iter().zip(w).all(|(h, w)| *h == 0.5 * w));
    }
    assert_eq!((&half.ybar, &half.fbar), (&st.ybar, &st.fbar));
}

#[test]
fn the_m_step_is_the_weighted_regression_on_a_constant_and_the_factors() {
    for (n, r, p, icpt) in SHAPES {
        let s = Shape::new(n, r, p, icpt);
        let rows = feed(&s, 300, 0.995, 41);
        let om = omegas(&rows);
        let prm = some_fit(&s, 6);
        let st = fold(&s, &rows, &prm);
        let mut w = em::Work::default();
        assert!(st.transition(&s, &mut w));
        st.series(&s, &prm, &mut w);
        // The factors' mean over every row: the new origin.
        let v = oracle::sum(om.iter().copied());
        let delta: Vec<f64> = (0..r)
            .map(|j| {
                if icpt {
                    oracle::dot(rows.iter().zip(&om).map(|(x, w)| (*w, x.a[j]))) / v
                } else {
                    0.0
                }
            })
            .collect();
        near(&w.delta, &delta, 1e-11, 1.0, "the origin");
        // The rotation the VAR's innovations ask for: C Cᵀ = Q, from the
        // rows' moments about the new origin.
        let rp = s.rp();
        let mut sg = vec![0.0; s.m * s.m];
        for i in 0..s.m {
            for j in 0..s.m {
                sg[i * s.m + j] =
                    oracle::dot3(
                        rows.iter()
                            .zip(&om)
                            .map(|(x, w)| (*w, x.a[i] - delta[i % r], x.a[j] - delta[j % r])),
                    ) + oracle::dot(rows.iter().zip(&om).map(|(x, w)| (*w, x.p[i * s.m + j])));
            }
        }
        let block = |i0: usize, j0: usize, a: usize, b: usize| -> Vec<f64> {
            (0..a * b)
                .map(|ij| sg[(i0 + ij / b) * s.m + j0 + ij % b])
                .collect()
        };
        let sxf = block(r, 0, rp, r);
        let at = oracle::solve_columns(&block(r, r, rp, rp), &sxf, r);
        let a = tr_of(&at, rp, r);
        let fit = mm(&a, &sxf, r, rp, r);
        let q: Vec<f64> = block(0, 0, r, r)
            .iter()
            .zip(&fit)
            .map(|(x, y)| (x - y) / v)
            .collect();
        let c = w.rot.c().to_vec();
        near(
            &mm(&c, &tr_of(&c, r, r), r, r, r),
            &q,
            1e-10,
            1.0,
            "C Cᵀ = Q",
        );
        // A in the rotated factors: C A' = A C, block by block.
        for l in 0..p {
            let part = |m: &[f64]| -> Vec<f64> {
                (0..r * r)
                    .map(|ij| m[(ij / r) * rp + l * r + ij % r])
                    .collect()
            };
            near(
                &mm(&c, &part(&w.next.tr), r, r, r),
                &mm(&part(&a), &c, r, r, r),
                1e-9,
                1.0,
                "the VAR",
            );
        }
        for i in 0..n {
            // [Σ ω z zᵀ + Σ ω P_ff] b = Σ ω z y over the series' own rows,
            // z = [1, f − δ], or f alone without an intercept.
            let q0 = usize::from(icpt);
            let q = r + q0;
            let on: Vec<(&Fed, f64)> = rows
                .iter()
                .zip(&om)
                .filter(|(x, w)| !x.y[i].is_nan() && **w > 0.0)
                .map(|(x, w)| (x, *w))
                .collect();
            let z = |x: &Fed, j: usize| {
                if j < q0 {
                    1.0
                } else {
                    x.a[j - q0] - delta[j - q0]
                }
            };
            let mut g = vec![0.0; q * q];
            let mut b = vec![0.0; q];
            for j in 0..q {
                b[j] = oracle::dot3(on.iter().map(|(x, w)| (*w, z(x, j), x.y[i])));
                for l in 0..q {
                    g[j * q + l] = oracle::dot3(on.iter().map(|(x, w)| (*w, z(x, j), z(x, l))));
                    if j >= q0 && l >= q0 {
                        g[j * q + l] +=
                            oracle::dot(on.iter().map(|(x, w)| (*w, x.p[(j - q0) * s.m + l - q0])));
                    }
                }
            }
            let coef = oracle::solve(&g, &b);
            near(
                &[w.next.mu[i]],
                &[if icpt { coef[0] } else { 0.0 }],
                1e-10,
                1.0,
                "μ",
            );
            // λ in the rotated factors: Cᵀ λ.
            let lam = mm(&tr_of(&c, r, r), &coef[q0..], r, r, 1);
            near(&w.next.lam[i * r..(i + 1) * r], &lam, 1e-10, 1.0, "λ");
        }
        // The step is the working space's alone until it is taken.
        assert_eq!(st, fold(&s, &rows, &prm));
    }
}

#[test]
fn a_step_taken_moves_every_sum_to_the_new_factors() {
    for (n, r, p, icpt) in SHAPES {
        let s = Shape::new(n, r, p, icpt);
        let rows = feed(&s, 200, 0.99, 51);
        let prm = some_fit(&s, 7);
        let mut st = fold(&s, &rows, &prm);
        let before = st.clone();
        let mut w = em::Work::default();
        assert!(st.transition(&s, &mut w));
        st.commit(&s, &mut w);
        if icpt {
            assert!(
                st.aa[1..=r].iter().all(|v| *v == 0.0),
                "S_f after the shift"
            );
        } else {
            assert!(w.delta.iter().all(|v| *v == 0.0));
            assert!(st.fbar.iter().all(|v| *v == 0.0));
        }
        // The same rows with their factors f' = C⁻¹ (f − δ), by faer's LU.
        let c = w.rot.c().to_vec();
        let into = |x: &[f64], cols: usize| oracle::solve_columns(&c, x, cols);
        let mut moved = rows.clone();
        for row in &mut moved {
            for (j, a) in row.a.iter_mut().enumerate() {
                *a -= w.delta[j % r];
            }
            row.a = row.a.chunks(r).flat_map(|f| into(f, 1)).collect();
            // D P Dᵀ: the blocks' rows, then its transpose's.
            for _ in 0..2 {
                row.p = row.p.chunks(r * s.m).flat_map(|b| into(b, s.m)).collect();
                row.p = tr_of(&row.p, s.m, s.m);
            }
        }
        let want = fold(&s, &moved, &prm);
        near(&st.aa, &want.aa, 1e-10, st.aa[0], "S");
        near(&st.fbar, &want.fbar, 1e-10, 1.0, "the factors' means");
        near(&st.cyf, &want.cyf, 1e-10, st.aa[0], "C");
        near(&st.gff, &want.gff, 1e-10, st.aa[0], "G");
        // No factor is in these.
        for (a, b) in [
            (&st.vi, &before.vi),
            (&st.ybar, &before.ybar),
            (&st.myy, &before.myy),
            (&st.lev, &before.lev),
            (&st.sqi, &before.sqi),
        ] {
            assert_eq!(a, b);
        }
        for i in 0..n {
            // The leverages here are many rows', so the bound is read.
            assert!(before.sqi[i] < before.lev[i] * before.vi[i]);
            assert_eq!(st.rss[i], before.rss[i].min(before.myy[i]), "R {i}");
        }
    }
}

/// A model of two factors at order 2, started, with a full smoother's ring.
fn running(seed: u64) -> (DynamicFactor, Vec<Vec<f64>>) {
    let (n, r, p) = (8, 2, 2);
    let prm = given(n, r, p, true, seed);
    let s = Shape::new(n, r, p, true);
    let ys = simulate(&prm, &s, 460, 0.1, seed + 1);
    let mut model = DynamicFactor::new(DynamicFactorCfg {
        smooth_lag: Some(3),
        decay: Decay::Halflife(300.0),
        ..cfg(n, r, p, true)
    })
    .unwrap();
    for y in &ys[..400] {
        model.step(&[], &as_opt(y), 1.0, 1.0);
    }
    assert!(model.started());
    (model, ys[400..].to_vec())
}

#[test]
fn an_origin_moved_by_any_amount_moves_no_prediction() {
    let (model, rest) = running(61);
    let s = model.shape();
    let delta = [2.75, -1.5];
    let mut moved = model.clone();
    moved.stats.shift(&s, &delta);
    moved.shift_state(&s, &delta);
    for i in 0..s.n {
        for (j, d) in delta.iter().enumerate().take(s.r) {
            moved.prm.mu[i] += moved.prm.lam[i * s.r + j] * d;
        }
    }
    let common = |m: &DynamicFactor| -> Vec<f64> {
        (0..s.n)
            .map(|i| {
                m.prm.mu[i]
                    + (0..s.r)
                        .map(|j| m.prm.lam[i * s.r + j] * m.a[j])
                        .sum::<f64>()
            })
            .collect()
    };
    near(&common(&moved), &common(&model), 1e-12, 1.0, "μ + Λ f");
    for (a, b) in [
        (&moved.stats.cyf, &model.stats.cyf),
        (&moved.stats.myy, &model.stats.myy),
        (&moved.stats.gff, &model.stats.gff),
        (&moved.stats.rss, &model.stats.rss),
        (&moved.stats.lev, &model.stats.lev),
    ] {
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    // The smoother's pass back lands the same row's factors, less δ.
    let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
    let mut back = smooth::Back::default();
    let ring = |m: &DynamicFactor| m.ring.clone().unwrap();
    assert!(ring(&model).back(&s, &model.a, &mut a, &mut back).is_some());
    assert!(ring(&moved).back(&s, &moved.a, &mut b, &mut back).is_some());
    for j in 0..2 {
        close(b[j] + delta[j], a[j], 1e-12, "the smoothed factors");
    }
    // The M-step of either puts the origin at the same place: the factors
    // and every parameter after it agree, and `S_f` is exactly 0. (Before it
    // the forecast of the moved one reads δ through the VAR.)
    let mut k = (em::Work::default(), (Vec::new(), Vec::new()));
    let (mut a, mut b) = (model.clone(), moved);
    assert!(a.maximize(&s, &mut k.0, &mut k.1) && b.maximize(&s, &mut k.0, &mut k.1));
    assert!(b.stats.aa[1..=s.r].iter().all(|v| *v == 0.0));
    for y in &rest {
        let (x, z) = (
            a.step(&[], &as_opt(y), 1.0, 1.0),
            b.step(&[], &as_opt(y), 1.0, 1.0),
        );
        for (x, z) in x.pred.iter().zip(&z.pred) {
            close(*z, *x, 1e-9, "every output after the M-step");
        }
    }
}

#[test]
fn the_residual_over_what_the_leverage_leaves_is_the_leave_one_out_error() {
    let (n, r, p) = (6, 2, 1);
    let s = Shape::new(n, r, p, true);
    let prm = given(n, r, p, true, 71);
    let fit = prm.fit(n);
    let ys = simulate(&prm, &s, 60, 0.15, 72);
    let (mut a, mut pm) = (vec![0.0; s.m], filter::stationary(&s, &fit.tr).unwrap());
    let mut seen = 0;
    for y in &ys {
        let (d, _, _) = dense_step(&s, &fit, &a, &pm, y);
        let mut st = Stats::new(&s);
        st.add(&s, 1.0, y, &d.a, &d.p, &fit);
        for i in (0..n).filter(|&i| !y[i].is_nan()) {
            let mut without = y.clone();
            without[i] = f64::NAN;
            let (o, _, _) = dense_step(&s, &fit, &a, &pm, &without);
            let left = y[i] - fit.mu[i] - oracle::dot((0..r).map(|j| (fit.lam[i * r + j], o.a[j])));
            let got = st.rss[i].sqrt() / (1.0 - st.lev[i]);
            close(got, left.abs(), 1e-10, "e / (1 − h)");
            seen += 1;
        }
        a = d.a;
        pm = d.p;
    }
    assert!(seen > 200, "{seen}");
}

#[test]
fn a_leverage_is_held_to_one() {
    let s = Shape::new(2, 1, 1, true);
    let prm = Params {
        lam: vec![2.0, 0.0],
        mu: vec![0.0; 2],
        s2: vec![1.0, 1.0],
        tr: vec![0.5],
    };
    // λ² P / σ² of 0.96 and of 4; a series that loads on nothing has none.
    for (p, want) in [(0.24, 0.96), (1.0, 1.0)] {
        let mut st = Stats::new(&s);
        st.add(&s, 0.5, &[1.0, 1.0], &[0.3, 0.1], &[p, 0.0, 0.0, 1.0], &prm);
        close(st.lev[0], 0.5 * want, 1e-15, "h");
        assert_eq!(st.lev[1], 0.0);
        close(st.rss[0], 0.5 * 0.16, 1e-15, "w e²");
    }
    // At a variance of 0 the row says nothing of the variance: a leverage of
    // 1 and no residual; just above 0 it is read.
    for (s2, lev, rss) in [(0.0, 1.0, 0.0), (1e-300, 1.0, 0.16)] {
        let prm = Params {
            s2: vec![s2, 1.0],
            ..prm.clone()
        };
        let mut st = Stats::new(&s);
        st.add(
            &s,
            1.0,
            &[1.0, 1.0],
            &[0.3, 0.1],
            &[1.0, 0.0, 0.0, 1.0],
            &prm,
        );
        assert_eq!(st.lev[0], lev);
        close(st.rss[0], rss, 1e-15, "w e²");
    }
}

#[test]
fn a_variance_solves_its_score_or_takes_ems_step() {
    let s = Shape::new(3, 1, 1, true);
    let rows = feed(&s, 120, 1.0, 81);
    let prm = some_fit(&s, 8);
    let mut base = fold(&s, &rows, &prm);
    // A residual sum under the total, as a fitted series' is.
    base.rss[0] = 0.5 * base.myy[0];
    let base = base;
    let step = |st: &Stats| {
        let mut w = em::Work::default();
        assert!(st.transition(&s, &mut w));
        st.series(&s, &prm, &mut w);
        w.next.s2.clone()
    };
    let (v, m) = (base.vi[0], base.myy[0]);
    let ems = (m - base.cyf[0] * base.cyf[0] / base.gff[0]) / v;
    // Degrees of freedom left: the root of the score.
    close(
        step(&base)[0],
        base.rss[0] / (v - base.lev[0]),
        1e-14,
        "the solved form",
    );
    let mut st = base.clone();
    st.lev[0] = v * (1.0 - 1e-9);
    close(
        step(&st)[0],
        st.rss[0] / (v - st.lev[0]),
        1e-14,
        "the solved form with little left",
    );
    // None left, or less than none: EM's step, finite.
    for lev in [v, v * (1.0 + 1e-9), f64::INFINITY] {
        st.lev[0] = lev;
        close(step(&st)[0], ems, 1e-12, "EM's step");
    }
    // The floor, both sides.
    let dof = v - base.lev[0];
    for (share, want) in [(1.5e-8, 1.5e-8), (0.5e-8, em::VARIANCE_FLOOR)] {
        let mut st = base.clone();
        st.rss[0] = share * m / v * dof;
        close(step(&st)[0] / (m / v), want, 1e-20, "the floor");
        assert!((step(&st)[0] / (m / v) / want - 1.0).abs() < 1e-12);
    }
    // A series with no spread has no variance.
    let mut st = base.clone();
    st.myy[0] = 0.0;
    assert_eq!(step(&st)[0], 0.0);
    // The other series read their own sums alone.
    assert_eq!(step(&st)[1..], step(&base)[1..]);
}

#[test]
fn a_series_whose_rows_give_no_regression_keeps_its_fit_in_the_new_factors() {
    let s = Shape::new(4, 2, 1, true);
    let rows = feed(&s, 150, 1.0, 91);
    let prm = some_fit(&s, 9);
    let base = fold(&s, &rows, &prm);
    // Series 1 with no weight; series 2 with a Gram of one dimension.
    let mut st = base.clone();
    st.vi[1] = 0.0;
    st.gff[2 * 3..3 * 3].copy_from_slice(&[4.0, 2.0, 1.0]);
    let mut w = em::Work::default();
    assert!(st.transition(&s, &mut w));
    st.series(&s, &prm, &mut w);
    let c = w.rot.c().to_vec();
    let at = |prm: &Params, i: usize, f: &[f64]| {
        prm.mu[i] + (0..2).map(|j| prm.lam[i * 2 + j] * f[j]).sum::<f64>()
    };
    for f in [[0.0, 0.0], [1.3, -0.4], [-2.0, 5.0]] {
        let moved = oracle::solve(&c, &[f[0] - w.delta[0], f[1] - w.delta[1]]);
        for i in [1, 2] {
            close(
                at(&w.next, i, &moved),
                at(&prm, i, &f),
                1e-12,
                "the fit kept",
            );
        }
        assert!((at(&w.next, 3, &moved) - at(&prm, 3, &f)).abs() > 1e-3);
    }
    assert_eq!(w.next.s2[1..3], prm.s2[1..3]);
    // The other side of each condition: a weight and a Gram that spans.
    let mut st = base.clone();
    st.gff[2 * 3..3 * 3].copy_from_slice(&[4.0, 2.0, 1.0 + 1e-8]);
    let mut w = em::Work::default();
    assert!(st.transition(&s, &mut w));
    st.series(&s, &prm, &mut w);
    assert_ne!(w.next.s2[1], prm.s2[1]);
    assert_ne!(w.next.s2[2], prm.s2[2]);
}

#[test]
fn a_step_needs_weight_and_a_var_it_can_read() {
    let s = Shape::new(3, 1, 1, true);
    let mut w = em::Work::default();
    assert!(!Stats::new(&s).transition(&s, &mut w));
    let base = fold(&s, &feed(&s, 60, 1.0, 95), &some_fit(&s, 3));
    assert!(base.transition(&s, &mut w));
    // The lag with no spread about the origin: S_xx has no factor.
    let mut st = base.clone();
    for (i, v) in [(2, 0.0), (5, 0.0), (6, 0.0), (7, 0.0), (8, 0.0)] {
        st.aa[i] = v;
    }
    st.aa[1] = 0.0;
    st.aa[3] = 0.0;
    assert!(!st.transition(&s, &mut w));
    // The factor its own lag: no innovation left (4, whose root is exact).
    let g = 4.0;
    st.aa = vec![5.0, 0.0, 0.0, 0.0, g, g, 0.0, g, g];
    assert!(!st.transition(&s, &mut w));
    st.aa[4] = g + 1e-6;
    assert!(st.transition(&s, &mut w));
}

/// The rows of a start's buffer: `[w, decay, break, y …]` each.
fn buffer(ys: &[Vec<f64>]) -> Vec<f64> {
    ys.iter()
        .flat_map(|y| [1.0, 1.0, 0.0].into_iter().chain(y.iter().copied()))
        .collect()
}

#[test]
fn a_start_needs_more_than_its_threshold_of_residual_degrees_of_freedom() {
    let (n, r, p) = (8, 1, 1);
    let s = Shape::new(n, r, p, true);
    let prm = given(n, r, p, true, 101);
    let rows = buffer(&simulate(&prm, &s, 40, 0.0, 102));
    let acc = start::fit(&s, &rows, start::MIN_RESIDUAL_DOF).expect("an ordinary buffer");
    // Every row weighs 1, so Kish's count is the rows'.
    let dof = acc.stats.least_dof();
    assert!(dof > 10.0, "{dof}");
    // The same fit at a threshold just under what it has, at it, and over.
    assert!(start::fit(&s, &rows, dof * (1.0 - 1e-12)).is_ok());
    for min in [dof, dof * (1.0 + 1e-12)] {
        assert!(matches!(
            start::fit(&s, &rows, min),
            Err(start::Held::FittedExactly)
        ));
    }
    // Kish's rows: every weight times ten leaves the count.
    let heavy: Vec<f64> = rows
        .chunks(n + start::ROW_HEAD)
        .flat_map(|x| [10.0].into_iter().chain(x[1..].iter().copied()))
        .collect();
    assert!(start::fit(&s, &heavy, dof * (1.0 - 1e-9)).is_ok());
    assert!(start::fit(&s, &heavy, dof * (1.0 + 1e-9)).is_err());
}

#[test]
fn the_least_degrees_of_freedom_are_the_fewest_of_any_series() {
    let st = Stats {
        vi: vec![10.0, 8.0, 30.0],
        lev: vec![1.0, 5.5, 2.0],
        ..Stats::default()
    };
    assert_eq!(st.least_dof(), 2.5);
}
