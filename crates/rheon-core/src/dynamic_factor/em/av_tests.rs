//! The EM statistics and the M-step held to their definitions: the sums over
//! the rows, the regressions and variances solved by `crate::oracle`, and the
//! change of the factors' coordinates applied to the rows themselves.

use super::*;
use crate::oracle;

/// A small generator, seeded.
struct Rng(crate::SplitMix64);

impl Rng {
    fn u(&mut self) -> f64 {
        self.0.uniform() * 2.0 - 1.0
    }
}

/// A row: its weight, the series (NaN where not observed), the state's mean
/// and covariance, and the parameters it was taken at.
#[derive(Clone)]
struct Row {
    w: f64,
    y: Vec<f64>,
    a: Vec<f64>,
    p: Vec<f64>,
    prm: Params,
}

/// `B Bᵀ / k` of random `B`: a covariance of full rank.
fn cov(g: &mut Rng, k: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..k * k).map(|_| g.u()).collect();
    let mut p = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            p[i * k + j] = (0..k).map(|t| b[i * k + t] * b[j * k + t]).sum::<f64>() / k as f64;
        }
        p[i * k + i] += 0.1;
    }
    p
}

fn params(g: &mut Rng, s: &Shape) -> Params {
    Params {
        lam: (0..s.n * s.r).map(|_| g.u()).collect(),
        mu: (0..s.n).map(|_| 3.0 + g.u()).collect(),
        // The last series has a variance of 0: a leverage of 1 and no residual.
        s2: (0..s.n)
            .map(|i| if i + 1 == s.n { 0.0 } else { 0.5 + 0.4 * g.u() })
            .collect(),
        tr: (0..s.r * s.rp()).map(|_| 0.2 * g.u()).collect(),
    }
}

fn rows(g: &mut Rng, s: &Shape, count: usize) -> Vec<Row> {
    (0..count)
        .map(|i| Row {
            w: 0.5 + 0.4 * g.u(),
            y: (0..s.n)
                .map(|j| {
                    if (i + 2 * j) % 5 == 3 {
                        f64::NAN
                    } else {
                        1.0 + 2.0 * g.u() + j as f64
                    }
                })
                .collect(),
            a: (0..s.m).map(|_| 2.0 * g.u() + 0.7).collect(),
            p: cov(g, s.m),
            prm: params(g, s),
        })
        .collect()
}

fn added(s: &Shape, rows: &[Row]) -> Stats {
    let mut stats = Stats::new(s);
    for r in rows {
        stats.add(s, r.w, &r.y, &r.a, &r.p, &r.prm);
    }
    stats
}

/// The sums the module's docs define, over the rows.
fn definition(s: &Shape, rows: &[Row]) -> Stats {
    let (m, r, k) = (s.m, s.r, s.m + 1);
    let mut d = Stats::new(s);
    for row in rows {
        let w = row.w;
        let z: Vec<f64> = std::iter::once(1.0).chain(row.a.iter().copied()).collect();
        for i in 0..k {
            for j in 0..k {
                let p = if i > 0 && j > 0 {
                    row.p[(i - 1) * m + j - 1]
                } else {
                    0.0
                };
                d.aa[i * k + j] += w * (z[i] * z[j] + p);
            }
        }
        d.sq += w * w;
    }
    for i in 0..s.n {
        let held: Vec<&Row> = rows.iter().filter(|row| !row.y[i].is_nan()).collect();
        let v: f64 = held.iter().map(|row| row.w).sum();
        d.vi[i] = v;
        d.sqi[i] = held.iter().map(|row| row.w * row.w).sum();
        let mean = |f: &dyn Fn(&Row) -> f64| {
            if s.intercept && v > 0.0 {
                held.iter().map(|row| row.w * f(row)).sum::<f64>() / v
            } else {
                0.0
            }
        };
        d.ybar[i] = mean(&|row| row.y[i]);
        for j in 0..r {
            d.fbar[i * r + j] = mean(&|row| row.a[j]);
        }
        for row in &held {
            let w = row.w;
            let dy = row.y[i] - d.ybar[i];
            d.myy[i] += w * dy * dy;
            for j in 0..r {
                let dj = row.a[j] - d.fbar[i * r + j];
                d.cyf[i * r + j] += w * dy * dj;
                for l in 0..=j {
                    let dl = row.a[l] - d.fbar[i * r + l];
                    d.gff[i * tri(r) + tri(j) + l] += w * (dj * dl + row.p[j * m + l]);
                }
            }
            let (lam, s2) = (&row.prm.lam[i * r..(i + 1) * r], row.prm.s2[i]);
            if s2 > 0.0 {
                let fit: f64 = row.prm.mu[i] + (0..r).map(|j| lam[j] * row.a[j]).sum::<f64>();
                let quad: f64 = (0..r)
                    .flat_map(|j| (0..r).map(move |l| (j, l)))
                    .map(|(j, l)| lam[j] * row.p[j * m + l] * lam[l])
                    .sum();
                d.rss[i] += w * (row.y[i] - fit).powi(2);
                d.lev[i] += w * (quad / s2).clamp(0.0, 1.0);
            } else {
                d.lev[i] += w;
            }
        }
    }
    d
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * scale, "{what}[{i}]: {g} against {w}");
    }
}

fn same(got: &Stats, want: &Stats, tol: f64, what: &str) {
    close(&got.aa, &want.aa, tol, &format!("{what}: S"));
    close(&got.vi, &want.vi, tol, &format!("{what}: V_i"));
    close(&got.ybar, &want.ybar, tol, &format!("{what}: ybar"));
    close(&got.fbar, &want.fbar, tol, &format!("{what}: fbar"));
    close(&got.cyf, &want.cyf, tol, &format!("{what}: C"));
    close(&got.myy, &want.myy, tol, &format!("{what}: M"));
    close(&got.gff, &want.gff, tol, &format!("{what}: G"));
    close(&got.rss, &want.rss, tol, &format!("{what}: R"));
    close(&got.lev, &want.lev, tol, &format!("{what}: H"));
    close(&[got.sq], &[want.sq], tol, &format!("{what}: V2"));
    close(&got.sqi, &want.sqi, tol, &format!("{what}: V2_i"));
}

/// Every rank the loops unroll for and one past them, with and without an
/// intercept.
fn shapes() -> Vec<Shape> {
    let mut out = Vec::new();
    for r in 1..=6 {
        for (p, intercept) in [(1, true), (2, false)] {
            out.push(Shape::new(r + 2, r, p, intercept));
        }
    }
    out.push(Shape::new(3, 2, 2, true));
    out
}

#[test]
fn a_packed_triangle_has_one_number_a_pair() {
    for r in 0..8 {
        assert_eq!(tri(r), (1..=r).sum::<usize>(), "{r}");
    }
}

/// The sums of the rows taken in one by one are the sums the definition
/// gives, weights, missing series, covariances and residuals.
#[test]
fn the_sums_are_the_definition_over_the_rows() {
    let mut g = Rng(crate::SplitMix64::new(1));
    for s in shapes() {
        let data = rows(&mut g, &s, 40);
        same(
            &added(&s, &data),
            &definition(&s, &data),
            1e-9,
            &format!("{s:?}"),
        );
    }
}

/// Decayed by `lam`, the sums are those of the rows at weights `lam w`; at 1
/// they are unchanged.
#[test]
fn a_decay_is_the_sums_of_the_rows_at_their_decayed_weights() {
    let mut g = Rng(crate::SplitMix64::new(2));
    let s = Shape::new(4, 2, 1, true);
    let data = rows(&mut g, &s, 30);
    for lam in [1.0, 0.7] {
        let mut got = added(&s, &data);
        got.decay(lam);
        let aged: Vec<Row> = data
            .iter()
            .map(|row| Row {
                w: lam * row.w,
                ..row.clone()
            })
            .collect();
        same(&got, &definition(&s, &aged), 1e-9, &format!("lam {lam}"));
    }
}

/// A saved state's sums are shaped only if every vector is of its length.
#[test]
fn the_shape_of_the_sums_is_checked_part_by_part() {
    let s = Shape::new(3, 2, 2, true);
    let good = Stats::new(&s);
    assert!(good.shaped(&s));
    type Edit = fn(&mut Stats);
    let broken: [(&str, Edit); 11] = [
        ("aa", |x| x.aa.push(0.0)),
        ("vi", |x| x.vi.push(0.0)),
        ("ybar", |x| x.ybar.push(0.0)),
        ("myy", |x| x.myy.push(0.0)),
        ("rss", |x| x.rss.push(0.0)),
        ("lev", |x| x.lev.push(0.0)),
        ("sqi", |x| x.sqi.push(0.0)),
        ("fbar", |x| x.fbar.push(0.0)),
        ("cyf", |x| x.cyf.push(0.0)),
        ("gff", |x| x.gff.push(0.0)),
        ("shorter", |x| {
            x.vi.pop();
        }),
    ];
    for (what, edit) in broken {
        let mut x = good.clone();
        edit(&mut x);
        assert!(!x.shaped(&s), "{what}");
    }
}

/// The decay a step takes: `lam`, or more where the rows would then count, by
/// Kish's measure with the new one in, fewer than `floor` and fewer than
/// now: then the decay that keeps the count at `min(floor, V²/V₂)`.
#[test]
fn a_long_step_stops_at_kishs_count() {
    let stats = |v: f64, sq: f64| {
        let mut x = Stats::new(&Shape::new(1, 1, 1, true));
        x.aa[0] = v;
        x.sq = sq;
        x
    };
    let count = |v: f64, sq: f64, w: f64, f: f64| (f * v + w).powi(2) / (f * f * sq + w * w);
    for (v, sq, w, floor) in [
        (100.0, 100.0, 1.0, 4.0),
        (30.0, 12.0, 2.5, 5.0),
        (3.0, 3.0, 1.0, 10.0),
        (50.0, 1000.0, 0.5, 4.0),
        (7.0, 2.0, 0.01, 3.0),
    ] {
        let x = stats(v, sq);
        let k = f64::min(floor, v * v / sq);
        let got = x.step_decay(1e-9, w, floor);
        assert!((1e-9..=1.0).contains(&got), "{got}");
        let n = count(v, sq, w, got);
        assert!(
            (n - k).abs() <= 1e-9 * k,
            "{v} {sq} {w} {floor}: {n} against {k}"
        );
        // A step that leaves the count at the floor or above is taken whole.
        assert_eq!(
            x.step_decay(0.999, w, floor.min(count(v, sq, w, 0.999))),
            0.999
        );
        // And one that decays less than the floor's decay is taken whole.
        assert_eq!(x.step_decay((got + 1.0) / 2.0, w, floor), (got + 1.0) / 2.0);
        assert_eq!(x.step_decay(1.0, w, floor), 1.0, "no decay");
    }
    // Steps between the floor's decay and 1 whose count is below the floor:
    // the count at the decay taken is the floor. A small weight held (0.5
    // of rows summed to 0.03 in squares), and a step just under the root.
    for (v, sq, w, floor, lam) in [(0.5, 0.03, 0.5, 1.5, 0.1), (100.0, 100.0, 1.0, 70.0, 0.115)] {
        assert!(count(v, sq, w, lam) < floor, "the step is under the floor");
        let got = stats(v, sq).step_decay(lam, w, floor);
        assert!(got > lam);
        let n = count(v, sq, w, got);
        assert!(
            (n - floor).abs() <= 1e-9 * floor,
            "{v} {sq} {w} {floor}: {n}"
        );
    }
    // No rows held, or a sum of squares that is nothing: the step as it is.
    assert_eq!(stats(0.0, 0.0).step_decay(0.25, 1.0, 4.0), 0.25);
    assert_eq!(stats(5.0, 0.0).step_decay(0.25, 1.0, 4.0), 0.25);
}

#[test]
fn the_least_degrees_of_freedom_are_the_least_weight_less_leverage() {
    let mut x = Stats::new(&Shape::new(3, 1, 1, true));
    assert_eq!(x.least_dof(), 0.0);
    x.vi = vec![10.0, 7.0, 9.0];
    x.lev = vec![1.0, 0.5, 6.0];
    assert_eq!(x.least_dof(), 3.0);
}

/// `S` for every factor and lag less `δ`: `T S Tᵀ`, `T` taking `[1, α]` to
/// `[1, α − [δ, …, δ]]`.
fn shifted(aa: &[f64], s: &Shape, delta: &[f64]) -> Vec<f64> {
    let k = s.m + 1;
    let mut t = vec![0.0; k * k];
    for i in 0..k {
        t[i * k + i] = 1.0;
        if i > 0 {
            t[i * k] = -delta[(i - 1) % s.r];
        }
    }
    oracle::congruence(&transpose(&t, k, k), aa)
}

/// The blocks of `S` the M-step reads: `S_ff`, `S_fx` and `S_xx` for `f_t`
/// against `x_t`, its `p` lags.
fn blocks(aa: &[f64], s: &Shape) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (r, rp, k) = (s.r, s.rp(), s.m + 1);
    let block = |i0: usize, ni: usize, j0: usize, nj: usize| -> Vec<f64> {
        (0..ni)
            .flat_map(|i| (0..nj).map(move |j| (i, j)))
            .map(|(i, j)| aa[(i0 + i) * k + j0 + j])
            .collect()
    };
    (
        block(1, r, 1, r),
        block(1, r, 1 + r, rp),
        block(1 + r, rp, 1 + r, rp),
    )
}

/// The M-step's first half: `δ` the factors' mean, `S` about it, the VAR
/// `A = S_fx S_xx⁻¹`, `Q = (S_ff − A S_fxᵀ) / V`, `C Cᵀ = Q` and the VAR in
/// the rotated factors, `C⁻¹ A_l C`.
#[test]
fn the_transition_is_the_regression_of_the_factors_on_their_lags() {
    let mut g = Rng(crate::SplitMix64::new(3));
    for s in shapes() {
        let (r, rp) = (s.r, s.rp());
        let stats = added(&s, &rows(&mut g, &s, 60));
        let mut w = Work::default();
        assert!(stats.transition(&s, &mut w), "{s:?}");
        let v = stats.aa[0];
        let delta: Vec<f64> = if s.intercept {
            stats.aa[1..=r].iter().map(|x| x / v).collect()
        } else {
            vec![0.0; r]
        };
        close(&w.delta, &delta, 1e-12, "delta");
        let about = shifted(&stats.aa, &s, &delta);
        close(&w.aa, &about, 1e-9, &format!("{s:?}: S about the level"));
        let (ff, fx, xx) = blocks(&about, &s);
        // A row at a time: A_iᵀ = S_xx⁻¹ S_fx,iᵀ.
        let a: Vec<f64> = fx.chunks(rp).flat_map(|b| oracle::solve(&xx, b)).collect();
        let mut q = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                let fit: f64 = (0..rp).map(|t| a[i * rp + t] * fx[j * rp + t]).sum();
                q[i * r + j] = (ff[i * r + j] - fit) / v;
            }
        }
        let c = &w.rot.c;
        for i in 0..r {
            for j in i + 1..r {
                assert_eq!(c[i * r + j], 0.0, "C is lower triangular");
            }
        }
        let cct: Vec<f64> = (0..r)
            .flat_map(|i| (0..r).map(move |j| (i, j)))
            .map(|(i, j)| (0..r).map(|t| c[i * r + t] * c[j * r + t]).sum())
            .collect();
        let sym: Vec<f64> = (0..r)
            .flat_map(|i| (0..r).map(move |j| (i, j)))
            .map(|(i, j)| 0.5 * (q[i * r + j] + q[j * r + i]))
            .collect();
        close(&cct, &sym, 1e-9, &format!("{s:?}: C Cᵀ = Q"));
        let inv = oracle::inverse(c);
        let mut rotated = vec![0.0; r * rp];
        for l in 0..s.p {
            for i in 0..r {
                for j in 0..r {
                    rotated[i * rp + l * r + j] = (0..r)
                        .flat_map(|x| (0..r).map(move |y| (x, y)))
                        .map(|(x, y)| inv[i * r + x] * a[x * rp + l * r + y] * c[y * r + j])
                        .sum();
                }
            }
        }
        close(&w.next.tr, &rotated, 1e-9, &format!("{s:?}: the VAR"));
    }
}

/// No VAR: with no weight learned, lags of no spread (`S_xx` singular) or
/// factors the lags explain exactly (`Q` singular).
#[test]
fn a_transition_without_a_definite_matrix_is_refused() {
    let s = Shape::new(2, 1, 1, false);
    let mut w = Work::default();
    assert!(!Stats::new(&s).transition(&s, &mut w), "nothing learned");
    let k = s.m + 1;
    let mut x = Stats::new(&s);
    x.aa[0] = 4.0;
    // The lag is 0 on every row.
    x.aa[k + 1] = 3.0;
    assert!(!x.transition(&s, &mut w), "no spread in the lag");
    // f_t = 2 f_{t−1} exactly: rows (lag 1, f 2).
    let mut x = Stats::new(&s);
    x.aa[0] = 4.0;
    x.aa[k + 1] = 16.0;
    x.aa[k + 2] = 8.0;
    x.aa[2 * k + 1] = 8.0;
    x.aa[2 * k + 2] = 4.0;
    assert!(!x.transition(&s, &mut w), "factors the lags give");
    x.aa[k + 1] = 17.0;
    assert!(x.transition(&s, &mut w), "a spread of its own");
}

/// The series' variance as the module's docs define it: the root of its
/// score where it has degrees of freedom, EM's step where not, at least a
/// hundred-millionth of its variance, 0 for a series without one. These are
/// `Stats::variance`'s and `residual`'s branches written again: the hand
/// values in `a_residual_is_held_to_the_spread_...` and
/// `a_variance_is_the_scores_root_or_ems_step_and_floored` are what check them.
fn variance_of(x: &Stats, i: usize, fit: f64, intercept: bool) -> f64 {
    let dof = x.vi[i] - x.lev[i];
    let total = x.myy[i] / x.vi[i];
    let rss = if intercept && x.sqi[i] > x.lev[i] * x.vi[i] {
        x.rss[i]
    } else {
        x.rss[i].min(x.myy[i])
    };
    let resid = if dof > 0.0 {
        rss / dof
    } else {
        (x.myy[i] - fit) / x.vi[i]
    };
    if total > 0.0 {
        resid.max(VARIANCE_FLOOR * total)
    } else {
        0.0
    }
}

/// The second half: each series' weighted regression on the factors, its
/// intercept at the new origin and its variance, in the rotated factors; a
/// series with no rows or no factor of its Gram keeps its fit, in them.
#[test]
fn each_series_is_regressed_on_the_factors() {
    let mut g = Rng(crate::SplitMix64::new(4));
    for s in shapes() {
        let r = s.r;
        let mut data = rows(&mut g, &s, 60);
        // The second series is never observed: no rows to regress.
        for row in &mut data {
            row.y[1] = f64::NAN;
        }
        let stats = added(&s, &data);
        let prm = params(&mut g, &s);
        let mut w = Work::default();
        assert!(stats.transition(&s, &mut w), "{s:?}");
        let (delta, c) = (w.delta.clone(), w.rot.c.clone());
        stats.series(&s, &prm, &mut w);
        for i in 0..s.n {
            let got = &w.next.lam[i * r..(i + 1) * r];
            let (coef, mu, s2): (Vec<f64>, f64, f64) = if stats.vi[i] > 0.0 {
                let mut gram = vec![0.0; r * r];
                for j in 0..r {
                    for l in 0..=j {
                        gram[j * r + l] = stats.gff[i * tri(r) + tri(j) + l];
                        gram[l * r + j] = gram[j * r + l];
                    }
                }
                let cross = &stats.cyf[i * r..(i + 1) * r];
                let coef = oracle::solve(&gram, cross);
                let fit: f64 = coef.iter().zip(cross).map(|(a, b)| a * b).sum();
                let level: f64 = (0..r)
                    .map(|j| coef[j] * (stats.fbar[i * r + j] - delta[j]))
                    .sum();
                let mu = if s.intercept {
                    stats.ybar[i] - level
                } else {
                    0.0
                };
                (coef, mu, variance_of(&stats, i, fit, s.intercept))
            } else {
                let coef = prm.lam[i * r..(i + 1) * r].to_vec();
                let shift: f64 = if s.intercept {
                    (0..r).map(|j| coef[j] * delta[j]).sum()
                } else {
                    0.0
                };
                (coef, prm.mu[i] + shift, prm.s2[i])
            };
            let rotated: Vec<f64> = (0..r)
                .map(|j| (0..r).map(|u| c[u * r + j] * coef[u]).sum())
                .collect();
            close(got, &rotated, 1e-9, &format!("{s:?} series {i}: loadings"));
            close(
                &[w.next.mu[i]],
                &[mu],
                1e-9,
                &format!("{s:?} series {i}: mu"),
            );
            close(
                &[w.next.s2[i]],
                &[s2],
                1e-9,
                &format!("{s:?} series {i}: s2"),
            );
        }
    }
}

/// A series whose factors have no spread has no factor of its Gram: it keeps
/// its fit, as one without rows does.
#[test]
fn a_series_of_factors_without_spread_keeps_its_fit() {
    let s = Shape::new(2, 1, 1, true);
    let mut x = Stats::new(&s);
    x.aa = vec![4.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 3.0];
    x.vi = vec![4.0, 4.0];
    x.myy = vec![8.0, 8.0];
    x.cyf = vec![2.0, 2.0];
    x.gff = vec![0.0, 5.0];
    x.fbar = vec![0.5, 0.5];
    x.ybar = vec![1.0, 1.0];
    let prm = Params {
        lam: vec![3.0, 3.0],
        mu: vec![7.0, 7.0],
        s2: vec![0.25, 0.25],
        tr: vec![0.5],
    };
    let mut w = Work::default();
    assert!(x.transition(&s, &mut w));
    let (delta, c) = (w.delta[0], w.rot.c[0]);
    x.series(&s, &prm, &mut w);
    close(
        &[w.next.lam[0], w.next.mu[0], w.next.s2[0]],
        &[c * 3.0, 7.0 + 3.0 * delta, 0.25],
        1e-12,
        "kept",
    );
    // The other is regressed: C / G = 2 / 5, in the rotated factor.
    close(&[w.next.lam[1]], &[c * 0.4], 1e-12, "regressed");
}

/// The residual a series' variance reads: `R_i`, held to `M_i` where the
/// spread has as many degrees of freedom (`V₂ᵢ / V_i <= H_i`), and always
/// without an intercept.
#[test]
fn a_residual_is_held_to_the_spread_where_the_spread_has_as_many_degrees() {
    let mut x = Stats::new(&Shape::new(1, 1, 1, true));
    x.vi = vec![10.0];
    x.lev = vec![2.0];
    x.myy = vec![3.0];
    for (sqi, rss, intercept, want) in [
        // The spread's degrees fewer: V₂ᵢ > H_i V_i = 20.
        (21.0, 5.0, true, 5.0),
        // As many: held to M_i.
        (20.0, 5.0, true, 3.0),
        (19.0, 5.0, true, 3.0),
        (19.0, 2.0, true, 2.0),
        (21.0, 5.0, false, 3.0),
    ] {
        x.sqi = vec![sqi];
        x.rss = vec![rss];
        assert_eq!(x.residual(0, intercept), want, "{sqi} {rss} {intercept}");
    }
}

#[test]
fn a_variance_is_the_scores_root_or_ems_step_and_floored() {
    let mut x = Stats::new(&Shape::new(1, 1, 1, true));
    x.vi = vec![10.0];
    x.sqi = vec![100.0];
    let set = |x: &mut Stats, lev: f64, rss: f64, myy: f64| {
        x.lev = vec![lev];
        x.rss = vec![rss];
        x.myy = vec![myy];
    };
    // Degrees of freedom: R over V − H.
    set(&mut x, 4.0, 3.0, 20.0);
    assert_eq!(x.variance(0, 1.0, true), 0.5);
    // None (H = V, or past it): (M − fit) / V.
    for lev in [10.0, 12.0] {
        set(&mut x, lev, 3.0, 20.0);
        assert_eq!(x.variance(0, 5.0, true), 1.5);
    }
    // The floor is 1e-8 of the series' variance M / V = 2.
    set(&mut x, 4.0, 0.0, 20.0);
    assert_eq!(x.variance(0, 1.0, true), 1e-8 * 2.0);
    set(&mut x, 10.0, 3.0, 20.0);
    assert_eq!(x.variance(0, 20.0, true), 1e-8 * 2.0);
    // A series without spread has none.
    set(&mut x, 4.0, 3.0, 0.0);
    assert_eq!(x.variance(0, 0.0, true), 0.0);
}

/// Committing a step is the sums of the rows themselves in the new
/// coordinates: every factor and lag less `δ`, then `C⁻¹` on each block; the
/// residuals held to the spread.
#[test]
fn a_committed_step_is_the_sums_in_the_new_coordinates() {
    let mut g = Rng(crate::SplitMix64::new(5));
    for s in shapes() {
        let (r, m) = (s.r, s.m);
        let data = rows(&mut g, &s, 60);
        let mut stats = added(&s, &data);
        let before = stats.clone();
        let mut w = Work::default();
        assert!(stats.transition(&s, &mut w), "{s:?}");
        let (delta, c) = (w.delta.clone(), w.rot.c.clone());
        stats.commit(&s, &mut w);
        let inv = oracle::inverse(&c);
        // `D`, `C⁻¹` on every block of the state.
        let mut d = vec![0.0; m * m];
        for b in 0..s.p + 1 {
            for i in 0..r {
                for j in 0..r {
                    d[(b * r + i) * m + b * r + j] = inv[i * r + j];
                }
            }
        }
        let moved: Vec<Row> = data
            .iter()
            .map(|row| {
                let about: Vec<f64> = (0..m).map(|i| row.a[i] - delta[i % r]).collect();
                Row {
                    a: (0..m)
                        .map(|i| (0..m).map(|j| d[i * m + j] * about[j]).sum())
                        .collect(),
                    p: oracle::congruence(&transpose(&d, m, m), &row.p),
                    ..row.clone()
                }
            })
            .collect();
        let want = definition(&s, &moved);
        close(&stats.aa, &want.aa, 1e-8, &format!("{s:?}: S"));
        close(&stats.fbar, &want.fbar, 1e-8, "fbar");
        close(&stats.cyf, &want.cyf, 1e-8, "C");
        close(&stats.gff, &want.gff, 1e-8, "G");
        close(&stats.ybar, &want.ybar, 1e-8, "ybar");
        close(&stats.myy, &want.myy, 1e-8, "M");
        close(&stats.vi, &want.vi, 1e-12, "V");
        let held: Vec<f64> = (0..s.n)
            .map(|i| {
                if s.intercept && before.sqi[i] > before.lev[i] * before.vi[i] {
                    before.rss[i]
                } else {
                    before.rss[i].min(before.myy[i])
                }
            })
            .collect();
        close(&stats.rss, &held, 1e-12, "R");
        assert_eq!(
            (stats.sq, &stats.sqi, &stats.lev),
            (before.sq, &before.sqi, &before.lev)
        );
    }
}

/// `f ← f − δ` in every sum: the sums of the rows with `δ` taken off.
#[test]
fn a_shift_is_the_sums_of_the_shifted_rows() {
    let mut g = Rng(crate::SplitMix64::new(6));
    let s = Shape::new(3, 2, 2, true);
    let data = rows(&mut g, &s, 40);
    let delta = [0.75, -1.5];
    let mut got = added(&s, &data);
    got.shift(&s, &delta);
    let moved: Vec<Row> = data
        .iter()
        .map(|row| Row {
            a: (0..s.m).map(|i| row.a[i] - delta[i % s.r]).collect(),
            ..row.clone()
        })
        .collect();
    let want = definition(&s, &moved);
    close(&got.aa, &want.aa, 1e-9, "S");
    close(&got.fbar, &want.fbar, 1e-9, "fbar");
    close(&got.cyf, &want.cyf, 1e-9, "C");
    close(&got.gff, &want.gff, 1e-9, "G");
    close(&got.myy, &want.myy, 1e-9, "M");
    close(&got.ybar, &want.ybar, 1e-9, "ybar");
    close(&got.vi, &want.vi, 1e-12, "V_i");
}

/// A random lower triangle with a positive diagonal.
fn lower(g: &mut Rng, r: usize) -> Vec<f64> {
    let mut c = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..i {
            c[i * r + j] = 0.7 * g.u();
        }
        c[i * r + i] = 1.2 + 0.5 * g.u();
    }
    c
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .flat_map(|j| (0..rows).map(move |i| (i, j)))
        .map(|(i, j)| a[i * cols + j])
        .collect()
}

/// The factors' change of coordinates `f ← C⁻¹ f` on a matrix's rows and
/// columns, on the VAR's right and on a packed Gram, each against the matrix
/// product.
#[test]
fn a_rotation_is_its_matrix_product() {
    let mut g = Rng(crate::SplitMix64::new(7));
    for r in 1..=7 {
        for blocks in [1, 3] {
            let c = lower(&mut g, r);
            let mut rot = Rotation::default();
            rot.set(&c, r);
            let inv = oracle::inverse(&c);
            close(&rot.inv, &inv, 1e-9, "C⁻¹");
            assert_eq!(rot.c(), c.as_slice());
            // `D` on rows 2.. of a matrix of 3 columns more than blocks.
            let off = 2;
            let (rows, cols) = (off + blocks * r + 1, 5);
            let x: Vec<f64> = (0..rows * cols).map(|_| g.u()).collect();
            let mut got = x.clone();
            rot.left(&mut got, rows, cols, off, blocks);
            let mut want = x.clone();
            for b in 0..blocks {
                for i in 0..r {
                    for k in 0..cols {
                        want[(off + b * r + i) * cols + k] = (0..r)
                            .map(|l| inv[i * r + l] * x[(off + b * r + l) * cols + k])
                            .sum();
                    }
                }
            }
            close(&got, &want, 1e-9, &format!("left r {r}"));
            // `X Dᵀ`, segments of each row by `C⁻¹`.
            let (rows, cols) = (4, off + blocks * r + 2);
            let x: Vec<f64> = (0..rows * cols).map(|_| g.u()).collect();
            let segment = |x: &[f64], f: &dyn Fn(usize, &[f64]) -> f64| {
                let mut out = x.to_vec();
                for row in 0..rows {
                    for b in 0..blocks {
                        let at = row * cols + off + b * r;
                        let seg = x[at..at + r].to_vec();
                        for i in 0..r {
                            out[at + i] = f(i, &seg);
                        }
                    }
                }
                out
            };
            let mut got = x.clone();
            rot.right(&mut got, rows, cols, off, blocks);
            let want = segment(&x, &|i, seg| (0..r).map(|l| inv[i * r + l] * seg[l]).sum());
            close(&got, &want, 1e-9, &format!("right r {r}"));
            // `X D⁻¹`: each segment by `Cᵀ`.
            let mut got = x.clone();
            rot.right_c(&mut got, rows, cols, off, blocks);
            let want = segment(&x, &|i, seg| (0..r).map(|l| c[l * r + i] * seg[l]).sum());
            close(&got, &want, 1e-9, &format!("right_c r {r}"));
            // `C⁻¹ G C⁻ᵀ` of packed triangles.
            let grams: Vec<Vec<f64>> = (0..3).map(|_| cov(&mut g, r)).collect();
            let pack = |a: &[f64]| -> Vec<f64> {
                (0..r)
                    .flat_map(|i| (0..=i).map(move |j| (i, j)))
                    .map(|(i, j)| a[i * r + j])
                    .collect()
            };
            let mut packed: Vec<f64> = grams.iter().flat_map(|a| pack(a)).collect();
            rot.gram(&mut packed);
            let want: Vec<f64> = grams
                .iter()
                .flat_map(|a| pack(&oracle::congruence(&transpose(&inv, r, r), a)))
                .collect();
            close(&packed, &want, 1e-9, &format!("gram r {r}"));
        }
    }
}

/// `G x = b` solved for a packed lower triangle, by the pivot rule of
/// `lin::chol`: refused, `b` untouched, where a pivot fails.
#[test]
fn a_packed_solve_is_the_oracles_or_refused() {
    let mut g = Rng(crate::SplitMix64::new(8));
    let pack = |a: &[f64], r: usize| -> Vec<f64> {
        (0..r)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * r + j])
            .collect()
    };
    for r in 1..=7 {
        let a = cov(&mut g, r);
        let b: Vec<f64> = (0..r).map(|_| g.u()).collect();
        let (packed, mut l) = (pack(&a, r), vec![0.0; tri(r)]);
        let mut x = b.clone();
        assert!(solve_packed(r, &packed, &mut l, &mut x), "{r}");
        close(&x, &oracle::solve(&a, &b), 1e-9, &format!("solve r {r}"));
    }
    // The pivot's floor is a share of its own diagonal: a matrix of any
    // size is solved.
    for scale in [1e-6, 1e6] {
        let a: Vec<f64> = cov(&mut g, 3).iter().map(|v| v * scale).collect();
        let b = vec![1.0, -2.0, 0.5];
        let (mut l, mut x) = (vec![0.0; tri(3)], b.clone());
        assert!(solve_packed(3, &pack(&a, 3), &mut l, &mut x), "{scale}");
        close(&x, &oracle::solve(&a, &b), 1e-9, &format!("scale {scale}"));
    }
    let refused = |packed: &[f64], r: usize| {
        let mut l = vec![0.0; tri(r)];
        let mut b = vec![1.0; r];
        let ok = solve_packed(r, packed, &mut l, &mut b);
        assert_eq!(b, vec![1.0; r], "b is left");
        !ok
    };
    // A zero or negative diagonal, a matrix of rank 1, NaN and infinity.
    assert!(refused(&[0.0], 1));
    assert!(refused(&[-1.0], 1));
    assert!(refused(&[1.0, 2.0, 4.0], 2));
    assert!(refused(&[f64::NAN], 1));
    assert!(refused(&[f64::INFINITY], 1));
    // A pivot of exactly the floor's share of its diagonal is refused, one
    // above it is not.
    let (s, b) = (0.156_421_542_385_487_56, 0.395_501_633_839_666_2);
    assert_eq!(s - b * b, lin::PIVOT_FLOOR * s);
    assert!(refused(&[1.0, b, s], 2));
    let mut l = vec![0.0; 3];
    let mut x = vec![1.0, 1.0];
    assert!(solve_packed(2, &[1.0, b, s * (1.0 + 1e-6)], &mut l, &mut x));
}
