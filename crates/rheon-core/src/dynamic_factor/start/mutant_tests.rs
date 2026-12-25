//! The start against its definitions: the buffer and its schedule, each
//! series' weighted moments, the span check, the principal components, the
//! E-step against the conditioning of one joint Gaussian, the smoother's gain
//! and the test that accepts a fit.

#![allow(clippy::needless_range_loop)]

use super::*;
use crate::oracle;

/// A seeded standard normal stream (Philox words through `ppnd16`).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 += 1;
        crate::philox::normal(crate::philox::philox4x64([self.0, 0, 0, 0], [977, 3])[0])
    }
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} against {want}"
    );
}

/// A row of the buffer: weight, decay, break, the series.
fn flat(rows: &[(f64, f64, bool, Vec<f64>)]) -> Vec<f64> {
    let mut out = Vec::new();
    for (w, f, brk, y) in rows {
        out.extend([*w, *f, f64::from(u8::from(*brk))]);
        out.extend(y);
    }
    out
}

/// `ω_t = w_t · Π_{u > t} f_u`.
fn omega_of(rows: &[(f64, f64, bool, Vec<f64>)]) -> Vec<f64> {
    (0..rows.len())
        .map(|t| rows[t].0 * rows[t + 1..].iter().map(|r| r.1).product::<f64>())
        .collect()
}

#[test]
fn each_hold_names_its_reason() {
    for (held, reason) in [
        (Held::Buffering, Reason::WarmRows),
        (Held::NotIdentified, Reason::NotIdentified),
        (Held::NotConverged, Reason::NotConverged),
        (Held::OnBound, Reason::OnBound),
        (Held::FittedExactly, Reason::SeriesFittedExactly),
    ] {
        assert_eq!(held.reason(), reason);
    }
}

/// The first try wants Kish's count past `max(q + 1, r p + 1)`.
#[test]
fn the_first_try_wants_more_rows_than_one_equation_has_parameters() {
    // (n, r, p, intercept) -> q + 1, r p + 1.
    for (n, r, p, intercept, want) in [
        (5, 2, 1, true, 4.0),
        (5, 2, 1, false, 3.0),
        (6, 1, 4, false, 5.0),
        (6, 2, 3, true, 7.0),
        (9, 4, 1, true, 6.0),
    ] {
        let s = Shape::new(n, r, p, intercept);
        assert_eq!(min_kish(&s), want, "{n} {r} {p} {intercept}");
        assert_eq!(min_rows(&s), want as usize + 1);
    }
}

/// The buffer keeps the last `cap` rows, a break mark going to the first row
/// after the break, and the decayed `Σw` and `Σw²`.
#[test]
fn the_buffer_keeps_the_last_rows_and_their_sums() {
    let s = Shape::new(2, 1, 1, true);
    let mut start = Start::new();
    let mut held: Vec<(f64, f64, bool, Vec<f64>)> = Vec::new();
    let (mut sw, mut sw2) = (0.0, 0.0);
    for i in 0..9 {
        let brk = i == 2 || i == 6;
        start.brk = brk;
        let (w, f) = (1.0 + 0.5 * f64::from(i % 3), 1.0 - 0.1 * f64::from(i % 2));
        let y = vec![f64::from(i), if i == 4 { f64::NAN } else { -f64::from(i) }];
        start.push(&s, &y, w, f, 4);
        assert!(!start.brk);
        held.push((w, f, brk, y));
        if held.len() > 4 {
            held.remove(0);
        }
        sw = f * sw + w;
        sw2 = f * f * sw2 + w * w;
        assert_eq!(start.len(&s), held.len(), "row {i}");
        let want = flat(&held);
        let got: Vec<f64> = start.rows.iter().copied().collect();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.to_bits(), w.to_bits(), "row {i}");
        }
        assert_eq!(start.seen, u64::from(i as u32) + 1);
        close(start.sw, sw, 1e-15, "sw");
        close(start.sw2, sw2, 1e-15, "sw2");
    }
    // A cap of 0 holds the row just pushed.
    start.push(&s, &[1.0, 1.0], 1.0, 1.0, 0);
    assert_eq!(start.len(&s), 1);
}

/// A try is due once Kish's count passes `min_kish`, and after a try at
/// each doubling of the rows seen.
#[test]
fn a_try_is_due_at_kish_and_then_at_each_doubling() {
    let s = Shape::new(2, 1, 1, true);
    assert_eq!(min_kish(&s), 3.0);
    let mut start = Start::new();
    let y = [1.0, 2.0];
    for i in 1..=3 {
        assert!(!start.push(&s, &y, 1.0, 1.0, 100), "row {i}");
    }
    assert!(start.push(&s, &y, 1.0, 1.0, 100), "Kish 4 passes 3");
    assert!(start.attempt(&s).is_none(), "a constant panel");
    assert_eq!((start.tries, start.next_try), (1, 8));
    assert_eq!(start.held, Held::NotIdentified);
    for i in 5..=7 {
        assert!(!start.push(&s, &y, 1.0, 1.0, 100), "row {i}");
    }
    assert!(start.push(&s, &y, 1.0, 1.0, 100), "row 8");
    // Weights whose squares are nothing have no Kish count.
    let mut tiny = Start::new();
    for i in 0..5 {
        assert!(!tiny.push(&s, &y, 1e-162, 1.0, 100), "row {i}");
    }
    assert_eq!(tiny.sw2, 0.0);
}

/// Modified Gram-Schmidt: orthonormal columns spanning the same nested
/// spaces, `R = Qᵀ V` upper triangular with a positive diagonal.
#[test]
fn the_columns_are_made_orthonormal_in_order() {
    let (n, k) = (5usize, 3usize);
    let mut d = Draws(3);
    let v: Vec<f64> = (0..n * k).map(|_| d.next()).collect();
    let mut q = v.clone();
    assert!(orthonormalize(&mut q, n, k));
    let dot = |a: &[f64], i: usize, b: &[f64], j: usize| -> f64 {
        (0..n).map(|t| a[t * k + i] * b[t * k + j]).sum()
    };
    for i in 0..k {
        for j in 0..k {
            close(dot(&q, i, &q, j), f64::from(u8::from(i == j)), 1e-12, "QtQ");
        }
    }
    for j in 0..k {
        for i in 0..k {
            let rij = dot(&q, i, &v, j);
            if i > j {
                close(rij, 0.0, 1e-12, "R below");
            } else if i == j {
                assert!(rij > 0.0);
            }
        }
        for t in 0..n {
            let back: f64 = (0..=j).map(|i| q[t * k + i] * dot(&q, i, &v, j)).sum();
            close(back, v[t * k + j], 1e-12, "QR");
        }
    }
    // A column in the span of the ones before has no length left, and one
    // past the doubles has no norm.
    let mut dependent = vec![1.0, 2.0, 0.0, 0.0];
    assert!(!orthonormalize(&mut dependent, 2, 2));
    let mut zero = vec![0.0, 1.0, 0.0, 1.0];
    assert!(!orthonormalize(&mut zero, 2, 2));
    let mut huge = vec![f64::MAX, f64::MAX];
    assert!(!orthonormalize(&mut huge, 2, 1));
}

/// Each series' weighted mean and standard deviation over the rows that
/// observe it.
#[test]
fn the_moments_are_of_each_series_observed_rows() {
    let omega = [1.0, 2.0, 0.5, 4.0, 1.5];
    let ys = [
        [1e9 + 1.0, 5.0],
        [1e9 + 2.0, f64::NAN],
        [f64::NAN, 9.0],
        [1e9 + 4.0, 2.0],
        [1e9 + 3.0, 7.0],
    ];
    let rows: Vec<(f64, f64, bool, Vec<f64>)> =
        ys.iter().map(|y| (1.0, 1.0, false, y.to_vec())).collect();
    let flat_rows = flat(&rows);
    for intercept in [true, false] {
        let s = Shape::new(2, 1, 1, intercept);
        let (means, sds) = moments(&s, &flat_rows, &omega).unwrap();
        for i in 0..2 {
            // The level taken off by hand, as the reference.
            let level = if i == 0 { 1e9 } else { 0.0 };
            let seen: Vec<(f64, f64)> = ys
                .iter()
                .zip(&omega)
                .filter(|(y, _)| !y[i].is_nan())
                .map(|(y, &w)| (y[i] - level, w))
                .collect();
            let w: f64 = seen.iter().map(|p| p.1).sum();
            let mean = seen.iter().map(|p| p.0 * p.1).sum::<f64>() / w;
            let want_mean = if intercept { mean + level } else { 0.0 };
            let centre = if intercept { mean } else { -level };
            let var = seen
                .iter()
                .map(|p| p.1 * (p.0 - centre) * (p.0 - centre))
                .sum::<f64>()
                / w;
            close(means[i], want_mean, 1e-15, "mean");
            close(sds[i], var.sqrt(), 1e-7, "sd");
        }
    }
    let s = Shape::new(2, 1, 1, true);
    let none = flat(&[(1.0, 1.0, false, vec![1.0, f64::NAN])]);
    assert!(moments(&s, &none, &[1.0]).is_none(), "no row of series 2");
    let constant = flat(&[
        (1.0, 1.0, false, vec![1.0, 3.0]),
        (1.0, 1.0, false, vec![2.0, 3.0]),
    ]);
    assert!(moments(&s, &constant, &[1.0, 1.0]).is_none(), "no spread");
}

/// The null is each series normal at its weighted mean and variance,
/// independent of the rest.
#[test]
fn the_null_is_independent_normals() {
    let s = Shape::new(3, 1, 1, true);
    let omega = [0.5, 2.0, 1.25, 3.0];
    let ys = [
        [1.0, 2.0, -1.0],
        [0.5, f64::NAN, 3.0],
        [-2.0, 1.0, f64::NAN],
        [4.0, -1.0, 0.0],
    ];
    let rows: Vec<(f64, f64, bool, Vec<f64>)> =
        ys.iter().map(|y| (1.0, 1.0, false, y.to_vec())).collect();
    let (means, sds) = ([0.5, 0.25, -0.5], [1.5, 0.75, 2.0]);
    let mut want = 0.0;
    for (t, y) in ys.iter().enumerate() {
        for i in 0..3 {
            if !y[i].is_nan() {
                want +=
                    omega[t] * oracle::gaussian_log_density(&[sds[i] * sds[i]], &[y[i] - means[i]]);
            }
        }
    }
    close(
        null_loglik(&s, &flat(&rows), &omega, &means, &sds),
        want,
        1e-12,
        "null",
    );
}

/// The buffer spans every series when its standardized Gram is definite: a
/// series that is a line of the others is not spanned, a row of no weight
/// spans nothing, and a value not observed counts as 0.
#[test]
fn the_rows_span_every_series_or_not() {
    let s = Shape::new(3, 1, 1, true);
    let (means, sds) = ([0.0; 3], [1.0; 3]);
    let spanned = |ys: &[[f64; 3]], omega: &[f64]| {
        let rows: Vec<(f64, f64, bool, Vec<f64>)> =
            ys.iter().map(|y| (1.0, 1.0, false, y.to_vec())).collect();
        spans(&s, &flat(&rows), omega, &means, &sds)
    };
    let basis = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
    assert!(spanned(&basis, &[1.0; 3]));
    let line = [[1.0, 2.0, 3.0], [0.5, -1.0, -0.5], [2.0, 1.0, 3.0]];
    assert!(!spanned(&line, &[1.0; 3]), "third is the sum of two");
    // The one row that would span it has no weight.
    let mut with = line.to_vec();
    with.push([0.0, 0.0, 1.0]);
    assert!(spanned(&with, &[1.0; 4]));
    assert!(!spanned(&with, &[1.0, 1.0, 1.0, 0.0]));
    // A value not observed counts as 0, which breaks the line.
    let holed = [[1.0, 2.0, 3.0], [0.5, -1.0, -0.5], [2.0, 1.0, f64::NAN]];
    assert!(spanned(&holed, &[1.0; 3]));
    // A first series at its mean in a row still counts that row for the rest.
    let zero_first = [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0]];
    assert!(spanned(&zero_first, &[1.0; 3]));
}

/// The rows of a model with strong factors, `r = 2`, its series' levels and
/// scales apart, a break in the middle, weights and decays of their own.
fn panel(n: usize, b: usize, seed: u64, noise: f64) -> Vec<(f64, f64, bool, Vec<f64>)> {
    let mut d = Draws(seed);
    let load: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let a = 1.0 + 0.3 * d.next();
            let c = if i % 2 == 0 { 1.0 } else { -1.0 } * (0.6 + 0.2 * d.next());
            [a, c]
        })
        .collect();
    let (mut f0, mut f1) = (0.0, 0.0);
    (0..b)
        .map(|t| {
            f0 = 0.7 * f0 + d.next();
            f1 = 0.3 * f1 + 0.6 * d.next();
            let y = (0..n)
                .map(|i| {
                    let v = 3.0 * i as f64
                        + (1.0 + 0.2 * i as f64)
                            * (load[i][0] * f0 + load[i][1] * f1 + noise * d.next());
                    if t % 17 == 5 && i == 1 { f64::NAN } else { v }
                })
                .collect();
            let w = 1.0 + 0.5 * (t % 3) as f64;
            let f = if t % 4 == 0 { 0.999 } else { 1.0 };
            (w, f, t == b / 2, y)
        })
        .collect()
}

/// The principal components against faer's eigensolver: the loadings are the
/// leading eigenvectors' span times the factor of their VAR's innovations,
/// the VAR's lags the least squares ones in the same basis, the series'
/// variances what the components leave.
#[test]
fn the_first_parameters_are_the_principal_components() {
    for (n, r, p) in [(5usize, 2usize, 1usize), (5, 2, 2), (7, 3, 1)] {
        check_components(n, r, p);
    }
}

fn check_components(n: usize, r: usize, p: usize) {
    let s = Shape::new(n, r, p, true);
    let mut rows = panel(n, 60, 11, 0.4);
    // A third factor on every third series, where one is asked for.
    if r == 3 {
        let mut d = Draws(77);
        let mut g = 0.0;
        for row in &mut rows {
            g = 0.5 * g + d.next();
            for (i, y) in row.3.iter_mut().enumerate() {
                *y += 3.0 * (1.0 + i as f64) * g * f64::from(u8::from(i % 3 == 0));
            }
        }
    }
    let omega = omega_of(&rows);
    let data = flat(&rows);
    let (means, sds) = moments(&s, &data, &omega).unwrap();
    let got = pca_start(&s, &data, &omega, &means, &sds).unwrap();
    let z: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| {
            (0..n)
                .map(|i| {
                    let y = row.3[i];
                    if y.is_nan() {
                        0.0
                    } else {
                        (y - means[i]) / sds[i]
                    }
                })
                .collect()
        })
        .collect();
    let mut gram = vec![0.0; n * n];
    for (t, zt) in z.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                gram[i * n + j] += omega[t] * zt[i] * zt[j];
            }
        }
    }
    let (values, vectors) = oracle::sym_eigen(&gram);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    assert!(
        values[order[r - 1]] > 1.2 * values[order[r]],
        "the factors stand out"
    );
    // v[i][j]: series i on component j, sign as the eigensolver gives it.
    let v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..r).map(|j| vectors[order[j]][i]).collect())
        .collect();
    let scores: Vec<Vec<f64>> = z
        .iter()
        .map(|zt| {
            (0..r)
                .map(|j| (0..n).map(|i| v[i][j] * zt[i]).sum())
                .collect()
        })
        .collect();
    let rp = r * p;
    let mut sfx = vec![0.0; r * rp];
    let mut sxx = vec![0.0; rp * rp];
    let mut sff = vec![0.0; r * r];
    let mut wsum = 0.0;
    let mut run = 0;
    for t in 0..rows.len() {
        run = if t == 0 || rows[t].2 { 0 } else { run + 1 };
        if run < p {
            continue;
        }
        let x: Vec<f64> = (1..=p).flat_map(|l| scores[t - l].clone()).collect();
        wsum += omega[t];
        for i in 0..r {
            for j in 0..rp {
                sfx[i * rp + j] += omega[t] * scores[t][i] * x[j];
            }
            for j in 0..r {
                sff[i * r + j] += omega[t] * scores[t][i] * scores[t][j];
            }
        }
        for i in 0..rp {
            for j in 0..rp {
                sxx[i * rp + j] += omega[t] * x[i] * x[j];
            }
        }
    }
    // A_F = S_fx S_xx^-1, Σ = (S_ff - A_F S_xf) / Σω.
    let mut af = vec![0.0; r * rp];
    for i in 0..r {
        let row = oracle::solve(&sxx, &sfx[i * rp..(i + 1) * rp]);
        af[i * rp..(i + 1) * rp].copy_from_slice(&row);
    }
    let mut sigma = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            let fit: f64 = (0..rp).map(|k| af[i * rp + k] * sfx[j * rp + k]).sum();
            sigma[i * r + j] = (sff[i * r + j] - fit) / wsum;
        }
    }
    // The model's Λ is diag(sd) V C: Λᵢ Λⱼ = sdᵢ sdⱼ vᵢ Σ vⱼ.
    for i in 0..n {
        for j in 0..n {
            let want: f64 = (0..r)
                .flat_map(|a| (0..r).map(move |b| (a, b)))
                .map(|(a, b)| v[i][a] * sigma[a * r + b] * v[j][b])
                .sum::<f64>()
                * sds[i]
                * sds[j];
            let have: f64 = (0..r)
                .map(|k| got.lam[i * r + k] * got.lam[j * r + k])
                .sum();
            close(have, want, 1e-6, "Λ Λᵀ");
        }
    }
    // C = chol(Σ) is lower triangular, so Λ is V C for the V the model took:
    // the lags in the model's basis are C⁻¹ A_F C, i.e. Λ A = diag(sd) V A_F C.
    // With Λ⁺ = (ΛᵀΛ)⁻¹Λᵀ: diag(sd)⁻¹ Λ Al = V A_F,l C, and V C = diag(sd)⁻¹ Λ.
    let scaled: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..r).map(|k| got.lam[i * r + k] / sds[i]).collect())
        .collect();
    for l in 0..p {
        // Vᵀ scaled = C in the eigensolver's basis (up to the rotation the
        // model's V differs by), so compare V A_F,l Vᵀ scaled with scaled A_l.
        let vt_scaled: Vec<Vec<f64>> = (0..r)
            .map(|a| {
                (0..r)
                    .map(|k| (0..n).map(|i| v[i][a] * scaled[i][k]).sum())
                    .collect()
            })
            .collect();
        for i in 0..n {
            for k in 0..r {
                let want: f64 = (0..r)
                    .flat_map(|a| (0..r).map(move |b| (a, b)))
                    .map(|(a, b)| v[i][a] * af[a * rp + l * r + b] * vt_scaled[b][k])
                    .sum();
                let have: f64 = (0..r)
                    .map(|b| scaled[i][b] * got.tr[b * rp + l * r + k])
                    .sum();
                close(have, want, 1e-6, "lags");
            }
        }
    }
    // The residual variance about the components, relative, times sd².
    for i in 0..n {
        let (mut s2, mut ws) = (0.0, 0.0);
        for (t, row) in rows.iter().enumerate() {
            if row.3[i].is_nan() {
                continue;
            }
            let fit: f64 = (0..r).map(|j| v[i][j] * scores[t][j]).sum();
            s2 += omega[t] * (z[t][i] - fit).powi(2);
            ws += omega[t];
        }
        close(got.s2[i], s2 / ws * sds[i] * sds[i], 1e-6, "variance");
        assert_eq!(got.mu[i].to_bits(), means[i].to_bits());
    }
}

/// Where no row has its lags, the factors are white: `Σ` is the scores' own
/// weighted covariance, and the lags are 0.
#[test]
fn rows_with_no_lags_give_white_factors() {
    let (n, r) = (4usize, 2usize);
    let s = Shape::new(n, r, 1, true);
    let mut rows = panel(n, 24, 5, 0.5);
    for row in &mut rows {
        row.2 = true;
    }
    let omega = omega_of(&rows);
    let data = flat(&rows);
    let (means, sds) = moments(&s, &data, &omega).unwrap();
    let got = pca_start(&s, &data, &omega, &means, &sds).unwrap();
    assert!(got.tr.iter().all(|&a| a == 0.0), "{:?}", got.tr);
    // Λ Λᵀ = diag(sd) P G P diag(sd), P the projector on the leading
    // eigenvectors and G the weighted correlation.
    let mut gram = vec![0.0; n * n];
    for (t, row) in rows.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                let zi = if row.3[i].is_nan() {
                    0.0
                } else {
                    (row.3[i] - means[i]) / sds[i]
                };
                let zj = if row.3[j].is_nan() {
                    0.0
                } else {
                    (row.3[j] - means[j]) / sds[j]
                };
                gram[i * n + j] += omega[t] * zi * zj;
            }
        }
    }
    let total: f64 = omega.iter().sum();
    let (values, vectors) = oracle::sym_eigen(&gram);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    for i in 0..n {
        for j in 0..n {
            let want: f64 = (0..r)
                .map(|k| vectors[order[k]][i] * values[order[k]] / total * vectors[order[k]][j])
                .sum::<f64>()
                * sds[i]
                * sds[j];
            let have: f64 = (0..r)
                .map(|k| got.lam[i * r + k] * got.lam[j * r + k])
                .sum();
            close(have, want, 1e-6, "white Λ Λᵀ");
        }
    }
}

/// The joint Gaussian of the states of every row and of what was observed of
/// them: each run of rows between breaks starts at the stationary
/// covariance, its states `α_t = T α_{t-1} + η`.
struct Joint {
    b: usize,
    m: usize,
    /// Cov(α), `bm x bm`.
    aa: Vec<f64>,
    /// (row, series) of each observed value.
    seen: Vec<(usize, usize)>,
    /// y - μ of each.
    v: Vec<f64>,
    /// H Cov(α), one row per value.
    ya: Vec<Vec<f64>>,
    /// Cov(y).
    yy: Vec<f64>,
}

fn dense_t(s: &Shape, tr: &[f64]) -> Vec<f64> {
    let (m, r, rp) = (s.m, s.r, s.rp());
    let mut t = vec![0.0; m * m];
    for i in 0..r {
        for j in 0..rp {
            t[i * m + j] = tr[i * rp + j];
        }
    }
    for i in 0..rp {
        t[(r + i) * m + i] = 1.0;
    }
    t
}

fn times(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut o = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            o[i * m + j] = (0..m).map(|k| a[i * m + k] * b[k * m + j]).sum();
        }
    }
    o
}

fn transpose(a: &[f64], m: usize) -> Vec<f64> {
    (0..m * m).map(|x| a[(x % m) * m + x / m]).collect()
}

/// `P = T P Tᵀ + Q` by iteration.
fn stationary(s: &Shape, tr: &[f64]) -> Vec<f64> {
    let m = s.m;
    let t = dense_t(s, tr);
    let mut p = vec![0.0; m * m];
    for _ in 0..2000 {
        let mut next = times(&times(&t, &p, m), &transpose(&t, m), m);
        for j in 0..s.r {
            next[j * m + j] += 1.0;
        }
        p = next;
    }
    p
}

fn joint(s: &Shape, prm: &Params, rows: &[(f64, f64, bool, Vec<f64>)]) -> Joint {
    let (m, b) = (s.m, rows.len());
    let t = dense_t(s, &prm.tr);
    let p0 = stationary(s, &prm.tr);
    let mut run = vec![0usize; b];
    for u in 1..b {
        run[u] = run[u - 1] + usize::from(rows[u].2);
    }
    let mut aa = vec![0.0; b * m * b * m];
    for u in 0..b {
        // Cov(α_w, α_u) = T^{w-u} P0 for w >= u in one run.
        let mut block = p0.clone();
        for w in u..b {
            if run[w] != run[u] {
                break;
            }
            for i in 0..m {
                for j in 0..m {
                    aa[(w * m + i) * b * m + u * m + j] = block[i * m + j];
                    aa[(u * m + j) * b * m + w * m + i] = block[i * m + j];
                }
            }
            block = times(&t, &block, m);
        }
    }
    let seen: Vec<(usize, usize)> = (0..b)
        .flat_map(|u| (0..s.n).map(move |i| (u, i)))
        .filter(|&(u, i)| !rows[u].3[i].is_nan())
        .collect();
    let v: Vec<f64> = seen
        .iter()
        .map(|&(u, i)| rows[u].3[i] - prm.mu[i])
        .collect();
    let ya: Vec<Vec<f64>> = seen
        .iter()
        .map(|&(u, i)| {
            (0..b * m)
                .map(|col| {
                    (0..s.r)
                        .map(|j| prm.lam[i * s.r + j] * aa[(u * m + j) * b * m + col])
                        .sum()
                })
                .collect()
        })
        .collect();
    let k = seen.len();
    let mut yy = vec![0.0; k * k];
    for (x, &(u, i)) in seen.iter().enumerate() {
        for (z, &(w, h)) in seen.iter().enumerate() {
            yy[x * k + z] = (0..s.r)
                .map(|j| ya[x][w * m + j] * prm.lam[h * s.r + j])
                .sum::<f64>()
                + if x == z { prm.s2[i] } else { 0.0 };
            let _ = (u, h);
        }
    }
    Joint {
        b,
        m,
        aa,
        seen,
        v,
        ya,
        yy,
    }
}

impl Joint {
    /// The log density of the values up to row `rows`, exclusive.
    fn log_density_before(&self, rows: usize) -> f64 {
        let k = self.seen.iter().filter(|&&(u, _)| u < rows).count();
        let full = self.seen.len();
        if k == 0 {
            return 0.0;
        }
        let cov: Vec<f64> = (0..k)
            .flat_map(|x| (0..k).map(move |z| (x, z)))
            .map(|(x, z)| self.yy[x * full + z])
            .collect();
        oracle::gaussian_log_density(&cov, &self.v[..k])
    }

    /// Each row's log density given the rows before it, at its weight.
    fn weighted_log_likelihood(&self, omega: &[f64]) -> f64 {
        let (mut sum, mut before) = (0.0, 0.0);
        for (u, &w) in omega.iter().enumerate() {
            let through = self.log_density_before(u + 1);
            sum += w * (through - before);
            before = through;
        }
        sum
    }

    /// The mean and covariance of row `u`'s state given every value.
    fn smoothed(&self, u: usize) -> (Vec<f64>, Vec<f64>) {
        let (m, k, n) = (self.m, self.seen.len(), self.b * self.m);
        let cols: Vec<f64> = (0..k)
            .flat_map(|x| (0..m).map(move |i| (x, i)))
            .map(|(x, i)| self.ya[x][u * m + i])
            .collect();
        // W = Σyy⁻¹ Σya_u, k x m.
        let w = oracle::solve_columns(&self.yy, &cols, m);
        let mean: Vec<f64> = (0..m)
            .map(|i| (0..k).map(|x| w[x * m + i] * self.v[x]).sum())
            .collect();
        let cov: Vec<f64> = (0..m)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .map(|(i, j)| {
                self.aa[(u * m + i) * n + u * m + j]
                    - (0..k).map(|x| w[x * m + i] * cols[x * m + j]).sum::<f64>()
            })
            .collect();
        (mean, cov)
    }
}

fn params(s: &Shape) -> Params {
    let mut d = Draws(41);
    let lam = (0..s.n * s.r).map(|_| d.next()).collect();
    let mu = (0..s.n)
        .map(|i| if s.intercept { i as f64 - 1.0 } else { 0.0 })
        .collect();
    let s2 = (0..s.n).map(|i| 0.4 + 0.2 * i as f64).collect();
    let rp = s.rp();
    let mut tr = vec![0.0; s.r * rp];
    for i in 0..s.r {
        for j in 0..rp {
            tr[i * rp + j] = if j == i { 0.5 } else { 0.1 / (1.0 + j as f64) };
        }
    }
    Params { lam, mu, s2, tr }
}

/// The E-step's likelihood is the sum of the rows' predictive log densities
/// at their weights, and its statistics those of the states' means and
/// covariances given every row, as conditioning one joint Gaussian gives
/// them: over a break, series not observed and a row with none.
#[test]
fn the_estep_is_the_joint_gaussians_conditioning() {
    for (p, intercept) in [(1usize, true), (2, false)] {
        check_estep(p, intercept);
    }
}

fn check_estep(p: usize, intercept: bool) {
    let (n, r) = (3usize, 2usize);
    let s = Shape::new(n, r, p, intercept);
    let prm = params(&s);
    let mut rows = panel(n, 9, 7, 0.8);
    rows[4].2 = true;
    rows[2].3[0] = f64::NAN;
    rows[6].3 = vec![f64::NAN; n];
    for (u, row) in rows.iter_mut().enumerate() {
        row.1 = if u % 3 == 0 { 0.9 } else { 1.0 };
    }
    let omega = omega_of(&rows);
    let data = flat(&rows);
    let (ll, stats, a, cov) = estep(&s, &prm, &data, &omega).unwrap();
    let j = joint(&s, &prm, &rows);
    let want_ll = j.weighted_log_likelihood(&omega);
    close(ll, want_ll, 1e-9, "log likelihood");
    let mut want = Stats::new(&s);
    for u in 0..rows.len() {
        let (mean, c) = j.smoothed(u);
        want.add(&s, omega[u], &rows[u].3, &mean, &c, &prm);
    }
    let fields = |st: &Stats| {
        [
            ("aa", st.aa.clone()),
            ("vi", st.vi.clone()),
            ("ybar", st.ybar.clone()),
            ("fbar", st.fbar.clone()),
            ("cyf", st.cyf.clone()),
            ("myy", st.myy.clone()),
            ("gff", st.gff.clone()),
            ("rss", st.rss.clone()),
            ("lev", st.lev.clone()),
            ("sq", vec![st.sq]),
            ("sqi", st.sqi.clone()),
        ]
    };
    for ((name, got), (_, want)) in fields(&stats).iter().zip(&fields(&want)) {
        assert_eq!(got.len(), want.len(), "{name}");
        for (g, w) in got.iter().zip(want) {
            close(*g, *w, 1e-7, name);
        }
    }
    // The pair after the last row is the last state given every row.
    let (mean, c) = j.smoothed(rows.len() - 1);
    for (g, w) in a.iter().zip(&mean) {
        close(*g, *w, 1e-9, "a");
    }
    for (g, w) in cov.iter().zip(&c) {
        close(*g, *w, 1e-9, "P");
    }
}

/// The smoother's gain is `P Tᵀ (T P Tᵀ + Q)⁻¹`, and there is none where
/// the prediction is not definite.
#[test]
fn the_smoother_gain_is_the_regression_on_the_next_state() {
    for p in [1usize, 2] {
        let s = Shape::new(3, 2, p, true);
        let prm = params(&s);
        let m = s.m;
        let mut d = Draws(8);
        let root: Vec<f64> = (0..m * m).map(|_| 0.3 * d.next()).collect();
        let mut cov = times(&root, &transpose(&root, m), m);
        for i in 0..m {
            cov[i * m + i] += 1.0;
        }
        let a: Vec<f64> = (0..m).map(|i| i as f64).collect();
        let t = dense_t(&s, &prm.tr);
        let mut pred = times(&times(&t, &cov, m), &transpose(&t, m), m);
        for j in 0..s.r {
            pred[j * m + j] += 1.0;
        }
        // J = P Tᵀ (P⁻)⁻¹, so (P⁻) Jᵀ = T P.
        let jt = oracle::solve_columns(&pred, &times(&t, &cov, m), m);
        let (mut w, mut g, mut gain) = (Work::default(), Gain::default(), vec![9.0]);
        assert!(smoother_gain(&s, &prm, &a, &cov, &mut w, &mut g, &mut gain));
        for i in 0..m {
            for k in 0..m {
                close(gain[i * m + k], jt[k * m + i], 1e-9, "gain");
            }
        }
        for i in 0..m {
            let want: f64 = (0..m).map(|k| t[i * m + k] * a[k]).sum();
            close(w.a_pred[i], want, 1e-12, "a⁻");
        }
        // With P = -1e9 I the prediction is not definite.
        let bad: Vec<f64> = (0..m * m)
            .map(|x| if x % (m + 1) == 0 { -1e9 } else { 0.0 })
            .collect();
        assert!(!smoother_gain(
            &s, &prm, &a, &bad, &mut w, &mut g, &mut gain
        ));
    }
}

/// The fit's holds before EM: no weight, a series without spread, and a
/// panel that spans too few dimensions, held as fitted exactly once it has
/// rows enough to span them.
#[test]
fn the_holds_before_the_em() {
    let s = Shape::new(3, 1, 1, true);
    let run = |ys: &[[f64; 3]], w: f64| {
        let rows: Vec<(f64, f64, bool, Vec<f64>)> =
            ys.iter().map(|y| (w, 1.0, false, y.to_vec())).collect();
        fit(&s, &flat(&rows), 1, MIN_RESIDUAL_DOF)
            .map(|_| ())
            .unwrap_err()
    };
    let line = |i: i32| {
        let (a, b) = (f64::from(i % 5), f64::from(i % 3));
        [a, b, a + b]
    };
    let many: Vec<[f64; 3]> = (0..40).map(line).collect();
    assert_eq!(run(&many, 0.0), Held::Buffering);
    // Weights whose squares are nothing have no Kish count.
    assert_eq!(run(&many, 1e-170), Held::Buffering);
    // Rows of no weight span nothing: three rows of weight stay too few.
    let mut weighed: Vec<(f64, f64, bool, Vec<f64>)> = many[..8]
        .iter()
        .map(|y| (0.0, 1.0, false, y.to_vec()))
        .collect();
    for row in &mut weighed[1..4] {
        row.0 = 1.0;
    }
    let held = fit(&s, &flat(&weighed), 1, MIN_RESIDUAL_DOF).map(|_| ());
    assert_eq!(held.unwrap_err(), Held::NotIdentified);
    assert_eq!(
        run(&[[1.0, 1.0, 1.0], [2.0, 2.0, 1.0]], 1.0),
        Held::NotIdentified
    );
    // As many rows as n + 1 = 4 with an intercept could span 3 series.
    assert_eq!(run(&many[..4], 1.0), Held::FittedExactly);
    assert_eq!(run(&many[..3], 1.0), Held::NotIdentified);
    assert_eq!(run(&many, 1.0), Held::FittedExactly);
    // Without an intercept 3 rows could span them.
    let s = Shape::new(3, 1, 1, false);
    let rows: Vec<(f64, f64, bool, Vec<f64>)> = many[1..4]
        .iter()
        .map(|y| (1.0, 1.0, false, y.to_vec()))
        .collect();
    let held = fit(&s, &flat(&rows), 1, MIN_RESIDUAL_DOF).map(|_| ());
    assert_eq!(held.unwrap_err(), Held::FittedExactly);
}

/// Every series' residual degrees of freedom, in Kish's rows, must pass the
/// floor: just below the fit's least count it is taken, at it held.
#[test]
fn a_fit_must_leave_every_variance_more_than_the_floor() {
    let s = Shape::new(4, 1, 1, true);
    let rows = panel(4, 90, 23, 0.7);
    let omega = omega_of(&rows);
    let data = flat(&rows);
    let acc = fit(&s, &data, 1, MIN_RESIDUAL_DOF).ok().unwrap();
    let kish = omega.iter().sum::<f64>() / omega.iter().map(|w| w * w).sum::<f64>();
    let least = acc.stats.least_dof() * kish;
    assert!(least > 4.0);
    assert!(fit(&s, &data, 1, least * (1.0 - 1e-12)).is_ok());
    assert_eq!(
        fit(&s, &data, 1, least).map(|_| ()),
        Err(Held::FittedExactly)
    );
}

/// The fit is taken at the level `0.001 / (j (j + 1))` of its `j`-th try
/// against independent series, on `χ²` with `n r − r(r−1)/2 + r² p`
/// degrees of freedom: the test's statistic is twice the gain in weighted log
/// likelihood at Kish's count.
#[test]
fn the_fit_is_tested_at_its_tries_share_of_the_level() {
    for (n, r, p, seed, noise, len) in [
        (3usize, 1usize, 2usize, 4u64, 1.5, 75usize),
        (4, 2, 1, 9, 1.6, 40),
        (4, 2, 2, 9, 1.6, 35),
    ] {
        check_level(n, r, p, seed, noise, len);
    }
}

fn check_level(n: usize, r: usize, p: usize, seed: u64, noise: f64, start: usize) {
    let s = Shape::new(n, r, p, true);
    // Rows enough to converge, the factors weak enough that the p-value is
    // within reach of a later try's level.
    let mut len = start;
    let (rows, acc) = loop {
        let rows = panel(n, len, seed, noise);
        if let Ok(acc) = fit(&s, &flat(&rows), 1, MIN_RESIDUAL_DOF) {
            break (rows, acc);
        }
        len += 5;
        assert!(len < 400, "no accepted panel");
    };
    let omega = omega_of(&rows);
    let j = joint(&s, &acc.params, &rows);
    let ll = j.weighted_log_likelihood(&omega);
    let (means, sds) = moments(&s, &flat(&rows), &omega).unwrap();
    let ll0 = null_loglik(&s, &flat(&rows), &omega, &means, &sds);
    let kish = omega.iter().sum::<f64>() / omega.iter().map(|w| w * w).sum::<f64>();
    let stat = 2.0 * (ll - ll0) * kish;
    let df = (n * r) as f64 - (r * (r - 1)) as f64 / 2.0 + (r * r * p) as f64;
    let pvalue = crate::special::chi2_sf(stat, df);
    // The last try whose level still takes it.
    let mut j_ok = 1u32;
    while 0.001 / (f64::from(j_ok + 1) * f64::from(j_ok + 2)) >= pvalue {
        j_ok += 1;
        assert!(
            j_ok < 1_000_000,
            "the p-value {pvalue:e} is too small to test"
        );
    }
    // Late enough that the levels of two tries are close.
    assert!(j_ok > 20, "j {j_ok}");
    let data = flat(&rows);
    assert!(fit(&s, &data, j_ok, MIN_RESIDUAL_DOF).is_ok(), "j {j_ok}");
    assert_eq!(
        fit(&s, &data, j_ok + 1, MIN_RESIDUAL_DOF).map(|_| ()),
        Err(Held::NotIdentified),
        "j {j_ok} + 1, p {pvalue:e}"
    );
}

/// The rows are standardized before their Gram: series of any scale span, one
/// of values about 1e-200 as one of values about 1.
#[test]
fn the_span_is_of_the_standardized_rows() {
    let s = Shape::new(2, 1, 1, true);
    let rows: Vec<(f64, f64, bool, Vec<f64>)> = [[3.0, 5.0], [4.0, 5.0], [3.0, 7.0]]
        .iter()
        .map(|y: &[f64; 2]| (1.0, 1.0, false, vec![y[0] * 1e-200, y[1] * 1e-200]))
        .collect();
    let (means, sds) = ([3e-200, 5e-200], [1e-200, 2e-200]);
    assert!(spans(&s, &flat(&rows), &[1.0; 3], &means, &sds));
}

/// The subspace iteration starts from a basis on every series: series that
/// load nothing, the first two here and exactly uncorrelated with the rest,
/// carry no loading, whereas a basis on them alone would stay on them.
#[test]
fn series_apart_from_the_factors_carry_no_loading() {
    // Columns of the 8 x 8 Hadamard matrix: mean 0, orthogonal to each other.
    let h = |c: usize, t: usize| {
        if (c & t).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    // An odd and an even number of series.
    for (r, extra) in [(1usize, true), (1, false), (2, false)] {
        let n = 2 + 2 * r + usize::from(extra);
        let s = Shape::new(n, r, 1, true);
        let rows: Vec<(f64, f64, bool, Vec<f64>)> = (0..8)
            .map(|t| {
                let mut y = vec![h(1, t), h(2, t)];
                for f in 0..r {
                    let shared = h(3 + f, t);
                    y.push(shared + 0.25 * h(5, t) * f64::from(u8::from(f == 0)));
                    y.push(shared + 0.25 * h(6 + f, t));
                }
                if extra {
                    y.push(h(3, t) + 0.25 * h(7, t));
                }
                (1.0, 1.0, true, y)
            })
            .collect();
        let omega = omega_of(&rows);
        let data = flat(&rows);
        let (means, sds) = moments(&s, &data, &omega).unwrap();
        let got = pca_start(&s, &data, &omega, &means, &sds).unwrap();
        for i in 0..n {
            let size: f64 = (0..r).map(|j| got.lam[i * r + j].powi(2)).sum();
            if i < 2 {
                assert!(size < 1e-12, "n {n}, r {r}, series {i}: {size}");
            } else {
                assert!(size > 0.5, "n {n}, r {r}, series {i}: {size}");
            }
        }
    }
}

/// Equally loaded series, some with the sign turned, have their leading
/// component among the sign vectors, which a basis can be orthogonal to: the
/// start finds it for every pattern of 2 to 7 series. Series `i` is
/// `s_i (h1 + h_{2+i}/4)` on Hadamard columns with no row linked to the one
/// before, so the factor is white and `Λ Λᵀ` is `s_i s_j (1 + 1/(16n))`.
#[test]
fn the_start_finds_the_component_of_every_sign_pattern() {
    let h = |c: usize, t: usize| {
        if (c & t).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    for n in 2usize..=7 {
        let s = Shape::new(n, 1, 1, true);
        // s_0 = 1: a pattern and its negative have the same component.
        for pattern in 0..1u32 << (n - 1) {
            let sign = |i: usize| {
                if i > 0 && pattern >> (i - 1) & 1 == 1 {
                    -1.0
                } else {
                    1.0
                }
            };
            let rows: Vec<(f64, f64, bool, Vec<f64>)> = (0..16)
                .map(|t| {
                    let y = (0..n)
                        .map(|i| sign(i) * (h(1, t) + 0.25 * h(2 + i, t)))
                        .collect();
                    (1.0, 1.0, true, y)
                })
                .collect();
            let omega = omega_of(&rows);
            let data = flat(&rows);
            let (means, sds) = moments(&s, &data, &omega).unwrap();
            let got = pca_start(&s, &data, &omega, &means, &sds).unwrap();
            let size = 1.0 + 0.0625 / n as f64;
            for i in 0..n {
                for j in 0..n {
                    let have = got.lam[i] * got.lam[j];
                    let want = sign(i) * sign(j) * size;
                    close(
                        have,
                        want,
                        1e-6,
                        &format!("n {n}, pattern {pattern}: {i} {j}"),
                    );
                }
            }
        }
    }
}

/// The subspace iteration stops once a round moves the subspace no more: with
/// factors that stand out it takes about ten rounds, far short of its cap.
#[test]
fn the_subspace_iteration_stops_once_it_has_converged() {
    let rounds = || SUBSPACE_ROUNDS.with(std::cell::Cell::get);
    for r in [1usize, 2] {
        let s = Shape::new(6, r, 1, true);
        let rows = panel(6, 80, 19, 0.3);
        let omega = omega_of(&rows);
        let data = flat(&rows);
        let (means, sds) = moments(&s, &data, &omega).unwrap();
        let before = rounds();
        pca_start(&s, &data, &omega, &means, &sds).unwrap();
        let taken = rounds() - before;
        assert!((2..200).contains(&taken), "r {r}: {taken} rounds");
    }
}

/// The start is a function of its rows: the same rows give the same first
/// parameters and the same accepted fit, to the bit, loadings' turn and all.
#[test]
fn the_same_rows_give_the_same_start() {
    let s = Shape::new(5, 2, 1, true);
    let rows = panel(5, 80, 11, 0.4);
    let omega = omega_of(&rows);
    let data = flat(&rows);
    let (means, sds) = moments(&s, &data, &omega).unwrap();
    let bits = |p: &Params| -> Vec<u64> {
        [&p.lam, &p.mu, &p.s2, &p.tr]
            .iter()
            .flat_map(|v| v.iter().map(|x| x.to_bits()))
            .collect()
    };
    let first = || bits(&pca_start(&s, &data, &omega, &means, &sds).unwrap());
    assert_eq!(first(), first());
    let accepted = || bits(&fit(&s, &data, 1, MIN_RESIDUAL_DOF).ok().unwrap().params);
    assert_eq!(accepted(), accepted());
}
