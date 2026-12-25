//! The refit rule's leverages, replay statistic and room arithmetic against
//! their definitions, the dense systems solved by faer.

use super::*;

/// `n` rows of `q` features that move apart from one another, row 0 far from
/// the rest, and weights that differ.
fn rows(n: usize, q: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let xs = (0..n)
        .map(|i| {
            let t = i as f64;
            (0..q)
                .map(|j| {
                    let base = (t * (0.37 + 0.23 * j as f64)).sin() + 0.01 * t * j as f64;
                    if i == 0 { 9.0 + j as f64 } else { base }
                })
                .collect()
        })
        .collect();
    let c = (0..n).map(|i| 0.5 + (i % 3) as f64 * 0.25).collect();
    (xs, c)
}

/// `h_i = c_i z_i' (Σ c z z' + P)⁻¹ z_i` over the dense system, `z` the row
/// with a 1 for the intercept where there is one (which the penalty leaves
/// out).
fn hat(xs: &[Vec<f64>], c: &[f64], icpt: bool, pen: &[f64]) -> Vec<f64> {
    let z = |x: &[f64]| -> Vec<f64> {
        icpt.then_some(1.0)
            .into_iter()
            .chain(x.iter().copied())
            .collect()
    };
    let k = z(&xs[0]).len();
    let mut g = vec![0.0; k * k];
    for (x, &ci) in xs.iter().zip(c) {
        let v = z(x);
        for a in 0..k {
            for b in 0..k {
                g[k * a + b] += ci * v[a] * v[b];
            }
        }
    }
    for (j, p) in pen.iter().enumerate() {
        let a = j + usize::from(icpt);
        g[k * a + a] += p;
    }
    xs.iter()
        .zip(c)
        .map(|(x, &ci)| {
            let v = z(x);
            let sol = crate::oracle::solve(&g, &v);
            ci * v.iter().zip(&sol).map(|(a, b)| a * b).sum::<f64>()
        })
        .collect()
}

fn kish(c: &[f64]) -> f64 {
    let s: f64 = c.iter().sum();
    s * s / c.iter().map(|v| v * v).sum::<f64>()
}

fn assert_reads(got: Leverage, h: &[f64], rho: f64, n_kish: f64) {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * b.abs().max(1.0);
    let h_max = h.iter().fold(0.0_f64, |m, &v| m.max(v));
    assert!(close(got.h_max, rho * h_max), "{got:?} {h_max}");
    assert!(close(got.edf, h.iter().sum()), "{got:?}");
    let hi = h.iter().filter(|&&v| rho * v > H_CUT / 2.0).count();
    assert_eq!(got.hi_count, hi);
    assert!(close(got.n_kish, n_kish / rho), "{got:?} {n_kish}");
}

/// With and without an intercept, each leverage is the row's entry of the
/// weighted hat matrix; `rho` multiplies the largest, the count above half
/// the cut and divides the Kish count, and leaves the degrees of freedom.
#[test]
fn leverages_are_the_hat_matrix_diagonal_with_and_without_an_intercept() {
    let (xs, c) = rows(120, 3);
    for icpt in [false, true] {
        for rho in [1.0, 2.5] {
            let got = leverage(120, 3, icpt, |i| &xs[i][..], &c, &[0.0; 3], rho).unwrap();
            let h = hat(&xs, &c, icpt, &[0.0; 3]);
            let above = h.iter().filter(|&&v| rho * v > H_CUT / 2.0).count();
            assert!(above > 0 && above < 120, "a count on each side: {above}");
            assert_reads(got, &h, rho, kish(&c));
        }
    }
}

/// A row of weight 0 carries no leverage and moves no other row's: the read
/// is that of the rows without it.
#[test]
fn a_row_of_no_weight_adds_no_leverage() {
    let (xs, mut c) = rows(50, 2);
    c[7] = 0.0;
    let got = leverage(50, 2, true, |i| &xs[i][..], &c, &[0.0; 2], 1.0).unwrap();
    let h = hat(&xs, &c, true, &[0.0; 2]);
    assert_eq!(h[7], 0.0);
    assert_reads(got, &h, 1.0, kish(&c));
}

/// With no slopes each row's leverage is its share of the weight.
#[test]
fn an_intercept_alone_shares_the_weight() {
    let c = [1.0, 3.0, 4.0];
    let got = leverage(3, 0, true, |_| &[], &c, &[], 1.0).unwrap();
    assert_eq!(got.h_max, 0.5);
    assert_eq!(got.edf, 1.0);
    assert_eq!(got.hi_count, 3);
}

/// Where the features are collinear over the rows, the penalty holds that
/// direction for good and every slope takes it; where one feature is
/// constant, only that slope does.
#[test]
fn the_penalty_is_read_only_where_the_rows_cannot_determine_a_slope() {
    let (one, c) = rows(40, 1);
    let collinear: Vec<Vec<f64>> = one.iter().map(|x| vec![x[0], 2.0 * x[0]]).collect();
    let pen = [0.5, 0.25];
    let got = leverage(40, 2, true, |i| &collinear[i][..], &c, &pen, 1.0).unwrap();
    assert_reads(got, &hat(&collinear, &c, true, &pen), 1.0, kish(&c));
    assert!(leverage(40, 2, true, |i| &collinear[i][..], &c, &[0.0; 2], 1.0).is_none());

    let constant: Vec<Vec<f64>> = one.iter().map(|x| vec![x[0], 5.0]).collect();
    let got = leverage(40, 2, true, |i| &constant[i][..], &c, &[100.0, 1.0], 1.0).unwrap();
    assert_reads(got, &hat(&one, &c, true, &[0.0]), 1.0, kish(&c));
}

/// Weights with no finite positive sum read nothing; a sum of squares that
/// rounds to 0 counts no rows.
#[test]
fn weights_without_a_finite_positive_sum_read_nothing() {
    let xs = [vec![1.0], vec![2.0]];
    let read = |c: &[f64]| leverage(2, 1, true, |i| &xs[i][..], c, &[0.0], 1.0);
    assert!(read(&[f64::INFINITY, 1.0]).is_none());
    assert!(read(&[0.0, 0.0]).is_none());
    assert_eq!(read(&[1e-200, 1e-200]).map(|l| l.n_kish), Some(0.0));
}

/// `L = √(Δ'(G + P)Δ / φ)` with `G` unpacked to its full symmetric form, at
/// three coefficients, the penalty shorter than the fit read as 0 past it.
#[test]
fn the_replay_is_the_gap_in_the_batch_fits_standard_errors() {
    let gram = [4.0, 1.0, 3.0, -0.5, 0.25, 2.0];
    let b = [0.5, -1.0, 2.0];
    let b_rec = [1.5, -0.25, 1.75];
    for pen in [&[0.0, 0.5, 0.75][..], &[0.5][..]] {
        let full = [[4.0, 1.0, -0.5], [1.0, 3.0, 0.25], [-0.5, 0.25, 2.0]];
        let d: Vec<f64> = (0..3).map(|i| b_rec[i] - b[i]).collect();
        let mut q = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                q += d[i] * full[i][j] * d[j];
            }
            q += pen.get(i).copied().unwrap_or(0.0) * d[i] * d[i];
        }
        for phi in [0.25, 1.0, 7.0] {
            let got = replay(&gram, pen, &b_rec, &b, phi);
            let want = (q / phi).sqrt();
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }
    }
    assert_eq!(replay(&gram, &[], &b, &b, 1.0), 0.0);
    // An information that is not positive in that direction reads no gap.
    assert_eq!(replay(&[-1.0], &[], &[2.0], &[1.0], 1.0), 0.0);
}

/// A try that cannot read the statistic does not pass: a `φ` not finite and
/// above 0, a length that does not fit, or an infinite part.
#[test]
fn an_unreadable_replay_is_infinite() {
    let inf = f64::INFINITY;
    for phi in [0.0, -1.0, inf, f64::NAN] {
        assert_eq!(replay(&[1.0], &[0.0], &[2.0], &[1.0], phi), inf, "{phi}");
    }
    assert_eq!(replay(&[1.0], &[0.0], &[2.0, 0.0], &[1.0], 1.0), inf);
    assert_eq!(replay(&[1.0, 0.0], &[0.0], &[2.0], &[1.0], 1.0), inf);
    assert_eq!(replay(&[inf], &[0.0], &[2.0], &[1.0], 1.0), inf);
}

/// The room's arithmetic: the block frozen is a quarter of it, at least 1;
/// frozen sums take their numbers in rows of `width`, rounded up, and none
/// while nothing is frozen; the row midway to the next try is half again.
#[test]
fn the_room_is_counted_in_rows() {
    for (cap, block) in [(0, 1), (1, 1), (4, 1), (8, 2), (103, 25)] {
        assert_eq!(slide_block(cap), block, "{cap}");
    }
    assert_eq!(frozen_rows(0, 100, 5), 0);
    assert_eq!(frozen_rows(1, 100, 5), 20);
    assert_eq!(frozen_rows(7, 101, 5), 21);
    assert_eq!(frozen_rows(1, 3, 0), 3);
    assert_eq!(frozen_rows(1, usize::MAX, 1), u32::MAX);
    assert_eq!(midway(10), 15);
    assert_eq!(midway(u32::MAX), u32::MAX);
}

/// A history is forgotten where its decayed weight is below one of its rows.
#[test]
fn a_history_of_less_than_one_row_is_forgotten() {
    assert!(forgotten(0.9, 1.0));
    assert!(!forgotten(1.0, 1.0));
    assert!(forgotten(2.0, 3.0));
    assert!(!forgotten(f64::NAN, 1.0));
}

/// A try is settled by either rule alone: every leverage at the cut, however
/// few the rows, or at most one row in 20 above half of it.
#[test]
fn either_rule_alone_settles_a_try() {
    let read = |h_max, hi_count| Leverage {
        h_max,
        edf: 3.0,
        hi_count,
        n_kish: 48.0,
    };
    assert!(read(H_CUT, 5).settled(20), "the first alone");
    assert!(read(0.5, 5).settled(100), "the second alone");
    assert!(!read(0.5, 6).settled(100), "neither");
}

/// Only a leverage above half the cut counts as high: 32 rows of one weight
/// sit on the line, 31 above it.
#[test]
fn a_leverage_at_half_the_cut_is_not_high() {
    let read = |n: usize| leverage(n, 0, true, |_| &[], &vec![1.0; n], &[], 1.0).unwrap();
    assert_eq!((read(32).h_max, read(32).hi_count), (H_CUT / 2.0, 0));
    assert_eq!(read(31).hi_count, 31);
}
