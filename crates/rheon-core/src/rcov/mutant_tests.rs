//! The strided realised variances against their sums written out, the
//! repair and the correlation against closed forms, the widths the lagged
//! products are written for, and what a restore leaves as it was.

use super::*;
use crate::OnlineModel as _;

/// Returns of two features with no repeats among their sums.
fn rows(n: usize, k: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|t| {
            (0..k)
                .map(|i| ((t * 7919 + i * 613 + 17) % 101) as f64 / 101.0 - 0.4)
                .collect()
        })
        .collect()
}

fn cfg(k: usize, kind: RcovKind) -> RcovCfg {
    RcovCfg {
        n_features: k,
        kind,
        kernel: "parzen".into(),
        bandwidth: (kind == RcovKind::Kernel).then_some(4),
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(400),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

/// Each offset `o < s` sums the returns in whole blocks of `s` from the
/// `o`-th; the realised variance, the noise estimate `RV/2n` and the
/// quarticity `(n/3)·Σ y⁴` are means over the offsets that completed a
/// block, and the mean count over the same.
#[test]
fn the_strided_sums_are_the_blocks_written_out() {
    let (k, s) = (2usize, 3usize);
    for n in [3usize, 4, 11] {
        let xs = rows(n, k);
        let mut grid = StridedRv::new(k, s);
        for x in &xs {
            grid.push(x);
        }
        let (mut rv, mut noise, mut quart) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        let (mut live, mut counts) = (0.0, 0.0);
        for o in 0..s {
            let blocks: Vec<&[Vec<f64>]> = xs[o..].chunks_exact(s).collect();
            if blocks.is_empty() {
                continue;
            }
            live += 1.0;
            let m = blocks.len() as f64;
            counts += m;
            for i in 0..k {
                let sums: Vec<f64> = blocks
                    .iter()
                    .map(|b| b.iter().map(|x| x[i]).sum::<f64>())
                    .collect();
                let squares: f64 = sums.iter().map(|y| y.powi(2)).sum();
                let fourths: f64 = sums.iter().map(|y| y.powi(4)).sum();
                rv[i] += squares;
                noise[i] += squares / (2.0 * m);
                quart[i] += m / 3.0 * fourths;
            }
        }
        for i in 0..k {
            let got = (grid.mean_rv()[i], grid.noise()[i], grid.quarticity()[i]);
            let want = (rv[i] / live, noise[i] / live, quart[i] / live);
            assert!(
                close(got.0, want.0) && close(got.1, want.1) && close(got.2, want.2),
                "n {n}, feature {i}: {got:?} {want:?}"
            );
        }
        assert!(close(grid.mean_count(), counts / live), "n {n}");
    }
}

/// A grid is of its shape only where every list is.
#[test]
fn a_grid_of_another_shape_is_told() {
    let good = StridedRv::new(2, 3);
    assert!(good.has_shape(2, 3));
    assert!(!good.has_shape(1, 3) && !good.has_shape(2, 2));
    type Edit = fn(&mut StridedRv);
    let edits: [Edit; 4] = [
        |g| g.partial.push(0.0),
        |g| g.rv.push(0.0),
        |g| g.rq.push(0.0),
        |g| g.counts.push(0),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut bad = good.clone();
        edit(&mut bad);
        assert!(!bad.has_shape(2, 3), "{i}");
    }
}

/// The list given back is the one the next row is given, and the spare says
/// its name.
#[test]
fn the_spare_keeps_the_list_given_back() {
    let mut spare = SpareRow::default();
    assert!(spare.zeroed(2).iter().all(|&v| v == 0.0));
    let mut y = Vec::with_capacity(64);
    y.extend_from_slice(&[1.0, 2.0]);
    spare.put_zeroed(y);
    let y = spare.zeroed(3);
    assert_eq!(y, vec![0.0; 3]);
    assert!(y.capacity() >= 64, "{}", y.capacity());
    assert_eq!(format!("{spare:?}"), "SpareRow");
}

/// One return is a block: `plain` reports its outer product.
#[test]
fn one_return_is_a_plain_block() {
    let mut m = Rcov::new(cfg(2, RcovKind::Plain)).unwrap();
    m.step(&[0.5, -2.0], &[], 1.0, 1.0);
    let est = m.estimate();
    assert_eq!(est.n, 1);
    assert_eq!(est.rcov, Some(vec![0.25, -1.0, -1.0, 4.0]));
}

/// `plain` of four features is the sum of the outer products in every pair,
/// and the correlation is each entry over the roots of its variances.
#[test]
fn the_correlation_is_the_covariance_over_its_variances() {
    let k = 4;
    let mut xs = rows(30, k);
    // A feature that follows the first one's opposite, and one that is flat.
    for x in &mut xs {
        x[2] = -x[0] + 0.1 * x[2];
        x[3] = 0.0;
    }
    let mut m = Rcov::new(cfg(k, RcovKind::Plain)).unwrap();
    for x in &xs {
        m.step(x, &[], 1.0, 1.0);
    }
    let est = m.estimate();
    let (cov, corr) = (est.rcov.unwrap(), est.rcorr.unwrap());
    for i in 0..k {
        for j in 0..k {
            let want: f64 = xs.iter().map(|x| x[i] * x[j]).sum();
            assert!(close(cov[i * k + j], want), "{i} {j}: {}", cov[i * k + j]);
            if i == 3 || j == 3 {
                assert!(corr[i * k + j].is_nan(), "{i} {j}");
                continue;
            }
            let sd = |c: usize| xs.iter().map(|x| x[c] * x[c]).sum::<f64>().sqrt();
            let want = want / (sd(i) * sd(j));
            assert!((corr[i * k + j] - want).abs() < 1e-12, "{i} {j}");
        }
    }
    assert!(corr[2] < -0.9, "{}", corr[2]);
}

/// `Q diag(d) Qᵀ` for the reflection `Q = I − 2vvᵀ/vᵀv`, `v = (1, 2, 2)`.
fn reflected(d: [f64; 3]) -> Vec<f64> {
    let v = [1.0, 2.0, 2.0];
    let q = |i: usize, j: usize| f64::from(i == j) - 2.0 * v[i] * v[j] / 9.0;
    let mut out = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[i * 3 + j] = (0..3).map(|c| q(i, c) * d[c] * q(j, c)).sum();
        }
    }
    out
}

/// The repair drops the negative eigenvalues and keeps the rest with their
/// vectors; a matrix with none is left as it stands and says so.
#[test]
fn the_repair_clips_the_negative_eigenvalues() {
    for (d, kept, clipped) in [
        ([5.0, 2.0, -3.0], [5.0, 2.0, 0.0], true),
        ([-1.0, -2.0, -3.0], [0.0, 0.0, 0.0], true),
        ([5.0, 2.0, 0.5], [5.0, 2.0, 0.5], false),
    ] {
        let a = reflected(d);
        let (got, did) = clip_psd(&a, 3).unwrap();
        assert_eq!(did, clipped, "{d:?}");
        for (g, w) in got.iter().zip(reflected(kept)) {
            assert!((g - w).abs() < 1e-12, "{d:?}: {got:?}");
        }
    }
}

/// The model reserves at least its lag sums, `(H + 1)·k²` doubles.
#[test]
fn the_bytes_it_grows_to_hold_the_lag_sums() {
    for (k, h) in [(2usize, 4usize), (10, 50)] {
        let m = Rcov::new(RcovCfg {
            bandwidth: Some(h),
            ..cfg(k, RcovKind::Kernel)
        })
        .unwrap();
        let bytes = m.grown_bytes().unwrap();
        assert!(bytes >= 8 * ((h + 1) * k * k) as u64, "{k} {h}: {bytes}");
    }
}

/// The lagged products of the common widths are taken by loops of that
/// width; the bits are the general loop's, so only the count tells them
/// apart.
#[test]
fn the_common_widths_have_loops_of_their_own() {
    for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 20] {
        let mut m = Rcov::new(cfg(k, RcovKind::Kernel)).unwrap();
        let before = ANY_WIDTH.with(|t| t.get());
        for x in rows(12, k) {
            m.step(&x, &[], 1.0, 1.0);
        }
        let taken = ANY_WIDTH.with(|t| t.get()) - before;
        assert_eq!(taken > 0, k == 9, "{k}: {taken}");
    }
}

/// A restore between any two returns leaves the model as it was, inside a
/// stretch's first returns too.
#[test]
fn a_restore_early_in_a_stretch_changes_nothing() {
    let mut m = Rcov::new(RcovCfg {
        jitter: 3,
        ..cfg(2, RcovKind::Kernel)
    })
    .unwrap();
    for (t, x) in rows(9, 2).iter().enumerate() {
        m.step(x, &[], 1.0, 1.0);
        let back = Rcov::restore(&m.state()).unwrap();
        assert_eq!(back, m, "after {}", t + 1);
    }
}
