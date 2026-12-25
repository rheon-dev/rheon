//! The correlation kernel against its definition on every instruction set a
//! test build has: the lanes are named by their widths, so a set this machine
//! would not pick itself is run too.

use super::*;

/// A lower triangle of side `k` with entries past `±std_i std_j`, so both
/// clamps are met, and a NaN among them.
fn triangle(k: usize) -> LowerTriangle {
    let mut m = LowerTriangle::zeros(k);
    let mut s = 3u64;
    for (n, v) in m.packed_mut().iter_mut().enumerate() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v = ((s >> 11) as f64 / (1u64 << 53) as f64) * 12.0 - 6.0;
        if n % 17 == 5 {
            *v = f64::NAN;
        }
    }
    m
}

/// Features' standard deviations in `[0.5, 2.5)`.
fn deviations(k: usize) -> Vec<f64> {
    (0..k).map(|i| 0.5 + (i as f64 * 0.37) % 2.0).collect()
}

/// `keep·C_ji / (s_i s_j)` clamped to `[-1, 1]`, NaN kept, NaN where a
/// deviation is 0, over the pairs `i < j` row by row.
fn defined(m: &LowerTriangle, k: usize, std: &[f64], keep: Option<f64>) -> Vec<u64> {
    (0..k)
        .flat_map(|i| (i + 1..k).map(move |j| (i, j)))
        .map(|(i, j)| {
            let c = keep.map_or(m.get(k, j, i), |f| f * m.get(k, j, i));
            let d = std[i] * std[j];
            let r = if d > 0.0 {
                (c / d).clamp(-1.0, 1.0)
            } else {
                f64::NAN
            };
            r.to_bits()
        })
        .collect()
}

fn run<S: pulp::Simd>(
    simd: S,
    m: &LowerTriangle,
    k: usize,
    std: &[f64],
    keep: Option<f64>,
) -> Vec<u64> {
    let mut dst = vec![f64::NAN; k * (k - 1) / 2];
    pulp::Simd::vectorize(
        simd,
        UpperRowsCorrLanes {
            c: m.packed(),
            k,
            dst: &mut dst,
            std,
            keep,
        },
    );
    dst.iter().map(|v| v.to_bits()).collect()
}

/// Every width of lanes writes the defined correlations into the pairs'
/// slots, with and without the shrinkage factor, at sides on both sides of
/// the four-row blocks.
#[test]
fn the_correlation_lanes_are_the_definition_on_every_width() {
    for k in 1..=23 {
        let m = triangle(k);
        let std = deviations(k);
        for keep in [None, Some(0.7)] {
            let want = defined(&m, k, &std, keep);
            assert_eq!(
                run(pulp::Scalar, &m, k, &std, keep),
                want,
                "scalar {k} {keep:?}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(v2) = pulp::x86::V2::try_new() {
                    assert_eq!(run(v2, &m, k, &std, keep), want, "2 lanes {k} {keep:?}");
                }
                if let Some(v3) = pulp::x86::V3::try_new() {
                    assert_eq!(run(v3, &m, k, &std, keep), want, "4 lanes {k} {keep:?}");
                }
            }
        }
    }
}

/// The read gives the defined correlations whether it takes the lanes or one
/// pair at a time: below 9 features, a deviation of 0 among them, and an
/// infinite factor.
#[test]
fn the_correlation_read_is_the_definition() {
    for k in [2, 5, 8, 9, 10, 14] {
        let m = triangle(k);
        for keep in [None, Some(0.7), Some(f64::INFINITY)] {
            for zero in [false, true] {
                let mut std = deviations(k);
                if zero {
                    std[k / 2] = 0.0;
                }
                let mut dst = vec![f64::NAN; k * (k - 1) / 2];
                m.upper_rows_corr(k, &mut dst, &std, keep);
                let got: Vec<u64> = dst.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, defined(&m, k, &std, keep), "{k} {keep:?} {zero}");
            }
        }
    }
}

/// The lanes are taken only from 9 features up, with every deviation in
/// range and a finite factor.
#[test]
fn the_lanes_are_taken_for_wide_ordinary_reads() {
    let taken = |k: usize, std0: f64, keep: Option<f64>| {
        let m = triangle(k);
        let mut std = deviations(k);
        std[0] = std0;
        let mut dst = vec![0.0; k * (k - 1) / 2];
        let before = CORR_LANES.with(std::cell::Cell::get);
        m.upper_rows_corr(k, &mut dst, &std, keep);
        CORR_LANES.with(std::cell::Cell::get) - before
    };
    assert_eq!(taken(9, 1.0, None), 1);
    assert_eq!(taken(20, 1.0, Some(0.5)), 1);
    assert_eq!(taken(8, 1.0, None), 0);
    assert_eq!(taken(9, 0.0, None), 0);
    assert_eq!(taken(9, 1e-200, None), 0);
    assert_eq!(taken(9, 1e200, None), 0);
    assert_eq!(taken(9, 1.0, Some(f64::INFINITY)), 0);
}
