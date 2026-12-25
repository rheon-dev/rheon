//! The definiteness test past eight variables, where it factors a copy.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// `L D Lᵀ` for a dense unit lower `L` and the pivots `d`: by Sylvester's
/// law of inertia it is positive definite exactly where every pivot is above
/// 0.
fn with_pivots(d: &[f64], seed: u64) -> Vec<f64> {
    let p = d.len();
    let mut s = seed;
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..i {
            l[i * p + j] = lcg(&mut s);
        }
        l[i * p + i] = 1.0;
    }
    let mut m = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            m[i * p + j] = (0..p).map(|k| l[i * p + k] * d[k] * l[j * p + k]).sum();
        }
    }
    m
}

#[test]
fn a_wide_matrix_is_definite_exactly_where_every_pivot_is_above_0() {
    let mut work = Vec::new();
    for p in [9, 12] {
        for seed in 1..6 {
            for at in [2, p / 2, p - 1] {
                for (pivot, definite) in [(0.02, true), (-0.02, false)] {
                    let mut d = vec![1.0; p];
                    d[at] = pivot;
                    let m = with_pivots(&d, seed);
                    assert_eq!(
                        positive_definite(&m, p, &mut work),
                        definite,
                        "p {p}, seed {seed}, pivot {pivot} at {at}"
                    );
                }
            }
        }
    }
}
