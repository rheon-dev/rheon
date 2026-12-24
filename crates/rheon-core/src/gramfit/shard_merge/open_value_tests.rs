//! The values an open merge rounds from its exact sums, against the pooled
//! moments of all the rows written out.

use super::*;

/// `n` rows of three columns with different means and spreads.
fn rows(n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut g = crate::SplitMix64::new(seed);
    let mut unit = move || ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (0..n)
        .map(|_| {
            let f = unit() - 0.5;
            [
                10.0 + f + unit(),
                -3.0 + 2.0 * f + unit() - 0.5,
                unit() * 4.0,
            ]
        })
        .collect()
}

fn state(rows: &[[f64; 3]]) -> EwCov {
    let mut cov = EwCov::new(3);
    for x in rows {
        cov.update(x, 1.0, 1.0);
    }
    cov
}

/// The mean and the co-moments `Σ (x_i − m_i)(x_j − m_j) / n` of `rows`.
fn pooled(rows: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len() as f64;
    let mean: Vec<f64> = (0..3)
        .map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / n)
        .collect();
    let mut c = Vec::new();
    for i in 0..3 {
        for j in 0..=i {
            c.push(
                rows.iter()
                    .map(|r| (r[i] - mean[i]) * (r[j] - mean[j]))
                    .sum::<f64>()
                    / n,
            );
        }
    }
    (mean, c)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-13 * b.abs().max(1.0)
}

/// Merged shards' weight, squared-weight sum, means and co-moments are those
/// of all their rows: the packed lower triangle in the order (0,0), (1,0),
/// (1,1), (2,0), and so on, the mean in two parts.
#[test]
fn a_merges_moments_are_those_of_all_the_rows() {
    let all = rows(31, 7);
    let (a, b) = all.split_at(12);
    let (x, y) = (state(a), state(b));
    let open = OpenEwCov::merge_all(&[
        &OpenEwCov::of_ewcov(&x).unwrap(),
        &OpenEwCov::of_ewcov(&y).unwrap(),
    ])
    .unwrap();
    let (w, q, hi, lo, c) = open.moments();
    let (mean, cross) = pooled(&all);
    assert_eq!(w, 31.0);
    assert_eq!(q, Some(31.0));
    assert_eq!((hi.len(), lo.len(), c.len()), (3, 3, 6));
    for i in 0..3 {
        assert!(close(hi[i] + lo[i], mean[i]), "{i}: {} {}", hi[i], mean[i]);
        assert!(lo[i].abs() <= f64::EPSILON * hi[i].abs(), "{i}: {}", lo[i]);
    }
    for (k, (got, want)) in c.iter().zip(&cross).enumerate() {
        assert!(close(*got, *want), "slot {k}: {got} vs {want}");
    }
    // A diagonal state keeps the variances, one slot a column.
    let diag = |rows: &[[f64; 3]]| {
        let mut d = EwCovDiag::with_precision_prior(3, 1e-2).unwrap();
        for r in rows {
            d.update(r, 1.0, 1.0);
        }
        OpenEwCov::of_ewcov_diag(&d).unwrap()
    };
    let (_, _, hi_d, _, v) = OpenEwCov::merge_all(&[&diag(a), &diag(b)])
        .unwrap()
        .moments();
    assert_eq!(v.len(), 3);
    for i in 0..3 {
        assert!(close(hi_d[i], mean[i]));
        let want = cross[i * (i + 3) / 2];
        assert!(close(v[i], want), "{i}: {} vs {want}", v[i]);
    }
}

/// A merge of states with no rows has no moments: zeros of the state's
/// shape.
#[test]
fn a_merge_without_weight_has_zero_moments() {
    let empty = OpenEwCov::of_ewcov(&EwCov::new(3)).unwrap();
    let (w, q, hi, lo, c) = OpenEwCov::merge_all(&[&empty, &empty]).unwrap().moments();
    assert_eq!((w, q), (0.0, Some(0.0)));
    assert_eq!((hi, lo, c), (vec![0.0; 3], vec![0.0; 3], vec![0.0; 6]));
}
