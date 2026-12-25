//! The refit's weighted medians and selection against their definitions.

use super::*;

/// The values of positive weight in order, each with its weight.
fn sorted(a: &[f64], v: &[f64]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = a
        .iter()
        .zip(v)
        .filter(|p| *p.1 > 0.0)
        .map(|(&x, &w)| (x, w))
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// The weighted median: the first value whose running weight reaches half of
/// all of it; NaN with none.
fn median(a: &[f64], v: &[f64]) -> f64 {
    let s = sorted(a, v);
    let half = s.iter().map(|p| p.1).sum::<f64>() / 2.0;
    let mut cum = 0.0;
    for &(x, w) in &s {
        cum += w;
        if cum >= half {
            return x;
        }
    }
    f64::NAN
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Each sign's anchor is its own half's weighted median size over the rows of
/// positive weight; an empty half takes the other's, and with neither both
/// are 1. A size below the smallest normal double anchors nothing.
#[test]
fn each_half_is_anchored_on_its_own_median_size() {
    let resid = [-1.0, -2.0, -3.0, 4.0, 5.0, 0.0, -50.0, 60.0];
    let w = [1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 0.0, 0.0];
    assert_eq!(side_anchors(&resid, &w), (2.0, 4.0));
    // One half alone.
    assert_eq!(side_anchors(&[-7.0, -8.0, -9.0], &[1.0; 3]), (8.0, 8.0));
    assert_eq!(side_anchors(&[7.0, 8.0, 9.0], &[1.0; 3]), (8.0, 8.0));
    assert_eq!(side_anchors(&[0.0, f64::NAN], &[1.0; 2]), (1.0, 1.0));
    assert_eq!(side_anchors(&[], &[]), (1.0, 1.0));
    let tiny = f64::MIN_POSITIVE / 2.0;
    assert_eq!(side_anchors(&[-tiny, 3.0], &[1.0; 2]), (3.0, 3.0));
    assert_eq!(side_anchors(&[-3.0, tiny], &[1.0; 2]), (3.0, 3.0));
    // A weighted half: half of 7 is reached at the third size.
    assert_eq!(
        side_anchors(&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 4.0, 1.0]),
        (3.0, 3.0)
    );
}

/// The median is the definition's, at equal weights and unequal, with ties,
/// rows of weight 0, weights too small to select by, and no rows at all.
#[test]
fn the_median_is_the_first_value_reaching_half_the_weight() {
    let mut g = crate::SplitMix64::new(17);
    let mut e = Vec::new();
    for n in [0usize, 1, 2, 3, 4, 5, 8, 33, 100, 257] {
        for spread in [3u64, 1000] {
            let a: Vec<f64> = (0..n)
                .map(|_| (g.next_u64() % spread) as f64 - 1.0)
                .collect();
            let ones: Vec<f64> = (0..n).map(|_| 1.0).collect();
            let equal: Vec<f64> = (0..n)
                .map(|_| {
                    if g.next_u64().is_multiple_of(4) {
                        0.0
                    } else {
                        0.25
                    }
                })
                .collect();
            let unequal: Vec<f64> = (0..n).map(|_| (g.next_u64() % 5) as f64).collect();
            let small: Vec<f64> = unequal.iter().map(|w| w * 1e-250).collect();
            for (what, v) in [
                ("ones", ones),
                ("equal", equal),
                ("unequal", unequal),
                ("small", small),
            ] {
                let (got, want) = (weighted_median_into(&a, &v, &mut e), median(&a, &v));
                assert!(same(got, want), "n {n}, {what}: {got} vs {want}");
                assert!(same(weighted_median(&a, &v), want), "n {n}, {what}");
            }
        }
    }
}

/// Unequal weights away from the half are decided by the selection, and a
/// weight that falls on the half, or a total too small to select by, by the
/// sorted walk.
#[test]
fn the_selection_decides_away_from_the_half() {
    let paths = |a: &[f64], v: &[f64]| {
        MEDIAN_PATHS.with(|c| c.set([0, 0]));
        let got = weighted_median(a, v);
        assert!(same(got, median(a, v)), "{a:?} {v:?}");
        MEDIAN_PATHS.with(std::cell::Cell::get)
    };
    assert_eq!(paths(&[1.0, 2.0, 3.0], &[1.0, 3.0, 1.0]), [1, 0]);
    // 2 of 4 at the first value.
    assert_eq!(paths(&[1.0, 2.0, 3.0], &[2.0, 1.0, 1.0]), [0, 1]);
    assert_eq!(paths(&[1.0, 2.0, 3.0], &[1e-250, 3e-250, 1e-250]), [0, 1]);
    // Equal weights take neither: they are counted by the rows.
    assert_eq!(paths(&[1.0, 2.0, 3.0], &[2.0; 3]), [0, 0]);
}

/// [`select_or_sort`] finds the key at which the running weight reaches the
/// target, the weights below and up to it and the entries that hold it, every
/// smaller key before them; past all the weight it is the last key.
#[test]
fn a_selection_past_the_weight_is_the_last_key() {
    let mut g = crate::SplitMix64::new(23);
    for n in [1usize, 2, 5, 40, 200] {
        for spread in [3u64, 1000] {
            let entries: Vec<(u64, f64)> = (0..n)
                .map(|_| (g.next_u64() % spread, 1.0 + (g.next_u64() % 3) as f64))
                .collect();
            let total: f64 = entries.iter().map(|p| p.1).sum();
            for target in [
                0.5,
                total / 3.0,
                total / 2.0,
                total,
                total + 1.0,
                2.0 * total,
            ] {
                let mut e = entries.clone();
                let c = select_or_sort(&mut e, target).unwrap();
                let mut by_key = entries.clone();
                by_key.sort_by_key(|p| p.0);
                let mut cum = 0.0;
                let mut key = by_key[n - 1].0;
                for p in &by_key {
                    cum += p.1;
                    if cum >= target {
                        key = p.0;
                        break;
                    }
                }
                let below: f64 = by_key.iter().filter(|p| p.0 < key).map(|p| p.1).sum();
                let held: f64 = by_key.iter().filter(|p| p.0 == key).map(|p| p.1).sum();
                let what = format!("n {n}, spread {spread}, target {target}");
                assert_eq!(
                    (c.key, c.below, c.upto),
                    (key, below, below + held),
                    "{what}"
                );
                assert_eq!(
                    c.start,
                    by_key.iter().filter(|p| p.0 < key).count(),
                    "{what}"
                );
                assert_eq!(
                    c.end - c.start,
                    by_key.iter().filter(|p| p.0 == key).count()
                );
                assert!(e[..c.start].iter().all(|p| p.0 < key), "{what}: before");
                assert!(e[c.start..c.end].iter().all(|p| p.0 == key), "{what}: at");
                assert!(e[c.end..].iter().all(|p| p.0 > key), "{what}: after");
            }
        }
    }
    assert!(select_or_sort(&mut [], 1.0).is_none());
}
