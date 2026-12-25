//! [`weighted_mean_between`] against the integral it stands for: the values,
//! sorted, each taking its weight's length of the running weight, averaged
//! over `[from, to]`.

use super::*;

/// The value at running weight `at`: the first whose end reaches it, the
/// last where none does.
fn value_at(sorted: &[(f64, f64)], at: f64) -> f64 {
    let mut cum = 0.0;
    for &(x, w) in sorted {
        cum += w;
        if cum >= at {
            return x;
        }
    }
    sorted[sorted.len() - 1].0
}

fn defined(a: &[f64], v: &[f64], from: f64, to: f64) -> Option<f64> {
    let mut sorted: Vec<(f64, f64)> = a
        .iter()
        .zip(v)
        .filter(|p| *p.1 > 0.0)
        .map(|(&x, &w)| (x, w))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    if sorted.is_empty() {
        return None;
    }
    let (mut cum, mut sum, mut len) = (0.0, 0.0, 0.0);
    for &(x, w) in &sorted {
        let over = (to.min(cum + w) - from.max(cum)).max(0.0);
        (sum, len, cum) = (sum + over * x, len + over, cum + w);
    }
    Some(if len > 0.0 {
        sum / len
    } else {
        value_at(&sorted, from)
    })
}

fn check(a: &[f64], v: &[f64], from: f64, to: f64, what: &str) -> usize {
    let total: f64 = v.iter().sum();
    let mut e = Vec::new();
    let got = weighted_mean_between(&mut e, a, v, total, from, to);
    let want = defined(a, v, from, to);
    match (got, want) {
        (Some(g), Some(w)) => assert!(
            (g - w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{what} [{from}, {to}]: {g} vs {w}"
        ),
        _ => assert_eq!(got, want, "{what} [{from}, {to}]"),
    }
    e.len()
}

/// Every span of the running weight, on both sides of the size at which a
/// sample narrows the search: values repeated and not, weights of 0 to 3 in
/// whole numbers, so the ends of the spans fall on and between the values'.
#[test]
fn the_mean_over_a_span_of_weight_is_the_definitions() {
    let mut g = crate::SplitMix64::new(5);
    for n in [1usize, 2, 7, 63, 64, 65, 200, 731] {
        for spread in [3u64, 1000] {
            let a: Vec<f64> = (0..n)
                .map(|_| (g.next_u64() % spread) as f64 - 1.0)
                .collect();
            let v: Vec<f64> = (0..n).map(|_| (g.next_u64() % 4) as f64).collect();
            let total: f64 = v.iter().sum();
            let what = format!("n {n}, spread {spread}");
            for i in 0..=20 {
                let from = (total * i as f64 / 20.0).floor();
                for width in [0.0, 1.0, (total / 10.0).floor(), total / 2.0, total] {
                    check(&a, &v, from, (from + width).min(total), &what);
                }
                // A span that runs past all the weight holds what is there.
                if from < total {
                    check(&a, &v, from, total + 1.0, &what);
                    check(&a, &v, from, 2.0 * total, &what);
                }
            }
        }
    }
    assert_eq!(
        weighted_mean_between(&mut Vec::new(), &[1.0; 70], &[0.0; 70], 0.0, 0.0, 0.0),
        None
    );
}

/// `-0` and `0` are one value, given as `0`.
#[test]
fn a_negative_zero_is_zero() {
    let got = weighted_mean_between(&mut Vec::new(), &[-0.0; 3], &[1.0; 3], 3.0, 1.0, 1.5);
    assert_eq!(got.map(f64::to_bits), Some(0f64.to_bits()));
}

/// Past 64 values, a sample of them says where the span lies and only what
/// is about there is selected from: under half of a sorted column for a
/// narrow span in its middle, and all of one at 64 or under.
#[test]
fn a_long_column_is_narrowed_by_its_sample() {
    for n in [30usize, 40, 64] {
        let a: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let held = check(&a, &vec![1.0; n], n as f64 / 2.0, n as f64 / 2.0, "short");
        assert_eq!(held, n, "{n}: no sample");
    }
    for n in [65usize, 200, 1000, 4096] {
        let a: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let v = vec![1.0; n];
        let total = n as f64;
        for (lo, hi) in [(0.5, 0.5), (0.45, 0.55), (0.25, 0.25), (0.8, 0.8)] {
            let (from, to) = ((lo * total).floor(), (hi * total).floor());
            let held = check(&a, &v, from, to, "long");
            assert!(
                (held as f64) < 0.5 * total,
                "{n} [{from}, {to}]: {held} selected from"
            );
        }
        // And both ends of the column, where the sample does not reach.
        for (from, to) in [(0.0, 1.0), (total - 1.0, total), (0.0, total)] {
            check(&a, &v, from, to, "ends");
        }
    }
}

/// A sample that says nothing of the column: the sixteen values it takes are
/// the largest. What lies below its window then holds the whole weight asked
/// for, and at exactly that weight the value is the last one below, not the
/// window's first.
#[test]
fn a_sample_that_misleads_is_not_taken_at_its_word() {
    let n = 160;
    let a: Vec<f64> = (0..n)
        .map(|i| if i % 10 == 0 { 500.0 } else { i as f64 })
        .collect();
    let v = vec![1.0; n];
    for at in [143.0, 144.0, 145.0] {
        check(&a, &v, at, at, "hidden");
    }
    for (from, to) in [(100.0, 144.0), (144.0, 160.0), (30.0, 40.0)] {
        check(&a, &v, from, to, "hidden");
    }
}
