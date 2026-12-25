use super::*;

/// The size a list of gates has counted after `rows` of `(w, mean)`, by the
/// module's rules: `N = Σ min(1, w / w̄)`, `M = Σ min(w, w̄)`.
fn counts(rows: &[(f64, f64)]) -> (f64, f64) {
    rows.iter().fold((0.0, 0.0), |(n, m), &(w, mean)| {
        (n + (w / mean).min(1.0), m + w.min(mean))
    })
}

fn gate(n: usize) -> StartGate {
    let mut g = StartGate::default();
    g.set_on(true, n);
    g
}

/// A new model has no gate; one set on holds `n` closed gates that have
/// counted nothing, keeps them when set on again, and drops them when set
/// off.
#[test]
fn gates_are_set_on_once_and_off() {
    let mut g = StartGate::default();
    assert!(g.is_off() && !g.any_closed() && !g.is_closed(0));
    assert_eq!((g.counted(0, 1.0), g.size(0, 1.0, 5.0)), (None, None));
    g.set_on(true, 2);
    assert!(!g.is_off() && g.any_closed());
    assert!(g.is_closed(0) && g.is_closed(1) && !g.is_closed(2));
    assert_eq!(g.counted(1, 1.0), Some(0.0));
    g.count(0, 1.0, 1.0);
    g.set_on(true, 3);
    assert_eq!(g.counted(0, 1.0), Some(1.0));
    assert!(!g.is_closed(2));
    g.set_on(false, 2);
    assert!(g.is_off() && !g.is_closed(0));
}

/// A row counts at most once, at its share of the mean weight of its time,
/// and the size read is the smaller of that count and the capped weights at
/// the mean weight now.
#[test]
fn a_gate_counts_its_rows_at_their_shares() {
    // A light row, a heavy one, one of the mean, one past a fallen mean.
    let rows = [(0.5, 2.0), (6.0, 2.0), (2.0, 2.0), (3.0, 1.5)];
    let mut g = gate(2);
    for &(w, mean) in &rows {
        g.count(1, w, mean);
    }
    let (n, m) = counts(&rows);
    assert_eq!(n, 0.25 + 1.0 + 1.0 + 1.0);
    assert_eq!(m, 0.5 + 2.0 + 2.0 + 1.5);
    assert_eq!(g.counted(0, 1.0), Some(0.0));
    // At a low mean the count decides, at a high one the weights do.
    assert_eq!(g.counted(1, 1.0), Some(n));
    assert_eq!(g.counted(1, 4.0), Some(m / 4.0));
    // A mean lost to 0 counts the row whole, and leaves the count.
    g.count(0, 1.0, 0.0);
    assert_eq!(g.counted(0, 0.0), Some(1.0));
    // The rows the fit holds decide where they are the more.
    assert_eq!(g.size(1, 4.0, 1.0), Some(m / 4.0));
    assert_eq!(g.size(1, 4.0, 2.5), Some(2.5));
}

/// A gate opens at the first size past `2 e + 1` under the default limit, and
/// at the limit it is told; a restart closes it at a count of 0.
#[test]
fn a_gate_opens_past_twice_its_coefficients() {
    // `sqrt(1 + e / (n - e - 1)) < √2` where `n > 2 e + 1`: at `e = 2`, past 5.
    let mut g = gate(1);
    for _ in 0..5 {
        g.count(0, 1.0, 1.0);
    }
    assert!(!g.opens(0, 2.0, 1.0, 0.0), "5 rows");
    assert!(g.opens(0, 2.0, 1.0, 5.01), "held past 2e + 1");
    g.count(0, 1.0, 1.0);
    assert!(g.opens(0, 2.0, 1.0, 0.0), "6 rows");

    g.set_limit(1.0);
    assert!(!g.opens(0, 2.0, 1.0, 0.0), "no bound is under 1");
    g.set_limit(3.0);
    assert!(g.opens(0, 2.0, 1.0, 4.0));

    g.open(0);
    assert!(!g.is_closed(0) && !g.any_closed() && !g.is_off());
    assert!(!g.opens(0, 2.0, 1.0, 100.0), "open, not closed");
    g.restart(0);
    assert!(g.is_closed(0));
    assert_eq!(g.counted(0, 1.0), Some(0.0));
    // A restart of no gate does nothing.
    g.restart(3);
}

/// A loaded list is whole where it holds a gate a fit, each open or at
/// finite counts of at least 0.
#[test]
fn a_loaded_list_is_whole() {
    let at = |n: f64, m: f64| StartGate {
        rows: vec![None, Some(Count(n, m))],
        limit: default_limit(),
    };
    assert!(at(0.0, 0.0).fits(2));
    assert!(at(3.0, 2.0).fits(2));
    assert!(!at(3.0, 2.0).fits(1) && !at(3.0, 2.0).fits(3));
    for (n, m) in [
        (-1.0, 0.0),
        (0.0, -1.0),
        (f64::INFINITY, 0.0),
        (0.0, f64::NAN),
    ] {
        assert!(!at(n, m).fits(2), "{n} {m}");
    }
}

/// Merged shards are open where any is, else at the sum of their counts read
/// at the mean weight of all their rows.
#[test]
fn merged_gates_add_their_counts_at_the_merged_mean() {
    let shard = |weights: &[f64], mean: f64| {
        let mut g = gate(2);
        for &w in weights {
            g.count(0, w, mean);
            g.count(1, w, mean);
        }
        g
    };
    // Counts 2 and 3 of rows at their shard's means, 4 and 1.
    let (a, mut b) = (shard(&[4.0, 4.0], 4.0), shard(&[1.0, 1.0, 1.0], 1.0));
    b.open(1);
    let out = StartGate::merged([&a, &b].into_iter(), 2.0);
    // Shard a's 8 of weight at a mean of 2 counts 2, b's 3 counts 1.5.
    assert_eq!(out.counted(0, 2.0), Some(3.5));
    // The merged `M` is the sum at the merged mean.
    assert_eq!(out.counted(0, 4.0), Some(1.75));
    assert!(!out.is_closed(1));
}
