//! The bounded level's quadrature range, node cache and solver, against the
//! definitions in the module's docs.

use super::*;

/// `(l, r)` by the rule [`Nodes::range`] states: the last `l` whose `(1 + κ)`
/// times the `Σ a y` before it is within `2⁻⁶⁰ Σ_{x≥0} a`, and the first
/// `r` whose `(1 + κ)/κ` times the `Σ a` from it is.
fn range_longhand(nodes: &Nodes, kappa: f64) -> (usize, usize) {
    let room = LEFT_OUT * nodes.a_right;
    let len = nodes.a.len();
    let mut l = 0;
    for i in 0..=len {
        let before: f64 = nodes.y[..i]
            .iter()
            .zip(&nodes.a[..i])
            .map(|(y, a)| a * y)
            .sum();
        if (1.0 + kappa) * before <= room {
            l = i;
        }
    }
    let r = (0..=len)
        .find(|&i| {
            let from: f64 = nodes.a[i..].iter().rev().sum();
            (1.0 + kappa) / kappa * from <= room
        })
        .expect("the empty tail is within any room");
    (l, r.max(l))
}

/// The nodes kept are those that carry the numerator and no more: a range
/// that kept them all would give the same value at twice the cost.
#[test]
fn the_range_keeps_only_the_nodes_that_carry_the_numerator() {
    for n in [3.0, 10.0, 40.0] {
        let nodes = Nodes::new(n);
        for kappa in [1e-9, 0.01, 1.0, 50.0, 1e8] {
            let want = range_longhand(&nodes, kappa);
            assert_eq!(nodes.range(kappa), want, "n={n} kappa={kappa}");
            assert!(want.1 - want.0 < nodes.a.len(), "n={n} kappa={kappa}");
        }
    }
}

/// A block reads at most a few column counts: the nodes of each are built
/// once, kept most recent first, and past [`Cache::KEPT`] the oldest go.
#[test]
fn the_cache_reads_each_counts_own_nodes_and_keeps_a_few() {
    let mut cache = Cache::default();
    for n in [3.0, 4.0, 5.0, 3.0, 4.0, 3.0] {
        assert_eq!(cache.nodes(n).n, n);
        assert_eq!(cache.0[0].n, n);
    }
    // Built once each.
    assert_eq!(cache.0.len(), 3);
    for n in [6.0, 7.0, 8.0] {
        cache.nodes(n);
    }
    let held: Vec<f64> = cache.0.iter().map(|c| c.n).collect();
    assert_eq!(held, [8.0, 7.0, 6.0, 3.0]);
}

/// The derivative `mean_u` returns is that of the value it returns.
#[test]
fn the_derivative_is_that_of_the_expected_estimate() {
    let mut cache = Cache::default();
    for n in [2.0, 3.0, 7.0, 25.0] {
        for rho in [-0.4 / (n - 1.0), 0.1, 0.5, 0.9] {
            let h = 1e-6;
            let up = mean_u(rho + h, n, &mut cache).0;
            let down = mean_u(rho - h, n, &mut cache).0;
            let slope = (up - down) / (2.0 * h);
            let got = mean_u(rho, n, &mut cache).1;
            assert!(
                (got - slope).abs() <= 1e-5 * slope,
                "n={n} rho={rho}: {got} vs {slope}"
            );
        }
    }
}

#[test]
fn there_is_no_level_without_a_mean_or_two_columns() {
    let mut cache = Cache::default();
    for (u, n) in [
        (f64::NAN, 3.0),
        (f64::INFINITY, 3.0),
        (f64::NEG_INFINITY, 3.0),
        (0.2, 1.0),
        (0.2, 0.0),
    ] {
        assert!(level_of(u, n, 0.3, &mut cache).is_nan(), "{u} {n}");
    }
}

/// The level a cold start reads, from a warm start at or past either end:
/// the last row's level can be 1.
#[test]
fn a_warm_start_at_an_end_reads_the_cold_level() {
    let mut cache = Cache::default();
    for n in [2.0, 3.0, 7.0] {
        let lo = -1.0 / (n - 1.0);
        for rho in [-0.3 / (n - 1.0), 0.4, 0.95] {
            let u = mean_u(rho, n, &mut cache).0;
            let cold = level_of(u, n, f64::NAN, &mut cache);
            assert!((cold - rho).abs() < 1e-12, "n={n} rho={rho}: {cold}");
            for warm in [1.0, lo, -2.0, 2.0, f64::NAN] {
                let got = level_of(u, n, warm, &mut cache);
                assert!(
                    (got - cold).abs() <= 1e-12,
                    "n={n} rho={rho} warm={warm}: {got} vs {cold}"
                );
            }
        }
    }
}

/// The most evaluations a solve makes, over `starts(rho)` at each `n` and
/// `rho`.
fn most_evaluations(starts: impl Fn(f64) -> Vec<f64>) -> (usize, usize) {
    let mut cache = Cache::default();
    let (mut most, mut all) = (0, 0);
    for n in [3.0, 7.0, 25.0] {
        for rho in [-0.4 / (n - 1.0), 0.05, 0.3, 0.6, 0.9] {
            let u = mean_u(rho, n, &mut cache).0;
            for warm in starts(rho) {
                costs::take();
                let got = level_of(u, n, warm, &mut cache);
                let spent = costs::take();
                assert!((got - rho).abs() < 1e-12, "n={n} rho={rho} {warm}: {got}");
                (most, all) = (most.max(spent), all + spent);
            }
        }
    }
    (most, all)
}

/// Newton from the last row's level takes few evaluations: three from a
/// row's move, and seven at most from the mean itself.
#[test]
fn a_warm_start_takes_fewer_evaluations_than_a_cold_one() {
    let (warm, warm_all) = most_evaluations(|rho| vec![rho - 1e-3, rho + 1e-3]);
    let (cold, cold_all) = most_evaluations(|_| vec![f64::NAN]);
    assert!(warm <= 3 && cold <= 7, "{warm} {cold}");
    // Per solve: two warm starts to each cold one.
    assert!(warm_all < 2 * cold_all, "{warm_all} {cold_all}");
}

/// The root of `g_n(ρ) = u` by bisection to the double.
fn bisected(u: f64, n: f64) -> f64 {
    let mut cache = Cache::default();
    let (mut lo, mut hi) = (-1.0 / (n - 1.0), 1.0);
    loop {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            return lo;
        }
        if mean_u(mid, n, &mut cache).0 > u {
            hi = mid;
        } else {
            lo = mid;
        }
    }
}

/// A warm start at the lower end, which the last row's level is where its
/// mean was at it, reaches the root as closely as any other start.
#[test]
fn a_warm_start_from_the_lower_end_reaches_the_root() {
    let (u, n) = (0.18025, 3.0);
    let got = level_of(u, n, -0.5, &mut Cache::default());
    assert!((got - bisected(u, n)).abs() <= 4e-15, "{got}");
}

/// Near the lower end the level is found to the double: a Newton step that
/// lands on the bracket is not taken as the root.
#[test]
fn a_level_near_the_lower_end_is_found() {
    let (u, n) = (-0.499_999_999_147_913_4, 3.0);
    let got = level_of(u, n, f64::NAN, &mut Cache::default());
    let want = bisected(u, n);
    assert!((got - want).abs() <= 1e-15, "{got} vs {want}");
}
