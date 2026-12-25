//! The floor's rules against their definitions: which matrix counts as
//! positive definite, what the ratio's inverse does with a bandwidth it cannot
//! use, and which spacings say how many rows a bandwidth holds.

use super::*;

/// The `p × p` matrix `L D L'`, `L` unit lower triangular with entries off
/// its diagonal that differ, `D` all 4 but entry `j`, chosen so that the
/// share of score `j`'s variance the ones before it leave unexplained is
/// `share`. Its Cholesky pivots are `D`'s entries.
fn with_share(p: usize, j: usize, share: f64) -> Vec<f64> {
    let l = |i: usize, k: usize| match i.cmp(&k) {
        std::cmp::Ordering::Greater => 0.25 + 0.5 * ((i * 7 + k * 3) % 5) as f64 / 5.0,
        std::cmp::Ordering::Equal => 1.0,
        std::cmp::Ordering::Less => 0.0,
    };
    let mut d = vec![4.0; p];
    let explained: f64 = (0..j).map(|k| l(j, k) * l(j, k) * d[k]).sum();
    d[j] = share * explained / (1.0 - share);
    let mut m = vec![0.0; p * p];
    for r in 0..p {
        for c in 0..p {
            m[r * p + c] = (0..p).map(|k| l(r, k) * d[k] * l(c, k)).sum();
        }
    }
    m
}

/// A matrix is taken while every pivot is above `√ε` of its own diagonal
/// entry, at every size and whichever pivot is the small one. Sizes past 8
/// are factored apart from those up to 8.
#[test]
fn a_pivot_counts_down_to_the_root_of_the_rounding_unit() {
    let tol = f64::EPSILON.sqrt();
    let mut work = Vec::new();
    for p in [2, 3, 4, 7, 8, 9, 10, 13] {
        for j in 1..p {
            let kept = with_share(p, j, 2.0 * tol);
            assert!(positive_definite(&kept, p, &mut work), "{p} {j}");
            let left = with_share(p, j, 0.5 * tol);
            assert!(!positive_definite(&left, p, &mut work), "{p} {j}");
        }
    }
}

/// A matrix with a pivot that is 0, negative or no number is not definite,
/// at either size.
#[test]
fn a_zero_or_negative_pivot_is_not_definite() {
    let mut work = Vec::new();
    for p in [1, 3, 8, 9, 12] {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for j in 0..p {
                let mut m = vec![0.0; p * p];
                for k in 0..p {
                    m[k * p + k] = 1.0;
                }
                assert!(positive_definite(&m, p, &mut work), "{p}");
                m[j * p + j] = bad;
                assert!(!positive_definite(&m, p, &mut work), "{p} {j} {bad}");
            }
        }
    }
}

/// A ratio is read as it is where there is no bandwidth of rows to undo a
/// taper with.
#[test]
fn a_ratio_without_a_bandwidth_is_read_as_it_is() {
    for m in [0.0, -3.0, f64::INFINITY, f64::NAN] {
        assert_eq!(invert_ratio(4.0, m, 1.0), 4.0, "{m}");
    }
    assert!(invert_ratio(f64::NAN, 21.0, 1.0).is_nan());
}

/// No count of rows is read without rows, spacing, a mass at or above 0, and
/// a finite positive result.
#[test]
fn no_rows_a_bandwidth_holds_without_every_part() {
    let good = (1.0, 0.25, 1.0);
    assert!(clock_rows(good.0, good.1, good.2).is_some());
    for (mass, spacing, rows) in [
        (-1.0, 0.25, 1.0),
        (f64::NAN, 0.25, 1.0),
        (f64::INFINITY, 0.25, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, -0.25, 1.0),
        (1.0, 0.25, 0.0),
        (1.0, 0.25, -1.0),
        // A mass of 0 and a spacing so wide the rows round to none.
        (0.0, 1e300, 1e-300),
    ] {
        assert_eq!(
            clock_rows(mass, spacing, rows),
            None,
            "{mass} {spacing} {rows}"
        );
    }
}

/// In time, at `r = dt / B`: Bartlett's `1 − r`, the truncated window's 1
/// below half the reach, the trapezoid's `2 (1 − r)`, each held to `[0, 1]`.
#[test]
fn each_window_weighs_a_pair_by_its_formula_in_time() {
    for i in 0..=30 {
        let r = f64::from(i) / 20.0;
        let want = [
            (1.0 - r).clamp(0.0, 1.0),
            if i < 10 { 1.0 } else { 0.0 },
            (2.0 * (1.0 - r)).clamp(0.0, 1.0),
        ];
        let got = [
            HacKernel::Bartlett,
            HacKernel::Truncated,
            HacKernel::Trapezoid,
        ]
        .map(|k| k.clock_weight(r));
        assert_eq!(got, want, "r {r}");
    }
}

/// The sums are over the rows, so a longer stream of the same rows reads the
/// same bandwidth: rows spaced `1 / M` of it apart hold `M`.
#[test]
fn the_rows_a_bandwidth_holds_do_not_depend_on_how_many_were_summed() {
    let m = 20.0;
    for rows in [0.25, 1.0, 8.0] {
        let got = clock_rows(rows * (m - 1.0) / 2.0, rows / m, rows);
        assert_eq!(got, Some((m, 1.0)), "{rows}");
    }
}
