//! The KS monitor against its definition: the lattice work its exact pass
//! reads, the statistic and p-values, the rings and the clock form's state.

use super::*;

/// The work is the rows of the larger sample times the strip's columns,
/// `floor(2h / (max/g)) + 2` of them and at most the smaller size plus one.
#[test]
fn the_exact_work_is_the_rows_times_the_strips_width() {
    // (n1, n2, h, work), by hand: g = gcd, m and n the larger and smaller.
    for (n1, n2, h, want) in [
        // g = 2, m/g = 5: 2h/5 + 2.
        (10, 4, 3, 11 * 3),
        (4, 10, 3, 11 * 3),
        (10, 4, 7, 11 * 4),
        // Width capped at n + 1 = 5.
        (10, 4, 500, 11 * 5),
        // g = 1, m/g = 7.
        (7, 5, 21, 8 * 6),
        (7, 5, 6, 8 * 3),
        // g = 9, m/g = 1: 2h + 2 = 10 columns, n + 1 = 10.
        (9, 9, 4, 10 * 10),
        (9, 9, 3, 10 * 8),
    ] {
        assert_eq!(exact_unequal_work(n1, n2, h), want, "{n1} {n2} {h}");
    }
}

/// The unequal-size pass keeps its working rows at the smaller sample's size
/// plus one, whichever sample is named first.
#[test]
fn the_exact_pass_keeps_rows_of_the_smaller_size() {
    let (mut row, mut nxt) = (Vec::new(), Vec::new());
    for (n1, n2) in [(3, 9), (9, 3), (40, 25), (25, 40)] {
        exact_unequal_p(n1, n2, 5, &mut row, &mut nxt);
        let small = n1.min(n2) + 1;
        assert_eq!((row.len(), nxt.len()), (small, small), "{n1} {n2}");
    }
}

/// Kolmogorov's survival function `2 Σ_{k≥1} (−1)^{k−1} e^{−2k²z²}`, summed
/// far past where its terms matter at every `z` the test reads.
fn kolmogorov(z: f64) -> f64 {
    let sum: f64 = (1..=2000)
        .map(|k| {
            let k = f64::from(k);
            let term = (-2.0 * k * k * z * z).exp();
            if k % 2.0 == 1.0 { term } else { -term }
        })
        .sum();
    2.0 * sum
}

/// The asymptotic p-value is Kolmogorov's at Stephens' corrected argument
/// `(√n_e + 0.12 + 0.11/√n_e) D`, `n_e = n1 n2/(n1 + n2)`, on both sides of
/// the argument where the two series are swapped, small p-values to their
/// relative size.
#[test]
fn the_asymptotic_p_value_is_kolmogorovs_at_stephens_argument() {
    let mut below = 0;
    let mut above = 0;
    for (n1, n2) in [(7, 5), (40, 25), (1000, 300), (100_000, 100_000)] {
        let (a, b) = (n1 as f64, n2 as f64);
        let root = (a * b / (a + b)).sqrt();
        let factor = root + 0.12 + 0.11 / root;
        for i in 1..=60 {
            let z = 0.08 * f64::from(i);
            let d = z / factor;
            if d >= 1.0 {
                continue;
            }
            if z < 0.7 {
                below += 1;
            } else {
                above += 1;
            }
            let got = asymptotic_two_sided_p(n1, n2, d);
            let want = kolmogorov(factor * d);
            assert!(
                (got - want).abs() <= 1e-12 * want + 2e-15 * f64::from(u8::from(z < 0.7)),
                "{n1} {n2} z {z}: {got} {want}"
            );
        }
    }
    assert!(below > 10 && above > 100, "{below} {above}");
    for (d, p) in [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (2.0, 0.0)] {
        assert_eq!(asymptotic_two_sided_p(40, 25, d), p);
    }
}
