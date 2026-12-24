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
