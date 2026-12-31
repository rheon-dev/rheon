//! A target's held start rows (`sgd/start.rs`): the median by hand, what a
//! taken row does to the pairs, the merge past [`HELD_ROWS`] and the forms a
//! load refuses.

use super::*;

fn med(rows: &[(f64, f64)]) -> f64 {
    median(rows)
}

/// The pairs of `rows` offered and taken one by one, from an empty start.
fn started(rows: &[(f64, f64)]) -> (Start, f64) {
    let (mut s, mut b0) = (Start::default(), 0.0);
    for &(y, w) in rows {
        let r = s.offer(y - b0, w).unwrap();
        b0 += r.step();
        s.take(r);
    }
    (s, b0)
}

#[test]
fn the_median_is_hazens() {
    assert_eq!(med(&[(7.0, 3.0)]), 7.0);
    // Two rows: their weighted mean, whichever is the heavier.
    assert_eq!(med(&[(0.0, 1.0), (4.0, 1.0)]), 2.0);
    assert_eq!(med(&[(0.0, 1.0), (4.0, 3.0)]), 3.0);
    assert_eq!(med(&[(0.0, 3.0), (4.0, 1.0)]), 1.0);
    // Equal weights: the middle row, or halfway between the middle two.
    assert_eq!(med(&[(-1e9, 0.5), (2.0, 0.5), (3.0, 0.5)]), 2.0);
    assert_eq!(med(&[(-9.0, 2.0), (2.0, 2.0), (3.0, 2.0), (1e9, 2.0)]), 2.5);
    // By hand: middles at 0.5, 2 and 5.5 of 8; half is 4, which is 2/3.5 of
    // the way from 1 to 10.
    let m = med(&[(0.0, 1.0), (1.0, 2.0), (10.0, 5.0)]);
    assert!((m - (1.0 + 9.0 * 2.0 / 3.5)).abs() < 1e-15, "{m}");
    // Rows of the same value are that value, exactly, whatever their weights.
    assert_eq!(med(&[(0.1, 0.3), (0.1, 0.7), (0.1, 1e-9)]), 0.1);
}

/// Continuous in the weights: a row's weight taken to 0 leaves the median of
/// the rest, and no weight on the way moves it by more than its share.
#[test]
fn a_row_of_vanishing_weight_vanishes() {
    let rest = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)];
    for w in [1e-3, 1e-6, 1e-12] {
        for (at, e) in [(0, -5.0), (1, 0.5), (3, 5.0)] {
            let mut rows = rest.to_vec();
            rows.insert(at, (e, w));
            assert!((med(&rows) - 1.0).abs() <= 2.0 * w, "{e} at weight {w}");
        }
    }
}

/// Every taken row leaves the intercept at the median of the targets so far,
/// the pairs in order and each its target's distance from the intercept.
#[test]
fn a_taken_row_leaves_the_intercept_at_the_median() {
    let y = [3.0, 1e6, -2.0, 5.0, 5.0, -1e9, 4.0, 0.5, 2.0];
    let w = [1.0, 2.0, 0.5, 1.0, 4.0, 1.0, 0.25, 1.0, 1.0];
    for n in 1..=y.len() {
        let mut rows: Vec<(f64, f64)> = y[..n].iter().copied().zip(w).collect();
        let (s, b0) = started(&rows);
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!((b0 - med(&rows)).abs() < 1e-6, "row {n}: {b0}");
        assert!(s.is_valid());
        for (held, row) in s.rows.iter().zip(&rows) {
            assert!((held.0 + b0 - row.0).abs() < 1e-6, "row {n}");
            assert_eq!(held.1, row.1);
        }
    }
}

#[test]
fn an_offer_holds_nothing_and_a_value_that_is_no_number_is_not_offered() {
    let (s, _) = started(&[(1.0, 1.0), (2.0, 1.0)]);
    let before = s.clone();
    assert!(s.offer(5.0, 1.0).is_some());
    assert_eq!(s, before);
    for e in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(s.offer(e, 1.0).is_none());
    }
    // Two values whose difference is past the doubles stay ones a state may
    // hold.
    let (mut s, _) = started(&[(0.0, 1.0)]);
    s.rows = vec![(-f64::MAX, 1.0)];
    let row = StartRow {
        e: f64::MAX,
        w: 1.0,
        step: f64::MAX,
    };
    s.take(row);
    assert!(s.is_valid(), "{s:?}");
}

/// [`HELD_ROWS`] pairs are held whole, and one more merges the lightest into
/// the nearer of its neighbours: below, above, below on a tie, and at either
/// end the one there is.
#[test]
fn past_the_cap_the_lightest_gives_its_weight_to_its_nearer_neighbour() {
    let full = |light: usize, gap: f64| -> Start {
        let mut rows: Vec<(f64, f64)> = (0..HELD_ROWS).map(|i| (10.0 * i as f64, 2.0)).collect();
        rows[light].1 = 1.0;
        rows[light].0 += gap;
        Start { rows }
    };
    let (s, _) = started(&(0..HELD_ROWS).map(|i| (i as f64, 1.0)).collect::<Vec<_>>());
    assert_eq!(s.rows.len(), HELD_ROWS, "none merged at the cap");
    // The new row, at the top, is heavy: the light one goes.
    let last = HELD_ROWS - 1;
    for (light, gap, to) in [
        (5, -1.0, 4),
        (5, 1.0, 6),
        (5, 0.0, 4),
        (0, 0.0, 1),
        // The new row is above the last pair, so it has two neighbours.
        (last, 1.0, last + 1),
    ] {
        let mut s = full(light, gap);
        let e = 10.0 * HELD_ROWS as f64;
        let mut want = s.rows.clone();
        want.push((e, 3.0));
        want[to].1 += 1.0;
        want.remove(light);
        s.take(StartRow {
            e,
            w: 3.0,
            step: 0.0,
        });
        assert_eq!(s.rows, want, "light {light}, gap {gap}");
    }
    // The new row the lightest and the last: it goes into the one below.
    let mut s = full(3, 0.0);
    s.rows[3].1 = 2.0;
    let mut want = s.rows.clone();
    want[last].1 += 0.5;
    s.take(StartRow {
        e: 1e6,
        w: 0.5,
        step: 0.0,
    });
    assert_eq!(s.rows, want);
}

#[test]
fn a_load_refuses_pairs_no_stream_writes() {
    let ok = Start {
        rows: (0..HELD_ROWS).map(|i| (i as f64, 1.0)).collect(),
    };
    assert!(ok.is_valid() && Start::default().is_valid());
    assert!(
        Start {
            rows: vec![(1.0, 1.0), (1.0, 2.0)]
        }
        .is_valid(),
        "ties"
    );
    let mut long = ok.clone();
    long.rows.push((99.0, 1.0));
    for bad in [
        long,
        Start {
            rows: vec![(2.0, 1.0), (1.0, 1.0)],
        },
        Start {
            rows: vec![(f64::NAN, 1.0)],
        },
        Start {
            rows: vec![(f64::INFINITY, 1.0)],
        },
        Start {
            rows: vec![(0.0, 0.0)],
        },
        Start {
            rows: vec![(0.0, -1.0)],
        },
        Start {
            rows: vec![(0.0, f64::INFINITY)],
        },
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}
