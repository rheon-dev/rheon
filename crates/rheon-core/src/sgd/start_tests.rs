//! A target's held start rows (`sgd/start.rs`): the median and the centre
//! against scipy's and statsmodels', what they do at ties, at far rows and at
//! the ends of the doubles, what a taken row does to the pairs, the merge
//! past [`HELD_ROWS`] and the forms a load refuses.

use super::*;

fn med(rows: &[(f64, f64)]) -> f64 {
    middle(rows.iter().copied(), window(rows))
}

/// The centre at the default cut.
fn centre(rows: &[(f64, f64)]) -> f64 {
    super::centre(rows, CUT)
}

const CUT: f64 = crate::SGD_START_OUTLIER_THRESHOLD;

fn sorted(mut rows: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    rows
}

fn ones(values: &[f64]) -> Vec<(f64, f64)> {
    values.iter().map(|&e| (e, 1.0)).collect()
}

/// The pairs of `rows` offered and taken one by one, from an empty start.
fn started(rows: &[(f64, f64)]) -> (Start, f64) {
    let (mut s, mut b0) = (Start::default(), 0.0);
    for &(y, w) in rows {
        let r = s.offer(y - b0, w, CUT).unwrap();
        b0 += r.step();
        s.take(r);
    }
    (s, b0)
}

/// The rows, their median, the scale of their MAD and their centre. The
/// medians are `scipy.stats.trim_mean`'s of each row repeated `2 W w` times,
/// `W² − Σw²` of them cut from each side, which is the window's mean exactly;
/// the scale is that of the distances over `norm.ppf(0.75)`; and the centre is
/// `numpy.average` under `statsmodels.robust.norms.Hampel()`'s weights at its
/// defaults (scipy 1.18.1, statsmodels 0.15.0).
type Case = (&'static [(f64, f64)], f64, f64, f64);
#[rustfmt::skip]
const THIRD_PARTY: [Case; 8] = [
    (&[(-1.068, 1.0), (-0.984, 1.0), (-0.424, 1.0), (-0.414, 1.0), (-0.168, 1.0), (0.034, 1.0),
       (0.661, 1.0), (1.381, 1.0), (1.481, 1.0)],
     -0.16800000000000004, 1.2098034103005713, 0.05544444444444447),
    (&[(-1.283, 1.0), (-0.833, 1.0), (-0.176, 1.0), (-0.016, 1.0), (0.36, 1.0), (0.873, 1.0),
       (0.9, 1.0), (0.95, 1.0), (2.652, 1.0), (3.005, 1.0)],
     0.6164999999999999, 1.0563540806852414, 0.6156105459182252),
    (&[(-1.999, 2.0), (-0.515, 4.0), (-0.438, 4.0), (-0.402, 5.0), (0.057, 5.0), (0.355, 2.0),
       (0.517, 1.0), (0.764, 1.0), (0.845, 4.0), (1.249, 4.0), (1.825, 2.0)],
     0.05700000000000002, 0.7909682835727387, 0.1506139396652702),
    (&[(-16.902, 25.0), (-2.023, 23.0), (-1.441, 1.0), (-1.355, 2.0), (-1.23, 14.0),
       (-0.727, 25.0), (-0.129, 4.0), (-0.066, 9.0), (-0.041, 23.0), (0.126, 15.0), (0.255, 4.0),
       (0.409, 9.0), (0.473, 3.0), (2.387, 23.0), (2.511, 4.0)],
     -0.3399577828834004, 1.230034841780265, -0.14035343986520435),
    (&[(0.0, 3.0), (1.0, 1.0), (2.5, 9.0), (40.0, 1.0)],
     2.4347826086956523, 0.5584281512991326, 2.110335922999707),
    // A far row of 2 of the 13: a median that puts each row at the middle of
    // its own weight and draws lines between is 83,334 here.
    (&[(0.0, 1.0), (1.0, 10.0), (1e6, 2.0)], 1.0, 0.09884014790037346, 1.0),
    (&[(0.0, 1.0), (1.0, 3.0)], 0.9, 0.26686839933100837, 0.834947359079176),
    (&[(-1.0, 2.0), (5.0, 1.0)], 0.2, 2.8465962595307555, 1.0),
];

#[test]
fn the_centre_is_scipys_medians_and_statsmodels_weights() {
    for (rows, median, scale, want) in THIRD_PARTY {
        let near = |a: f64, b: f64, what: &str| {
            assert!(
                (a - b).abs() < 1e-14 * b.abs().max(1.0),
                "{what} {a} {b}, {rows:?}"
            );
        };
        near(med(rows), median, "median");
        near(
            middle(by_distance(rows, median), window(rows)) / NORMAL_Q3,
            scale,
            "scale",
        );
        near(centre(rows), want, "centre");
    }
}

/// At equal weights the median is the usual one, exactly where the weight
/// adds without rounding and to the rounding where it does not, though the
/// rows beside the middle ones are at the ends of the doubles.
#[test]
fn at_equal_weights_the_median_is_the_usual_one() {
    for w in [1.0, 0.1, 1e-100, 1e100, 0.7] {
        for n in 1..=HELD_ROWS + 1 {
            let mut rows: Vec<_> = (0..n).map(|i| (i as f64, w)).collect();
            let want = 0.5 * (n - 1) as f64;
            for (i, r) in rows.iter_mut().enumerate() {
                if (i as f64 - want).abs() > 0.75 {
                    r.0 = if (i as f64) < want { -1e300 } else { 1e300 };
                }
            }
            let m = med(&rows);
            assert!((m - want).abs() < 1e-13 * want.max(1.0), "{n} of {w}: {m}");
        }
    }
}

/// The distances come out as a sort of them would, whatever side of the rows
/// the median is on, each with its own row's weight, and then end.
#[test]
fn the_distances_are_in_order() {
    let rows = [(-3.0, 1.0), (-1.0, 2.0), (0.0, 3.0), (0.5, 4.0), (6.0, 5.0)];
    for m in [-4.0, -3.0, -1.5, 0.0, 0.25, 2.0, 6.0, 7.0] {
        // One more than there are, so a walk that does not end is seen.
        let got: Vec<_> = by_distance(&rows, m).take(rows.len() + 1).collect();
        let want = sorted(rows.iter().map(|r| ((r.0 - m).abs(), r.1)).collect());
        assert_eq!(got.len(), rows.len());
        assert!(got.iter().zip(&want).all(|(g, w)| g.0 == w.0), "{m}");
        for g in &got {
            let row = rows.iter().find(|r| r.1 == g.1).unwrap();
            assert_eq!(g.0, (row.0 - m).abs(), "{m}");
        }
    }
}

/// The same rows' centres at the cuts `(d, 2d, 4d)` for `d` of 0.5, 1, 4 and
/// 12, and their mean, from the same libraries: `numpy.average` under
/// `Hampel(d, 2 * d, 4 * d)`'s weights.
#[rustfmt::skip]
const AT_OTHER_CUTS: [[f64; 5]; 8] = [
    [-0.18066112606353021, -0.023237464070832943, 0.055444444444444435, 0.055444444444444435,
     0.055444444444444435],
    [0.4719863617440371, 0.5009833181606306, 0.6432, 0.6432, 0.6432],
    [-0.008221751893957184, 0.11716394784632497, 0.13182352941176467, 0.13182352941176467,
     0.13182352941176467],
    [-0.3599954289381182, -0.3067327264587962, -0.3405846863122585, -2.161059220982174,
     -2.3789293478260873],
    [2.5, 2.454989888011498, 1.8428116147107834, 1.8076923076923077, 4.535714285714286],
    [1.0, 1.0, 0.971749192498042, 0.9090909090909091, 153846.92307692306],
    [1.0, 0.9699192830650282, 0.75, 0.75, 0.75],
    [-0.7332850362487158, 0.37222877653046355, 1.0, 1.0, 1.0],
];

#[test]
fn the_centre_at_every_cut_is_statsmodels_and_at_a_wide_one_the_mean() {
    for ((rows, ..), want) in THIRD_PARTY.iter().zip(AT_OTHER_CUTS) {
        for (cut, want) in [0.5, 1.0, 4.0, 12.0, 1e300].into_iter().zip(want) {
            let c = super::centre(rows, cut);
            let near = 1e-14 * want.abs().max(1.0);
            assert!((c - want).abs() < near, "{c} {want} at {cut}, {rows:?}");
        }
    }
}

/// A cut so small that every row is past `4 d` scales leaves none: the median,
/// and not the 0/0 of no weight. Two rows lie 0.67 scales from theirs.
#[test]
fn a_cut_that_leaves_no_row_is_the_median() {
    let two = ones(&[1.0, 4.0]);
    for (cut, left) in [(0.168, false), (0.169, true), (1e-300, false)] {
        let weight = HuberNorm::Hampel.weight(NORMAL_Q3, cut);
        assert_eq!(weight > 0.0, left, "{cut}");
        assert_eq!(super::centre(&two, cut), 2.5, "{cut}");
    }
    // Uneven, so that the two would differ.
    let rows = [(0.0, 1.0), (1.0, 1.0), (10.0, 1.5)];
    assert_eq!(super::centre(&rows, 1e-9), med(&rows));
    assert_ne!(super::centre(&rows, 2.0), med(&rows));
}

/// Half the weight or more at one value: the scale is 0 and the centre is the
/// value, exactly; and it is the limit as rows that near tie come together.
#[test]
fn where_the_scale_is_nothing_the_centre_is_the_tied_value() {
    assert_eq!(centre(&[(0.1, 0.3)]), 0.1);
    let same = centre(&[(0.1, 0.3), (0.1, 0.7), (0.1, 1e-9)]);
    assert!((same - 0.1).abs() <= 2.0 * f64::EPSILON * 0.1, "{same}");
    assert_eq!(centre(&ones(&[2.0, 2.0, 2.0, 7.0, 9.0])), 2.0);
    for d in [0.1, 1e-3, 1e-9, 1e-300] {
        let c = centre(&ones(&[-d, 0.0, d, 5.0, 6.0]));
        assert!(c.abs() <= d, "{d}: {c}");
    }
    // Two values of half the weight each have a scale: their mean.
    assert_eq!(centre(&ones(&[0.0, 0.0, 5.0, 5.0])), 2.5);
}

/// Rows of one value and unequal weights count the same in either order, and
/// so do rows a rounding apart, which a sort may put either way.
#[test]
fn tied_rows_count_in_no_order() {
    let at = |a: f64, b: f64, gap: f64| centre(&[(0.0, 3.0), (1.0, a), (1.0 + gap, b), (2.0, 1.0)]);
    for gap in [0.0, 1e-15, 1e-9] {
        let (x, y) = (at(0.2, 1.8, gap), at(1.8, 0.2, gap));
        assert!((x - y).abs() <= 4.0 * gap + 1e-15, "{gap}: {x} {y}");
    }
}

/// Continuous in the weights: a row's weight taken to 0 leaves the centre of
/// the rest.
#[test]
fn a_row_of_vanishing_weight_vanishes() {
    let rest = ones(&[0.0, 1.0, 2.0]);
    for w in [1e-3, 1e-6, 1e-12] {
        for (at, e) in [(0, -5.0), (1, 0.5), (3, 5.0), (3, 1e9)] {
            let mut rows = rest.clone();
            rows.insert(at, (e, w));
            assert!((med(&rows) - 1.0).abs() <= 4.0 * w, "{e} at weight {w}");
            assert!((centre(&rows) - 1.0).abs() <= 8.0 * w, "{e} at weight {w}");
        }
    }
}

/// Far rows count for nothing up to the median's breakdown and past it take
/// the centre, both sides: 11 and 12 of 23 at equal weights; and at others,
/// a share of the weight on either side of `(1 − Σw² / W²) / 2`.
#[test]
fn far_rows_leave_the_mean_of_the_others_up_to_the_medians_breakdown() {
    let near: Vec<f64> = (0..23).map(|i| (i % 5) as f64).collect();
    for far in [1e3, -1e6, 1e300] {
        for wild in 1..=12 {
            let mut y = near.clone();
            y[..wild].fill(far);
            let c = centre(&sorted(ones(&y)));
            let mean = y[wild..].iter().sum::<f64>() / (23 - wild) as f64;
            if wild < 12 {
                // The rows left are 0 to 4, a few of them past 2 scales.
                assert!((c - mean).abs() < 0.2, "{wild} at {far}: {c} {mean}");
            } else {
                assert!((c - mean).abs() > 100.0, "{wild} at {far}: {c}");
            }
        }
    }
    // Weights 1, 1, 1 and a far `w`: `w / W = (1 − Σw² / W²) / 2` at `w² = 3`.
    let c = |w: f64| centre(&[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (1e9, w)]);
    assert!((c(1.73) - 1.0).abs() <= 1.0, "{}", c(1.73));
    assert!(c(2.5) > 1e6, "{}", c(2.5));
    // Between, the median is off a share of the way and the far row is still
    // past 8 of the wider scale.
    assert!((c(1.75) - 1.0).abs() <= 1.0, "{}", c(1.75));
}

/// Values at the ends of the doubles have a centre a state may hold, or none.
#[test]
fn the_centre_of_values_at_the_ends_of_the_doubles_is_a_number() {
    let max = f64::MAX;
    for y in [
        vec![-max, max],
        vec![-max, 0.0, max],
        vec![-max, 1.0, 2.0, 3.0, max],
        vec![-max, -max, max, max],
    ] {
        let c = centre(&ones(&y));
        assert!(c.is_finite() && c.abs() <= 3.0, "{y:?}: {c}");
    }
}

/// The centre scales with the target's unit, to the bit in a unit of a power
/// of two, up to where a row is further from the median than the largest
/// double: an infinite distance weighs 0, as the same row does in a unit that
/// has it a number.
#[test]
fn a_row_further_off_than_the_largest_double_is_a_far_row() {
    let y = [-1.7e308, 1.0e308, 1.1e308, 1.15e308, 1.2e308, 1.4e308];
    let unit = 0.5f64.powi(600);
    let far = ones(&y);
    assert!((y[0] - med(&far)).is_infinite());
    let near = ones(&y.map(|v| v * unit));
    assert_eq!(centre(&far) * unit, centre(&near));
    assert!(centre(&far) > y[1], "{}", centre(&far));
}

/// A start takes its memory once: the rows up to the cap and the one past it
/// that a merge takes back in go in the room the first row made.
#[test]
fn a_start_takes_its_memory_once() {
    let (mut s, _) = started(&[(0.0, 1.0)]);
    let room = s.rows.capacity();
    assert!(room > HELD_ROWS);
    for i in 1..3 * HELD_ROWS {
        s.take(StartRow {
            e: i as f64,
            w: 1.0,
            step: 0.0,
        });
        assert_eq!(s.rows.capacity(), room, "row {i}");
    }
    assert_eq!(s.rows.len(), HELD_ROWS);
}

/// Every taken row leaves the intercept at the centre of the targets so far,
/// the pairs in order and each its target's distance from the intercept.
#[test]
fn a_taken_row_leaves_the_intercept_at_the_centre() {
    let y = [3.0, 1e6, -2.0, 5.0, 5.0, -1e9, 4.0, 0.5, 2.0];
    let w = [1.0, 2.0, 0.5, 1.0, 4.0, 1.0, 0.25, 1.0, 1.0];
    for n in 1..=y.len() {
        let mut rows: Vec<(f64, f64)> = y[..n].iter().copied().zip(w).collect();
        let (s, b0) = started(&rows);
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!((b0 - centre(&rows)).abs() < 1e-6, "row {n}: {b0}");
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
    assert!(s.offer(5.0, 1.0, CUT).is_some());
    assert_eq!(s, before);
    for e in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(s.offer(e, 1.0, CUT).is_none());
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
    // Two as light as each other: the first goes.
    let mut s = full(5, 0.0);
    s.rows[9].1 = 1.0;
    let mut want = s.rows.clone();
    want.push((1e6, 3.0));
    want[4].1 += 1.0;
    want.remove(5);
    s.take(StartRow {
        e: 1e6,
        w: 3.0,
        step: 0.0,
    });
    assert_eq!(s.rows, want);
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
