//! A store's buckets, bounds and bytes, the sketch's accessors, and its
//! value-order walks, against what each is documented to hold.

use super::*;

fn map() -> Mapping {
    Mapping::new(0.02).unwrap()
}

/// A sketch of `rows` (value, weight).
fn sketch(rows: &[(f64, f64)], counted: bool) -> DdSketch {
    let m = map();
    let mut d = DdSketch::default();
    for &(x, w) in rows {
        d.add(&m, Slot::of(&m, x), w, counted);
    }
    d
}

fn key(x: f64) -> i32 {
    map().key(x)
}

fn rep(x: f64) -> f64 {
    map().value(key(x))
}

/// Five positive buckets (1, 2, 4, 8, 16) holding 1, 2, 3, 4, 5 rows of
/// weight 1 each, under a window.
fn five() -> DdSketch {
    let mut rows = Vec::new();
    for (i, x) in [1.0, 2.0, 4.0, 8.0, 16.0].into_iter().enumerate() {
        for _ in 0..=i {
            rows.push((x, 1.0));
        }
    }
    sketch(&rows, true)
}

/// Collapsing the low end keeps every weight and every row count, and marks
/// the bucket it merged into as the floor, which later smaller values join.
#[test]
fn collapsing_the_low_end_keeps_the_weight_and_makes_a_floor() {
    let m = map();
    let mut d = five();
    assert_eq!(d.positive().floor(), None);
    assert_eq!(d.positive().ceiling(), None);
    assert!(d.pos.collapse_lowest());
    assert_eq!(d.positive().floor(), Some(key(2.0)));
    assert_eq!(d.positive().ceiling(), None);
    assert_eq!(d.positive().len(), 4);
    assert_eq!(d.weight_at(Slot::Pos(key(2.0))), 3.0);
    assert_eq!(d.rows_at(Slot::Pos(key(2.0))), 3);
    assert_eq!(d.weight(), 15.0);
    assert!(d.has_shape(true));
    // A smaller value is held in the floor's bucket, and read from it.
    assert_eq!(d.held(Slot::Pos(key(0.5))), Slot::Pos(key(2.0)));
    assert_eq!(d.held(Slot::Pos(key(8.0))), Slot::Pos(key(8.0)));
    assert_eq!(d.weight_at(Slot::Pos(key(0.5))), 3.0);
    d.add(&m, Slot::of(&m, 0.5), 1.0, true);
    assert_eq!(d.positive().len(), 4);
    assert_eq!(d.weight_at(Slot::Pos(key(2.0))), 4.0);
}

/// Collapsing the high end is the mirror: the ceiling, which later larger
/// values join.
#[test]
fn collapsing_the_high_end_keeps_the_weight_and_makes_a_ceiling() {
    let mut d = five();
    assert!(d.pos.collapse_highest());
    assert_eq!(d.positive().ceiling(), Some(key(8.0)));
    assert_eq!(d.positive().floor(), None);
    assert_eq!(d.positive().len(), 4);
    assert_eq!(d.weight_at(Slot::Pos(key(8.0))), 9.0);
    assert_eq!(d.rows_at(Slot::Pos(key(8.0))), 9);
    assert_eq!(d.weight(), 15.0);
    assert!(d.has_shape(true));
    assert_eq!(d.held(Slot::Pos(key(64.0))), Slot::Pos(key(8.0)));
    assert_eq!(d.held(Slot::Pos(key(1.0))), Slot::Pos(key(1.0)));

    // A store without row counts collapses the same way.
    let mut u = sketch(&[(1.0, 2.0), (2.0, 3.0)], false);
    assert!(u.pos.collapse_highest());
    assert_eq!(u.weight_at(Slot::Pos(key(1.0))), 5.0);
    assert_eq!(u.positive().ceiling(), Some(key(1.0)));
    let mut u = sketch(&[(1.0, 2.0), (2.0, 3.0)], false);
    assert!(u.pos.collapse_lowest());
    assert_eq!(u.weight_at(Slot::Pos(key(2.0))), 5.0);
    assert_eq!(u.positive().floor(), Some(key(2.0)));
}

/// With fewer than two buckets there is nothing to merge: `false`, and the
/// store unchanged.
#[test]
fn a_store_of_fewer_than_two_buckets_does_not_collapse() {
    for rows in [&[][..], &[(1.0, 1.0)][..]] {
        for counted in [false, true] {
            let d = sketch(rows, counted);
            let mut c = d.clone();
            assert!(!c.pos.collapse_lowest());
            assert!(!c.pos.collapse_highest());
            assert_eq!(c, d);
        }
    }
}

/// A floor or ceiling lasts exactly as long as its bucket: emptying another
/// bucket keeps it, emptying its own drops it.
#[test]
fn a_bound_goes_when_its_bucket_empties_and_only_then() {
    let mut d = five();
    assert!(d.pos.collapse_lowest());
    assert!(d.pos.collapse_highest());
    let (floor, ceil) = (Some(key(2.0)), Some(key(8.0)));
    assert_eq!((d.pos.floor(), d.pos.ceiling()), (floor, ceil));
    // The middle bucket (4.0, three rows) empties: both bounds stay.
    for _ in 0..3 {
        d.remove(Slot::of(&map(), 4.0), 1.0);
    }
    assert_eq!(d.positive().len(), 2);
    assert_eq!((d.pos.floor(), d.pos.ceiling()), (floor, ceil));
    // The floor's three rows leave: the floor goes, the ceiling stays.
    let mut low = d.clone();
    for _ in 0..3 {
        low.remove(Slot::of(&map(), 1.0), 1.0);
    }
    assert_eq!((low.pos.floor(), low.pos.ceiling()), (None, ceil));
    assert!(low.has_shape(true));
    // The ceiling's nine rows leave: the ceiling goes, the floor stays.
    for _ in 0..9 {
        d.remove(Slot::of(&map(), 16.0), 1.0);
    }
    assert_eq!((d.pos.floor(), d.pos.ceiling()), (floor, None));
    assert!(d.has_shape(true));
}

/// A store's memory is a key, a weight and a representative a bucket, and a
/// row count more under a window; a sketch's is both stores'.
#[test]
fn a_buckets_bytes_are_its_fields() {
    let plain = size_of::<i32>() + 2 * size_of::<f64>();
    let counted = plain + size_of::<u32>();
    assert_eq!(Store::bucket_bytes(false), plain as u64);
    assert_eq!(Store::bucket_bytes(true), counted as u64);
    let d = sketch(&[(1.0, 1.0), (5.0, 1.0), (9.0, 1.0), (-1.0, 1.0)], true);
    assert_eq!(d.positive().bytes(false), 3 * plain as u64);
    assert_eq!(d.positive().bytes(true), 3 * counted as u64);
    assert_eq!(d.negative().bytes(true), counted as u64);
    assert_eq!(d.heap_bytes(false), 4 * plain as u64);
    assert_eq!(d.heap_bytes(true), 4 * counted as u64);
}

/// A bucket whose rows are still counted but whose weight has rounded away
/// (a tiny row beside a large one that left) holds nothing to read: the
/// bucket lists skip it.
#[test]
fn a_bucket_of_no_weight_is_not_listed() {
    let mut d = sketch(&[(1.0, 1e-20), (1.0, 1.0), (4.0, 1.0)], true);
    d.remove(Slot::of(&map(), 1.0), 1.0);
    assert_eq!(d.weight_at(Slot::Pos(key(1.0))), 0.0);
    assert_eq!(d.rows_at(Slot::Pos(key(1.0))), 1);
    assert!(d.has_shape(true));
    let listed: Vec<_> = d.positive().buckets().collect();
    assert_eq!(listed, vec![(key(4.0), 1.0)]);
    let whole: Vec<_> = d.pos.reps_and_weights_whole().collect();
    assert_eq!(whole, vec![(rep(4.0), 1.0)]);
    let marked: Vec<_> = d.pos.reps_and_weights().collect();
    assert_eq!(marked, vec![(rep(4.0), 1.0, false)]);
}

/// The collapsed mark is the floor's and the ceiling's bucket alone: a bound
/// that no bucket holds (a sketch emptied for a window's sums and only partly
/// refilled) marks none.
#[test]
fn only_the_bounds_own_buckets_are_marked_collapsed() {
    let mut d = five();
    assert!(d.pos.collapse_lowest());
    assert!(d.pos.collapse_highest());
    let marks: Vec<bool> = d.pos.reps_and_weights().map(|(_, _, c)| c).collect();
    assert_eq!(marks, vec![true, false, true]);

    let mut again = d.emptied();
    again.add(&map(), Slot::of(&map(), 4.0), 1.0, true);
    assert_eq!(again.pos.floor(), Some(key(2.0)));
    assert_eq!(again.pos.ceiling(), Some(key(8.0)));
    let marked: Vec<_> = again.pos.reps_and_weights().collect();
    assert_eq!(marked, vec![(rep(4.0), 1.0, false)]);
}

/// The walks list the buckets in value order: the negative store from its
/// largest magnitude, negated, then the zero count, if any, then the positive
/// store; descending is the reverse.
#[test]
fn the_walks_list_every_bucket_in_value_order() {
    let rows = [(-8.0, 1.0), (-2.0, 2.0), (0.0, 3.0), (1.0, 4.0), (4.0, 5.0)];
    for zero in [true, false] {
        let rows: Vec<(f64, f64)> = rows
            .iter()
            .copied()
            .filter(|r| zero || r.0 != 0.0)
            .collect();
        let d = sketch(&rows, false);
        let want: Vec<(f64, f64)> = rows
            .iter()
            .map(|&(x, w)| match x {
                x if x < 0.0 => (-rep(-x), w),
                x if x > 0.0 => (rep(x), w),
                _ => (0.0, w),
            })
            .collect();
        let back: Vec<(f64, f64)> = want.iter().rev().copied().collect();
        assert_eq!(d.ascending_whole().collect::<Vec<_>>(), want);
        assert_eq!(d.descending_whole().collect::<Vec<_>>(), back);
        let mark = |v: &[(f64, f64)]| -> Vec<(f64, f64, bool)> {
            v.iter().map(|&(r, w)| (r, w, false)).collect()
        };
        assert_eq!(d.ascending().collect::<Vec<_>>(), mark(&want));
        assert_eq!(d.descending().collect::<Vec<_>>(), mark(&back));
    }
}

/// A collapsed store's walk carries the mark with its bucket, on the negative
/// side as on the positive.
#[test]
fn the_marked_walks_carry_the_mark_in_value_order() {
    let mut d = sketch(&[(-8.0, 1.0), (-4.0, 1.0), (-2.0, 1.0), (1.0, 1.0)], false);
    assert!(d.neg.collapse_lowest());
    let up = vec![
        (-rep(8.0), 1.0, false),
        (-rep(4.0), 2.0, true),
        (rep(1.0), 1.0, false),
    ];
    assert_eq!(d.ascending().collect::<Vec<_>>(), up);
    let down: Vec<_> = up.iter().rev().copied().collect();
    assert_eq!(d.descending().collect::<Vec<_>>(), down);
}

/// The weight is every bucket's and the zero count's.
#[test]
fn the_weight_is_the_stores_and_the_zero_count() {
    let d = sketch(&[(-3.0, 1.0), (0.0, 2.0), (5.0, 4.0), (9.0, 8.0)], false);
    assert_eq!(d.weight(), 15.0);
    assert_eq!(d.zero_weight(), 2.0);
    assert_eq!(d.positive().len(), 2);
    assert_eq!(d.negative().len(), 1);
    assert_eq!(
        d.negative().buckets().collect::<Vec<_>>(),
        [(key(3.0), 1.0)]
    );
    assert_eq!(sketch(&[(0.0, 2.5)], false).zero_weight(), 2.5);
}

/// Any one of the four bounds makes the sketch collapsed; none leaves it
/// whole.
#[test]
fn any_one_bound_makes_a_sketch_collapsed() {
    let d = sketch(&[(1.0, 1.0), (2.0, 1.0), (-1.0, 1.0), (-2.0, 1.0)], false);
    assert!(!d.collapsed());
    assert!(!DdSketch::default().collapsed());
    let cases: [fn(&mut DdSketch) -> bool; 4] = [
        |d| d.pos.collapse_lowest(),
        |d| d.pos.collapse_highest(),
        |d| d.neg.collapse_lowest(),
        |d| d.neg.collapse_highest(),
    ];
    for collapse in cases {
        let mut c = d.clone();
        assert!(collapse(&mut c));
        assert!(c.collapsed());
    }
}

/// One collapse takes the lowest end of the store with more buckets, the
/// positive one on a tie, and is refused where neither holds two.
#[test]
fn one_collapse_takes_the_fuller_store() {
    let rows = |pos: usize, neg: usize| -> DdSketch {
        let mut v: Vec<(f64, f64)> = (0..pos).map(|i| (2f64.powi(i as i32), 1.0)).collect();
        v.extend((0..neg).map(|i| (-(2f64.powi(i as i32)), 1.0)));
        sketch(&v, false)
    };
    for (pos, neg, want_pos, want_neg) in [
        (2, 3, 2, 2),
        (2, 2, 1, 2),
        (3, 2, 2, 2),
        (3, 0, 2, 0),
        (1, 2, 1, 1),
    ] {
        let mut d = rows(pos, neg);
        assert!(d.collapse_once(), "{pos} {neg}");
        assert_eq!(
            (d.positive().len(), d.negative().len()),
            (want_pos, want_neg),
            "{pos} {neg}"
        );
    }
    for (pos, neg) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let mut d = rows(pos, neg);
        let before = d.clone();
        assert!(!d.collapse_once(), "{pos} {neg}");
        assert_eq!(d, before);
    }
}

/// The fewest buckets a sketch can be collapsed to with a new slot: one a
/// store that holds or takes a bucket, and one more where the slot is above
/// its store's top, which no floor can take, unless a ceiling does.
#[test]
fn the_fewest_buckets_count_each_store_once_and_a_new_top() {
    let empty = DdSketch::default();
    assert_eq!(empty.least_len_with(None), 0);
    assert_eq!(empty.least_len_with(Some(Slot::Zero)), 0);
    assert_eq!(empty.least_len_with(Some(Slot::Pos(key(1.0)))), 1);
    assert_eq!(empty.least_len_with(Some(Slot::Neg(key(1.0)))), 1);

    let d = sketch(&[(1.0, 1.0), (4.0, 1.0)], false);
    assert_eq!(d.least_len_with(None), 1);
    assert_eq!(d.least_len_with(Some(Slot::Pos(key(2.0)))), 1);
    assert_eq!(d.least_len_with(Some(Slot::Pos(key(4.0)))), 1);
    assert_eq!(d.least_len_with(Some(Slot::Pos(key(8.0)))), 2);
    assert_eq!(d.least_len_with(Some(Slot::Neg(key(8.0)))), 2);

    let both = sketch(&[(1.0, 1.0), (4.0, 1.0), (-1.0, 1.0)], false);
    assert_eq!(both.least_len_with(None), 2);
    assert_eq!(both.least_len_with(Some(Slot::Neg(key(9.0)))), 3);
    assert_eq!(both.least_len_with(Some(Slot::Pos(key(9.0)))), 3);

    let mut capped = sketch(&[(1.0, 1.0), (4.0, 1.0), (16.0, 1.0)], false);
    assert!(capped.pos.collapse_highest());
    assert_eq!(capped.least_len_with(Some(Slot::Pos(key(64.0)))), 1);
}

/// The buckets with a slot added are its store's with it and the other
/// store's.
#[test]
fn the_buckets_with_a_slot_count_both_stores() {
    let d = sketch(&[(1.0, 1.0), (4.0, 1.0), (-1.0, 1.0)], false);
    assert_eq!(d.buckets_len(), 3);
    assert_eq!(d.len_with(Slot::Zero), 3);
    assert_eq!(d.len_with(Slot::Pos(key(4.0))), 3);
    assert_eq!(d.len_with(Slot::Pos(key(9.0))), 4);
    assert_eq!(d.len_with(Slot::Neg(key(1.0))), 3);
    assert_eq!(d.len_with(Slot::Neg(key(9.0))), 4);
}

/// An emptied sketch keeps its bounds and no rows; settling drops the bounds
/// no row reaches and keeps one a row does.
#[test]
fn an_emptied_sketch_keeps_its_bounds_until_settled() {
    let mut d = sketch(
        &[
            (1.0, 1.0),
            (2.0, 1.0),
            (4.0, 1.0),
            (-1.0, 1.0),
            (-2.0, 1.0),
            (-4.0, 1.0),
        ],
        false,
    );
    assert!(d.pos.collapse_lowest());
    assert!(d.pos.collapse_highest());
    assert!(d.neg.collapse_lowest());
    assert!(d.neg.collapse_highest());
    let mut e = d.emptied();
    assert!(e.is_empty());
    assert_eq!(e.pos.floor(), d.pos.floor());
    assert_eq!(e.pos.ceiling(), d.pos.ceiling());
    assert_eq!(e.neg.floor(), d.neg.floor());
    assert_eq!(e.neg.ceiling(), d.neg.ceiling());
    // A row below every bound joins the floor's bucket.
    e.add(&map(), Slot::of(&map(), 0.5), 1.0, false);
    e.settle_floors();
    assert_eq!(e.pos.floor(), d.pos.floor());
    assert_eq!(e.pos.ceiling(), d.pos.ceiling());
    assert_eq!(e.neg.floor(), None);
    assert_eq!(e.neg.ceiling(), None);
}

/// A sketch built from merged parts is the one those buckets and floors make.
#[test]
fn merged_parts_make_the_sketch_they_name() {
    let mut want = sketch(
        &[
            (1.0, 1.0),
            (2.0, 2.0),
            (4.0, 3.0),
            (-1.0, 4.0),
            (-8.0, 5.0),
            (0.0, 6.0),
        ],
        false,
    );
    assert!(want.pos.collapse_lowest());
    let got = DdSketch::from_merged_parts(
        &map(),
        vec![key(2.0), key(4.0)],
        vec![3.0, 3.0],
        Some(key(2.0)),
        vec![key(1.0), key(8.0)],
        vec![4.0, 5.0],
        None,
        6.0,
    );
    assert_eq!(got, want);
    assert!(got.has_shape(false));
}

/// A slot's weight and rows are its bucket's, the zero count's for zero, and
/// none for a slot nothing holds.
#[test]
fn a_slots_weight_and_rows_are_its_buckets() {
    let d = sketch(
        &[
            (3.0, 1.5),
            (3.0, 2.0),
            (-5.0, 4.0),
            (0.0, 0.5),
            (0.0, 0.25),
            (0.0, 0.5),
        ],
        true,
    );
    let slots = [
        (Slot::Pos(key(3.0)), 3.5, 2),
        (Slot::Neg(key(5.0)), 4.0, 1),
        (Slot::Zero, 1.25, 3),
        (Slot::Pos(key(100.0)), 0.0, 0),
        (Slot::Neg(key(100.0)), 0.0, 0),
    ];
    for (slot, weight, rows) in slots {
        assert_eq!(d.weight_at(slot), weight, "{slot:?}");
        assert_eq!(d.rows_at(slot), rows, "{slot:?}");
    }
}

/// Decay multiplies every weight, the zero count's too; a bucket whose weight
/// underflows goes, and its bound with it.
#[test]
fn decay_scales_every_weight_and_drops_what_underflows() {
    let mut d = sketch(&[(1.0, 4.0), (-2.0, 8.0), (0.0, 2.0), (8.0, 6.0)], false);
    d.decay(0.25);
    assert_eq!(d.weight_at(Slot::Pos(key(1.0))), 1.0);
    assert_eq!(d.weight_at(Slot::Pos(key(8.0))), 1.5);
    assert_eq!(d.weight_at(Slot::Neg(key(2.0))), 2.0);
    assert_eq!(d.zero_weight(), 0.5);

    // A bucket in the middle and the top one underflow.
    let mut d = sketch(
        &[(1.0, 1.0), (2.0, 1e-300), (4.0, 1.0), (8.0, 1e-300)],
        false,
    );
    assert!(d.pos.collapse_highest());
    d.pos.w[2] = 1e-300;
    assert_eq!(d.pos.ceiling(), Some(key(4.0)));
    d.decay(1e-30);
    assert_eq!(
        d.positive().buckets().collect::<Vec<_>>(),
        [(key(1.0), 1e-30)]
    );
    assert_eq!(d.positive().len(), 1);
    assert_eq!(d.pos.ceiling(), None);
    assert!(d.has_shape(false));

    // The floor's bucket underflows: the floor goes.
    let mut d = sketch(&[(1.0, 1e-300), (2.0, 1e-300), (4.0, 1.0)], false);
    assert!(d.pos.collapse_lowest());
    d.decay(1e-30);
    assert_eq!(d.pos.floor(), None);
    assert_eq!(d.positive().len(), 1);
}

/// A reset sketch is a new one.
#[test]
fn a_reset_sketch_holds_nothing() {
    let mut d = five();
    assert!(d.pos.collapse_lowest());
    d.reset();
    assert_eq!(d, DdSketch::default());
}

/// A restored store has strictly ascending real keys, finite weights, above 0
/// without a window and at least 0 under one, and its bounds at its ends.
#[test]
fn a_store_that_no_rows_could_make_is_refused() {
    let base = five();
    assert!(base.has_shape(true));
    let plain = sketch(&[(1.0, 1.0), (4.0, 1.0)], false);
    assert!(plain.has_shape(false));
    let bad = |f: &dyn Fn(&mut DdSketch)| -> bool {
        let mut d = base.clone();
        f(&mut d);
        d.has_shape(true)
    };
    assert!(!bad(&|d| d.pos.keys[1] = d.pos.keys[0]));
    assert!(!bad(&|d| d.pos.keys[0] = NO_BOUND));
    assert!(!bad(&|d| d.pos.w[1] = -1.0));
    assert!(!bad(&|d| d.pos.w[1] = f64::INFINITY));
    assert!(!bad(&|d| d.pos.w[1] = f64::NAN));
    assert!(
        bad(&|d| d.pos.w[1] = 0.0),
        "a counted bucket may round to 0"
    );

    for w in [0.0, -1.0, f64::INFINITY] {
        let mut d = plain.clone();
        d.pos.w[1] = w;
        assert!(!d.has_shape(false), "{w}");
    }

    // The bounds name the end buckets.
    let mut d = base.clone();
    assert!(d.pos.collapse_lowest());
    assert!(d.pos.collapse_highest());
    assert!(d.has_shape(true));
    let mut c = d.clone();
    c.pos.floor = c.pos.keys[1];
    assert!(!c.has_shape(true));
    let mut c = d;
    c.pos.ceiling = c.pos.keys[0];
    assert!(!c.has_shape(true));
}

/// The zero count's rows are kept under a window alone, and a weight there
/// without a row is refused.
#[test]
fn the_zero_counts_rows_are_the_windows() {
    let plain = sketch(&[(0.0, 2.0)], false);
    assert!(plain.has_shape(false));
    let counted = sketch(&[(0.0, 2.0)], true);
    assert!(counted.has_shape(true));
    // Rows counted where there is no window.
    assert!(!counted.has_shape(false));
    // Weight with no row under a window.
    assert!(!plain.has_shape(true));
    let mut d = counted;
    d.zero_w = 0.0;
    d.zero_n = 0;
    assert!(d.has_shape(true));
}

/// A bound is written only once there is one, and the value that stands for
/// none is refused on the way in.
#[test]
fn a_bound_is_written_only_once_it_exists() {
    let mut d = sketch(&[(1.0, 1.0), (2.0, 1.0), (4.0, 1.0)], false);
    let v = serde_json::to_value(&d).unwrap();
    assert!(v["pos"].get("floor").is_none(), "{v}");
    assert!(v["pos"].get("ceiling").is_none(), "{v}");
    assert!(d.pos.collapse_lowest());
    let v = serde_json::to_value(&d).unwrap();
    assert_eq!(v["pos"]["floor"], serde_json::json!(key(2.0)));
    assert!(v["neg"].get("floor").is_none(), "{v}");
    let mut bad = v.clone();
    bad["pos"]["floor"] = serde_json::json!(i32::MIN);
    let err = serde_json::from_value::<DdSketch>(bad).unwrap_err();
    assert!(err.to_string().contains("bound key"), "{err}");
}
