//! The store's own upkeep, each held to the definition in the module's and
//! the functions' docs: a half's room and buckets, the weight and its decay,
//! folding the decay in and letting small buckets go, adding a value, moving
//! every value, spreading a weight over an interval, what a restored sketch
//! must hold, and the bytes held.

use super::*;

/// The smallest magnitude a half buckets: nearer 0 is held as 0.
const MIN: f64 = f64::MIN_POSITIVE;

/// A half of `len` buckets of weight 1 from the bucket 0, its room for
/// `room` of them.
fn half(len: usize, room: usize) -> Side32 {
    let mut s = Side32::new(true);
    s.buckets = Vec::with_capacity(room);
    s.buckets.resize(len, 1.0);
    assert_eq!(s.buckets.capacity(), room, "the premise: the room as made");
    s
}

/// A half is given half as much again as it holds only where the bucket asked
/// for is past its room, on either side of its buckets; and never more than a
/// half can hold. One with room, or with no bucket yet, is given none.
#[test]
fn a_half_is_given_room_only_past_its_room() {
    // Above and below the buckets, one past a full half of ten.
    for k in [10, -1] {
        let mut s = half(10, 10);
        s.room_for(k);
        assert_eq!(s.buckets.capacity(), 15, "bucket {k}");
        assert_eq!(s.buckets.len(), 10);
    }
    // The room is there: the last bucket that fits (eleven and twelve of
    // twelve), and one already held.
    for k in [10, 11, 5] {
        let mut s = half(10, 12);
        s.room_for(k);
        assert_eq!(s.buckets.capacity(), 12, "bucket {k}");
    }
    let mut full = half(10, 10);
    full.room_for(5);
    assert_eq!(full.buckets.capacity(), 10, "a bucket already held");
    // One further out than half as many again: room to it.
    let mut far = half(10, 10);
    far.room_for(29);
    assert_eq!(far.buckets.capacity(), 30);
    // No bucket yet: the first one's room is its own affair.
    let mut none = Side32::new(true);
    none.room_for(50);
    assert_eq!(none.buckets.capacity(), 0);
    // A band of 6 octaves of 32 buckets either way, and the middle one.
    let mut wide = half(300, 300);
    wide.room_for(300);
    assert_eq!(wide.buckets.capacity(), 385);
}

/// `reach` leaves a half holding every bucket from `first` to `last`: new
/// ones empty, below or above, and those held where they were.
#[test]
fn a_reach_holds_every_bucket_asked_for() {
    let start = || {
        let mut s = Side32::new(true);
        s.lo = 10;
        s.buckets = vec![1.0, 2.0];
        s
    };
    for (first, last, lo, want) in [
        (10, 11, 10, vec![1.0, 2.0]),
        (11, 11, 10, vec![1.0, 2.0]),
        (7, 9, 7, vec![0.0, 0.0, 0.0, 1.0, 2.0]),
        (10, 14, 10, vec![1.0, 2.0, 0.0, 0.0, 0.0]),
        (8, 12, 8, vec![0.0, 0.0, 1.0, 2.0, 0.0]),
        (12, 14, 10, vec![1.0, 2.0, 0.0, 0.0, 0.0]),
    ] {
        let mut s = start();
        s.reach(first, last);
        assert_eq!((s.lo, &s.buckets), (lo, &want), "{first} to {last}");
    }
    // An empty half starts at `first`, wherever it last stood.
    let mut s = Side32::new(true);
    s.lo = 99;
    s.reach(5, 8);
    assert_eq!((s.lo, s.buckets), (5, vec![0.0; 4]));
}

/// Each half is reserved room for the buckets from the least to the greatest
/// of the magnitudes of its sign, so that adding the values then makes none:
/// no room for a 0, a magnitude too small to bucket, or the other sign's
/// values.
#[test]
fn room_is_reserved_for_the_span_of_each_signs_values() {
    let r = [-1.5, -4.0, 3.0, 16.0, 0.0, -0.0, 5e-320, -5e-320];
    let mut q = LevelSketch::new(1.0, 1.0);
    q.reserve_for(&r);
    // 32 buckets an octave: from 1.5, half way up its octave, to 4 is 1.5
    // octaves of 32 and the last one; from 3, half way up, to 16 is 2.5.
    let want = (49, 81);
    assert_eq!((q.neg.buckets.capacity(), q.pos.buckets.capacity()), want);
    for v in r {
        q.add(v, 1.0);
    }
    assert_eq!((q.neg.buckets.len(), q.pos.buckets.len()), want);
    assert_eq!((q.neg.buckets.capacity(), q.pos.buckets.capacity()), want);
    // One value of a sign is one bucket; a sign with none gets none.
    let mut one = LevelSketch::new(1.0, 1.0);
    one.reserve_for(&[5.0, 0.0]);
    assert_eq!(
        (one.neg.buckets.capacity(), one.pos.buckets.capacity()),
        (0, 1)
    );
    // No more than a half can hold, however far apart.
    let mut wide = LevelSketch::new(1.0, 1.0);
    wide.reserve_for(&[1e-6, 1e6]);
    assert_eq!(wide.pos.buckets.capacity(), 385);
}

/// A sketch of 2 at -1, 3 at 3 and 5 at 0.
fn three() -> LevelSketch {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(-1.0, 2.0);
    q.add(3.0, 3.0);
    q.add(0.0, 5.0);
    q
}

fn stored(s: &Side32) -> f64 {
    s.buckets.iter().sum()
}

/// The weight held is both halves and what is at 0, decayed.
#[test]
fn the_weight_is_every_part_of_it_decayed() {
    let mut q = three();
    assert_eq!((q.total(), q.weight()), (10.0, 10.0));
    q.age(0.5);
    // Stored as added, the decay beside it.
    assert_eq!((q.total(), q.weight(), q.scale), (10.0, 5.0, 0.5));
    q.age(0.5);
    assert_eq!((q.weight(), q.scale), (2.5, 0.25));
}

/// The decay is folded into the buckets once it passes `2^-64`, not at it:
/// after 64 halvings the buckets hold the weights as added with `2^-64` beside
/// them, and the 65th folds it in, every part alike.
#[test]
fn the_decay_is_folded_in_once_it_passes_two_to_the_minus_64() {
    let mut q = three();
    for _ in 0..64 {
        q.age(0.5);
    }
    assert_eq!(q.scale, RENORM);
    assert_eq!((stored(&q.neg), stored(&q.pos), q.zero), (2.0, 3.0, 5.0));
    q.age(0.5);
    let s = 0.5 * RENORM;
    assert_eq!(q.scale, 1.0);
    assert_eq!(
        (stored(&q.neg), stored(&q.pos), q.zero),
        (2.0 * s, 3.0 * s, 5.0 * s)
    );
    assert_eq!(q.weight(), 10.0 * s);
}

/// Folding the decay in multiplies what is at 0, every bucket and the weight
/// past each band by it.
#[test]
fn a_fold_multiplies_every_part_by_the_decay() {
    let mut q = three();
    q.scale = 0.5;
    (q.under, q.over) = (Past { at: -1.0, w: 1.0 }, Past { at: 3.0, w: 3.0 });
    q.rescale();
    assert_eq!(q.scale, 1.0);
    assert_eq!((stored(&q.neg), stored(&q.pos), q.zero), (1.0, 1.5, 2.5));
    // What is known of the values past the band is where it was, at its weight.
    assert_eq!(q.under, Past { at: -1.0, w: 0.5 });
    assert_eq!(q.over, Past { at: 3.0, w: 1.5 });
}

/// The sketch of the floor tests: 4 at -1, 6 at 1, 10 at 0, and `tiny` at 4,
/// the outermost bucket, so that it can be trimmed.
fn with_an_outlier(tiny: f64) -> LevelSketch {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(-1.0, 4.0);
    q.add(1.0, 6.0);
    q.add(0.0, 10.0);
    q.add(4.0, tiny);
    q
}

/// The same with what is at 0 `tiny` and the rest 4 and 16.
fn with_little_at_0(tiny: f64) -> LevelSketch {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(-1.0, 4.0);
    q.add(1.0, 16.0);
    q.add(0.0, tiny);
    q
}

/// A share of the whole weight under `1e-12`: of the 20 here, 2e-11. A bucket
/// of 1.5e-11 is under it and one of 2.5e-11 is over it.
const UNDER: f64 = 1.5e-11;
const OVER: f64 = 2.5e-11;

/// Folding the decay in, and moving the values, let go of the buckets, and of
/// what is at 0, under `1e-12` of all the weight held, the two halves and 0
/// together: each side of that share.
#[test]
fn a_part_under_a_millionth_of_a_millionth_is_let_go() {
    let fold: fn(&mut LevelSketch) = LevelSketch::rescale;
    // A move by 0 leaves each value in its bucket.
    let moved: fn(&mut LevelSketch) = |q| q.shift(0.0);
    for (what, f) in [("folded", fold), ("moved", moved)] {
        for (tiny, stays) in [(UNDER, false), (OVER, true)] {
            let mut q = with_an_outlier(tiny);
            f(&mut q);
            let want = if stays { 6.0 + tiny } else { 6.0 };
            assert_eq!(stored(&q.pos), want, "{what} {tiny:e}");
            // The bucket of 4 is 64 above that of 1.
            assert_eq!(q.pos.buckets.len() > 1, stays, "{what} {tiny:e}");
            assert_eq!((stored(&q.neg), q.zero), (4.0, 10.0), "{what}");
        }
    }
    for (tiny, stays) in [(UNDER, false), (OVER, true)] {
        let mut q = with_little_at_0(tiny);
        q.rescale();
        assert_eq!(q.zero, if stays { tiny } else { 0.0 }, "{tiny:e}");
        assert_eq!((stored(&q.neg), stored(&q.pos)), (4.0, 16.0));
    }
}

/// A value that is not finite, or a weight that is not finite and above 0, is
/// not held: the sketch is as it was, to the last bucket.
#[test]
fn what_is_no_value_or_no_weight_leaves_the_sketch_as_it_was() {
    let new = LevelSketch::new(1.0, 1.0);
    for (v, w) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        let mut q = new.clone();
        q.add(v, w);
        assert_eq!(q, new, "{v} at {w}");
    }
}

/// A value added after a decay weighs what it was added at, the weight held
/// before it decayed.
#[test]
fn a_value_is_added_at_its_own_weight_whatever_the_decay() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(1.0, 1.0);
    q.age(0.5);
    q.add(-1.0, 3.0);
    assert_eq!(q.weight(), 3.5);
}

/// A value goes to the half of its sign; either 0 is held at 0, weights adding
/// up; the smallest normal magnitude is a value, not a 0.
#[test]
fn a_value_goes_to_its_half_or_to_0() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(-1.0, 2.0);
    q.add(1.0, 3.0);
    assert_eq!((stored(&q.neg), stored(&q.pos), q.zero), (2.0, 3.0, 0.0));
    q.add(0.0, 1.0);
    q.add(-0.0, 2.0);
    assert_eq!((stored(&q.neg), stored(&q.pos), q.zero), (2.0, 3.0, 3.0));
    for (v, neg, pos) in [(MIN, 0.0, 1.0), (-MIN, 1.0, 0.0)] {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.add(v, 1.0);
        assert_eq!((stored(&q.neg), stored(&q.pos), q.zero), (neg, pos, 0.0));
    }
    let mut under = LevelSketch::new(1.0, 1.0);
    under.add(0.5 * MIN, 1.0);
    assert_eq!((stored(&under.pos), under.zero), (0.0, 1.0));
}

/// `Σ w` of a weight spread evenly over `[a, b]`: the length under 0 to the
/// half of the negative values, that over it to the positive.
#[test]
fn an_interval_is_shared_between_the_halves_by_length() {
    for (a, b, neg, pos) in [
        // Over 0: a quarter and three quarters.
        (-1.0, 3.0, 1.0, 3.0),
        (-3.0, 1.0, 3.0, 1.0),
        // On one side.
        (-3.0, -1.0, 4.0, 0.0),
        (1.0, 3.0, 0.0, 4.0),
        // Ending or starting at 0.
        (-2.0, 0.0, 4.0, 0.0),
        (0.0, 2.0, 0.0, 4.0),
    ] {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.spread(a, b, 4.0);
        assert!(
            (stored(&q.neg) - neg).abs() < 1e-12,
            "[{a}, {b}]: {}",
            stored(&q.neg)
        );
        assert!(
            (stored(&q.pos) - pos).abs() < 1e-12,
            "[{a}, {b}]: {}",
            stored(&q.pos)
        );
        assert_eq!(q.zero, 0.0, "[{a}, {b}]");
        // The outermost bucket of each half is the one its end is in.
        for (side, end) in [(&q.neg, -a), (&q.pos, b)] {
            if end > 0.0 {
                assert_eq!(side.end(), index32(end), "[{a}, {b}]");
            }
        }
    }
}

/// What is nearer 0 than a half's least bucket is added to what is at 0, from
/// either side of 0 and from a point there.
#[test]
fn an_interval_too_near_0_to_bucket_adds_to_0() {
    // (a, b, what goes to 0, to the negative half, to the positive) of 3.
    for (a, b, zero, neg, pos) in [
        // A third of it under 0, too near to bucket; the rest a bucket.
        (-0.5 * MIN, MIN, 1.0, 0.0, 2.0),
        (-MIN, 0.5 * MIN, 1.0, 2.0, 0.0),
        (-0.5 * MIN, -0.25 * MIN, 3.0, 0.0, 0.0),
        (0.25 * MIN, 0.5 * MIN, 3.0, 0.0, 0.0),
        (0.0, 0.0, 3.0, 0.0, 0.0),
    ] {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.zero = 5.0;
        q.spread(a, b, 3.0);
        assert_eq!(
            (q.zero, stored(&q.neg), stored(&q.pos)),
            (5.0 + zero, neg, pos),
            "[{a:e}, {b:e}]"
        );
    }
}

/// A move of a value that leaves it from 0 up spreads it over the positive
/// half, one that leaves it down to 0 over the negative: by a bucket's own
/// edge, where one end of the moved bucket is 0.
#[test]
fn a_move_to_an_edge_at_0_leaves_nothing_at_0() {
    // The bucket of 1 is [1, 1 + 1/32).
    for (v, by) in [(1.0, -1.0), (-1.0, 1.0)] {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.add(v, 2.0);
        q.shift(by);
        let (own, other) = if v > 0.0 {
            (&q.pos, &q.neg)
        } else {
            (&q.neg, &q.pos)
        };
        assert!((stored(own) - 2.0).abs() < 1e-12, "{v}: {}", stored(own));
        assert_eq!((stored(other), q.zero), (0.0, 0.0), "{v}");
    }
}

/// A move that brings values from both halves into one, octaves apart, folds
/// what is past the band: a half holds no more than a band's buckets.
#[test]
fn a_move_keeps_a_half_within_its_band() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(1e7, 1.0);
    q.add(-1.0, 1.0);
    q.shift(1_000.0);
    // Both are positive now, 1e7 + 1000 and about 999: over 13 octaves.
    assert_eq!(stored(&q.neg), 0.0);
    assert!(q.pos.buckets.len() <= 385, "{}", q.pos.buckets.len());
    assert!(q.has_shape());
    assert!((q.weight() - 2.0).abs() < 1e-12, "{}", q.weight());
}

/// A read asks `kept` only for a sketch with a finite weight above 0 and a
/// point that is a number; the rest read 0.
#[test]
fn a_read_of_nothing_asks_nothing() {
    let asked = std::cell::Cell::new(false);
    let kept = |_| {
        asked.set(true);
        1.0
    };
    let empty = LevelSketch::new(1.0, 1.0);
    let mut one = empty.clone();
    one.add(2.0, 1.0);
    let mut endless = empty.clone();
    endless.add(2.0, 1e308);
    endless.add(-2.0, 1e308);
    assert_eq!(endless.total(), f64::INFINITY);
    for (what, q, c) in [
        ("empty", &empty, 0.0),
        ("empty, past 0", &empty, 3.0),
        ("no number", &one, f64::NAN),
        ("endless point", &one, f64::INFINITY),
        ("endless weight", &endless, 0.0),
    ] {
        assert_eq!(q.off(c, 0.5, 1.0, kept), 0.0, "{what}");
        assert!(!asked.get(), "{what}");
    }
    one.off(0.0, 0.5, 1.0, kept);
    assert!(asked.get(), "the premise: a read asks");
}

/// A restored sketch: each half's own shape, anchored and within the band, a
/// finite weight at 0 not under it, and a decay above 0 and at most 1. One
/// thing wrong at a time, at each edge of each.
#[test]
fn a_restored_sketch_is_refused_for_each_thing_wrong() {
    let good = three();
    assert!(good.has_shape());
    for (what, ok, set) in [
        ("0 at 0", true, (|q| q.zero = 0.0) as fn(&mut LevelSketch)),
        ("a decay of 1", true, |q| q.scale = 1.0),
        ("a small decay", true, |q| q.scale = 1e-30),
        ("under 0 at 0", false, |q| q.zero = -1.0),
        ("endless at 0", false, |q| q.zero = f64::INFINITY),
        ("no number at 0", false, |q| q.zero = f64::NAN),
        ("no decay left", false, |q| q.scale = 0.0),
        ("a decay under 0", false, |q| q.scale = -0.5),
        ("a decay over 1", false, |q| q.scale = 1.5),
        ("no number for a decay", false, |q| q.scale = f64::NAN),
    ] {
        let mut q = good.clone();
        set(&mut q);
        assert_eq!(q.has_shape(), ok, "{what}");
    }
    for side in [
        (|q| &mut q.neg) as fn(&mut LevelSketch) -> &mut Side32,
        |q| &mut q.pos,
    ] {
        for (what, ok, set) in [
            (
                "a band's buckets",
                true,
                (|s| s.buckets.resize(385, 0.0)) as fn(&mut Side32),
            ),
            ("one past them", false, |s| s.buckets.resize(386, 0.0)),
            ("no anchor", false, |s| s.anchor = None),
            ("a total under 0", false, |s| s.total = -1.0),
        ] {
            let mut q = good.clone();
            set(side(&mut q));
            assert_eq!(q.has_shape(), ok, "{what}");
        }
    }
}

/// The bytes held are the sketch's own and 8 a bucket, of both halves.
#[test]
fn the_bytes_held_are_the_sketch_and_its_buckets() {
    let mut q = LevelSketch::new(1.0, 1.0);
    let own = std::mem::size_of::<LevelSketch>() as u64;
    assert_eq!(q.held_bytes(), own);
    q.neg.buckets = vec![0.0; 3];
    q.pos.buckets = vec![0.0; 5];
    assert_eq!(q.held_bytes(), own + 8 * 8);
}

/// A move puts the half `by` points to first, then what is at 0, then the
/// other, so the mirrored values moved the other way are summed in the same
/// order. Where all three meet in one bucket, weights of 1, `2^-53` and
/// `2^-53` come to 1 in that order, each small one a tie rounded down, and to
/// more in the other.
#[test]
fn a_move_sums_the_half_it_points_to_first() {
    let small = f64::EPSILON / 2.0;
    for sign in [1.0, -1.0] {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.add(sign * 1e-3, 1.0);
        q.add(-sign * 1e-3, small);
        q.add(0.0, small);
        // Every value lands in the bucket of 1.01, [1, 1 + 1/32).
        q.shift(sign * 1.01);
        let (own, other) = if sign > 0.0 {
            (&q.pos, &q.neg)
        } else {
            (&q.neg, &q.pos)
        };
        assert_eq!(own.buckets, vec![1.0], "{sign}");
        assert!(other.buckets.is_empty() && q.zero == 0.0, "{sign}");
    }
}
