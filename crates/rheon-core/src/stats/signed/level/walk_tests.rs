//! The walk of the ranks' window: when it ends, and what it asks of a bucket
//! that lies beyond it.

use super::*;

/// The window over ranks 2 to 6, the walk coming down from rank 10.
fn down() -> Window<false> {
    Window::new(10.0, (2.0, 6.0))
}

/// The same walked up from rank 0.
fn up() -> Window<true> {
    Window::new(0.0, (2.0, 6.0))
}

/// The walk goes on until the window is behind, and no further: the bucket
/// that ends the window ends it.
#[test]
fn the_walk_ends_with_the_bucket_that_passes_the_window() {
    let ends = || (0.0, 1.0);
    let mut w = down();
    let went: Vec<bool> = (0..9).map(|_| w.take(1.0, ends)).collect();
    // Down from 10: after the eighth bucket the walk stands at rank 2.
    assert_eq!(
        went,
        [true, true, true, true, true, true, true, false, false]
    );
    let mut w = up();
    let went: Vec<bool> = (0..9).map(|_| w.take(1.0, ends)).collect();
    // Up from 0: after the sixth it stands at rank 6.
    assert_eq!(
        went,
        [true, true, true, true, true, false, false, false, false]
    );
    // A bucket of no weight moves nothing and ends nothing.
    let mut w = down();
    assert!(w.take(0.0, ends) && w.take(-0.0, ends));
    assert_eq!((w.rest, w.seen, w.sum), (10.0, 0.0, 0.0));
}

/// A bucket's ends are asked only where the window has some of it: one that
/// only touches it adds nothing.
#[test]
fn a_bucket_that_touches_the_window_is_not_asked_for_its_ends() {
    let unasked = || panic!("asked of a bucket outside the window");
    let mut w = down();
    // Ranks 10 down to 6, the window's top.
    w.take(4.0, unasked);
    assert_eq!((w.rest, w.seen), (6.0, 0.0));
    let mut w = up();
    // Ranks 0 up to 2, the window's bottom.
    w.take(2.0, unasked);
    assert_eq!((w.rest, w.seen), (2.0, 0.0));
    // Past it, the same.
    let mut w = down();
    w.take(8.0, || (0.0, 0.0));
    w.take(2.0, unasked);
}

/// The mean over the window of the distances spread along each bucket, the
/// nearer end at the higher rank whichever way the walk goes.
#[test]
fn a_window_takes_the_part_of_each_bucket_it_covers() {
    // Down from 10, a bucket of weight 5 at distances 1 to 6: ranks 10 to 5,
    // of which the window has 6 to 5, the far fifth: distances 5 to 6.
    let mut w = down();
    w.take(5.0, || (1.0, 6.0));
    assert_eq!((w.seen, w.sum), (1.0, 5.5));
    // Then ranks 5 to 1 at distances 6 to 10: all of 5 to 2 in the window,
    // three quarters of the bucket, distances 6 to 9.
    w.take(4.0, || (6.0, 10.0));
    assert_eq!((w.seen, w.sum), (4.0, 5.5 + 3.0 * 7.5));
    // Up from 0, ranks 0 to 3 at distances 9 down to 6 from the point, the
    // far end first: the window has ranks 2 to 3, distances 6 to 7.
    let mut w = up();
    w.take(3.0, || (6.0, 9.0));
    assert_eq!((w.seen, w.sum), (1.0, 6.5));
}

/// A window of no rows covers no ranks, and reads no distance.
#[test]
fn a_window_of_no_rows_reads_nothing() {
    let mut q = LevelSketch::new(1.0, 1.0);
    for v in [1.0, 2.0, 3.0, -1.0] {
        q.add(v, 1.0);
    }
    for c in [0.0, 1.5, -7.0] {
        for tau in [0.2, 0.5, 0.9] {
            assert_eq!(q.off(c, tau, 0.0, |_| 1.0), 0.0, "{c} {tau}");
        }
    }
}

/// Twelve buckets of weight 1, one to each value from 1 up by a bucket's width.
fn twelve() -> Side32 {
    let mut q = LevelSketch::new(1.0, 1.0);
    for k in 0..12 {
        q.add(1.0 + f64::from(k) / 32.0, 1.0);
    }
    assert_eq!(q.pos.buckets, [1.0; 12]);
    q.pos
}

/// The weight under a point is summed from the end nearer to it, so no more
/// than half the buckets are added.
#[test]
fn a_point_is_placed_by_the_shorter_run_of_buckets() {
    let side = twelve();
    for i in 0..12 {
        let far = 1.0 + (f64::from(i) + 0.5) / 32.0;
        let before = switches::SUMMED.with(std::cell::Cell::get);
        let (at, under) = side.place(far).unwrap();
        let summed = switches::SUMMED.with(std::cell::Cell::get) - before;
        assert_eq!(at, i as usize);
        assert_eq!(under, f64::from(i) + 0.5);
        assert_eq!(summed, i.min(12 - i) as usize, "bucket {i}");
    }
}

/// The least normal magnitude is a value, not the zero: what is held as 0 is
/// all under it.
#[test]
fn the_least_normal_point_is_above_the_zero() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(0.0, 1.0);
    q.add(1.0, 1.0);
    let share = |c: f64| {
        let seen = std::cell::Cell::new(f64::NAN);
        q.off(c, 0.25, 0.01, |d| {
            seen.set(d);
            0.0
        });
        seen.get()
    };
    // Half the weight under it, of which a quarter is asked.
    assert_eq!(share(f64::MIN_POSITIVE), 0.25);
    assert_eq!(share(0.0), 0.0);
    assert_eq!(share(f64::MIN_POSITIVE / 2.0), 0.0);
}

/// A weight spread from 0 covers the two bands' 12 octaves under its top, each
/// bucket by its length, what lies nearer 0 going to the lowest.
#[test]
fn a_spread_from_zero_covers_twelve_octaves() {
    let mut side = Side32::new(true);
    assert_eq!(side.spread(0.0, 1.0, 1.0), 0.0);
    // From 2^-12 to the bucket 1 starts: 12 octaves of 32 and one more.
    assert_eq!((side.lo, side.buckets.len()), (-12 * 32, 385));
    let first = 2f64.powi(-12) * (1.0 + 1.0 / 32.0);
    assert_eq!(side.buckets[0], first);
    // The last whole bucket is [1 - 1/64, 1); the one 1 starts holds nothing.
    assert_eq!(side.buckets[383], 1.0 / 64.0);
    assert_eq!(side.buckets[384], 0.0);
}

/// The least normal magnitude is a value: a spread reaching it is held in a
/// bucket, and only one under it is a zero's weight.
#[test]
fn a_spread_up_to_the_least_normal_magnitude_is_held() {
    let mut side = Side32::new(true);
    assert_eq!(side.spread(0.0, f64::MIN_POSITIVE, 3.0), 0.0);
    assert_eq!(side.buckets, [3.0]);
    let mut side = Side32::new(true);
    assert_eq!(side.spread(0.0, f64::MIN_POSITIVE / 2.0, 3.0), 3.0);
    assert!(side.buckets.is_empty());
}

/// Where a row needs a bucket past the capacity, room is made for half as many
/// buckets again as are held, and for no more than a half can hold.
#[test]
fn room_is_made_for_half_as_many_buckets_again() {
    // Buckets 0 to `n - 1`, at just that capacity.
    let held = |n: i32| {
        let mut q = LevelSketch::new(1.0, 1.0);
        q.reserve_for(&[edge(0), edge(n - 1)]);
        q.add(edge(0), 1.0);
        q.add(edge(n - 1), 1.0);
        let got = (q.pos.buckets.len(), q.pos.buckets.capacity());
        assert_eq!(got, (n as usize, n as usize));
        q
    };
    // A value within what is held asks for none.
    let mut q = held(100);
    q.add(edge(50), 1.0);
    assert_eq!(q.pos.buckets.capacity(), 100);
    // The first value of a half takes its one bucket, however far from 1.
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(2f64.powi(-900), 1.0);
    assert!(q.pos.buckets.capacity() < 8, "{}", q.pos.buckets.capacity());
    let mut q = held(100);
    q.add(edge(100), 1.0);
    assert_eq!((q.pos.buckets.len(), q.pos.buckets.capacity()), (101, 150));
    // Further than half again: what it needs.
    let mut q = held(100);
    q.add(edge(199), 1.0);
    assert_eq!((q.pos.buckets.len(), q.pos.buckets.capacity()), (200, 200));
    // Half again of 300 is past the 385 of one half's 12 octaves.
    let mut q = held(300);
    q.add(edge(300), 1.0);
    assert_eq!((q.pos.buckets.len(), q.pos.buckets.capacity()), (301, 385));
}

/// Of the buckets walked only the point's own is shared by it; the others are
/// whole, and their edges are not read. The median, at 1 + 6/32, is 3.5
/// buckets from either point, five buckets walked.
#[test]
fn only_the_points_own_bucket_is_shared() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.pos = twelve();
    for (at, want) in [(2.5, 3.5 / 32.0), (9.5, -3.5 / 32.0)] {
        let before = switches::SHARED.with(std::cell::Cell::get);
        let off = q.off(1.0 + at / 32.0, 0.5, 1.0 / 12.0, |_| 1.0);
        assert!((off - want).abs() < 1e-12, "{at}: {off}");
        assert_eq!(switches::SHARED.with(std::cell::Cell::get) - before, 1);
    }
}

/// A run of buckets is passed where it ends before the window begins, at the
/// weight the buckets one by one come to, to the bit and whichever is first.
#[test]
fn a_run_is_passed_where_it_ends_before_the_window() {
    // To the 1 none of the rest adds a bit alone, and to it they do together.
    let w: [f64; RUN] = std::array::from_fn(|i| if i == 0 { 1.0 } else { 0.5 * f64::EPSILON });
    let ends = || (0.0, 1.0);
    let forth = w.iter().fold(0.0, |s, w| s + w);
    let back = w.iter().rev().fold(0.0, |s, w| s + w);
    assert_ne!(forth, back, "the premise");
    let from = |bottom| Window::<true>::new(0.0, (bottom, 9.0));
    let mut win = from(forth);
    assert!(win.pass::<false>(&w));
    assert_eq!(win.rest, forth);
    let mut win = from(back);
    assert!(win.pass::<true>(&w));
    assert_eq!(win.rest, back);
    // One that ends in the window is walked, and moves nothing here.
    let mut win = from(forth.next_down());
    assert!(!win.pass::<false>(&w));
    assert_eq!(win.rest, 0.0);
    // Down from rank 10 the window begins at its top.
    let down = |top| Window::<false>::new(10.0, (2.0, top));
    let mut one = down(10.0);
    assert!(w.iter().all(|w| one.take(*w, ends)));
    let mut win = down(one.rest);
    assert!(win.pass::<false>(&w));
    assert_eq!(win.rest, one.rest);
    let mut win = down(one.rest.next_up());
    assert!(!win.pass::<false>(&w));
    assert_eq!(win.rest, 10.0);
}
