//! The quantile sketch against the order statistic it is defined as, its
//! buckets and rescaling at their edges, and the bytes it holds.

use super::*;

/// `f` on a thread of its own, failing where it has not ended in 60 s: a
/// pointer that stops moving fails here rather than hanging the run.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()).ok());
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .expect("the sketch did not end")
}

/// What the sketch reports for a value: 0 below the smallest normal float,
/// else its bucket's value.
fn reported(v: f64) -> f64 {
    if v < f64::MIN_POSITIVE {
        0.0
    } else {
        EwQuantile::bucket_value(EwQuantile::bucket_of(v))
    }
}

/// At unit weights and no decay, the quantile at `p` of `n` values is the
/// bucket of the `⌈pn⌉`-th smallest, after every value, as the values go up
/// and down and through 0.
#[test]
fn the_quantile_is_the_order_statistics_bucket() {
    ends(|| {
        let levels = [0.25, 0.5, 0.75];
        let mut q = EwQuantile::new(&levels).unwrap();
        let mut seen: Vec<f64> = Vec::new();
        // Falling, then scattered.
        let stream = (0..20)
            .map(|i| f64::from(20 - i) * 3.0)
            .chain((0..60).map(|i| f64::from((i * 37) % 23) * 0.7));
        for v in stream {
            q.add(v, 1.0);
            seen.push(v);
            seen.sort_by(f64::total_cmp);
            for (l, p) in levels.iter().enumerate() {
                let k = (p * seen.len() as f64).ceil() as usize;
                assert_eq!(q.get(l), Some(reported(seen[k - 1])), "{p} of {seen:?}");
            }
        }
    });
}

/// A value's bucket reports it to within [`EW_QUANTILE_ALPHA`] of itself,
/// from the table of its octave.
#[test]
fn a_bucket_reports_its_values_to_within_alpha() {
    let before = FROM_BOUNDS.with(std::cell::Cell::get);
    for v in [1e-200, 1e-5, 0.3, 1.0, 3.7, 1e5, 1e200] {
        let got = EwQuantile::bucket_value(EwQuantile::bucket_of(v));
        assert!(
            (got - v).abs() <= EW_QUANTILE_ALPHA * v * (1.0 + 1e-9),
            "{v}: {got}"
        );
    }
    assert_eq!(FROM_BOUNDS.with(std::cell::Cell::get), before);
}

/// The smallest normal float is a value, not the zero bucket, and the levels
/// read back as given.
#[test]
fn the_smallest_normal_float_is_a_value() {
    let mut q = EwQuantile::new(&[0.1, 0.9]).unwrap();
    assert_eq!(q.levels(), &[0.1, 0.9]);
    q.add(f64::MIN_POSITIVE, 1.0);
    assert_eq!(q.get(0), Some(reported(f64::MIN_POSITIVE)));
}

/// A bucket may hold no weight, as those between two values do.
#[test]
fn a_sketch_with_empty_buckets_is_of_its_shape() {
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    assert!(q.has_shape());
    q.add(1.0, 1.0);
    q.add(3.0, 1.0);
    assert!(q.buckets.contains(&0.0));
    assert!(q.has_shape());
}

/// The sum below a pointer can be left short by rounding; the pointer then
/// stays in the last bucket.
#[test]
fn a_pointer_stays_in_the_last_bucket() {
    let mut q = EwQuantile::new(&[1.0 - 1e-12]).unwrap();
    q.add(1.0, 1.0);
    q.below[0] = -1e-9;
    assert!(q.has_shape());
    q.settle(0);
    assert_eq!(q.get(0), Some(reported(1.0)));
}

/// A sketch of one octave each side keeps 64 buckets each side of its
/// level's once both arms would be longer, the weight past them folded into
/// the end buckets.
#[test]
fn the_far_values_fold_into_the_end_buckets() {
    let mut q = EwQuantile::bounded(&[0.1], 1).unwrap();
    for _ in 0..20 {
        q.add(1.0, 1.0);
    }
    q.add(3.5, 1.0);
    q.add(0.1, 1.0);
    let at = EwQuantile::bucket_of(1.0);
    assert_eq!((q.lo, q.end()), (at - 64, at + 64));
    assert_eq!(q.buckets[0], 1.0);
    assert_eq!(q.buckets[64], 20.0);
    assert_eq!(q.buckets[128], 1.0);
}

/// The decay is folded into the buckets once it is below `2^-64`, not at it.
#[test]
fn the_decay_is_folded_in_below_the_bound() {
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    q.add(1.0, 1.0);
    q.age(RENORM);
    assert_eq!(q.scale, RENORM);
    q.age(0.5);
    assert_eq!(q.scale, 1.0);
    assert_eq!(q.total, RENORM * 0.5);
}

/// Folding the decay in drops the end buckets at or under the pruning share
/// of the weight, and keeps the rest at their places.
#[test]
fn a_rescale_drops_the_ends_that_no_longer_count() {
    // The share of exactly the bound: `w = PRUNE · (w + 1)`.
    let mut w = 0.0;
    for _ in 0..4 {
        w = PRUNE * (w + 1.0);
    }
    assert_eq!(w, PRUNE * (w + 1.0));
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    q.add(1.0, 1.0);
    q.lo -= 1;
    q.buckets = vec![w, 1.0];
    q.rescale();
    assert_eq!(
        (q.buckets.clone(), q.lo),
        (vec![1.0], EwQuantile::bucket_of(1.0))
    );
    // Small ends either side of the weight, and the zero bucket's share.
    q.lo -= 2;
    q.zero = 1.0;
    q.buckets = vec![w / 8.0, 0.0, 1.0, 2.0, w / 8.0];
    q.scale = 0.5;
    q.rescale();
    assert_eq!(q.buckets, vec![0.5, 1.0]);
    assert_eq!(q.lo, EwQuantile::bucket_of(1.0));
    assert_eq!(q.total, 2.0);
    assert_eq!(q.zero, 0.5);
}

/// The bytes are the struct, a double for each level, sum below and bucket,
/// and a pointer a level.
#[test]
fn the_bytes_held_are_the_vectors_lengths() {
    let mut q = EwQuantile::new(&[0.1, 0.5, 0.9]).unwrap();
    q.add(1.0, 1.0);
    q.add(2.0, 1.0);
    // 1 and 2 are 64 buckets apart.
    let doubles = 3 + 3 + 65;
    let want =
        std::mem::size_of::<EwQuantile>() + 8 * doubles + 3 * std::mem::size_of::<Option<i32>>();
    assert_eq!(q.held_bytes(), want as u64);
}

/// A restored sketch's scale is above 0 and at most 1: a sum of values the
/// scale of 0 has lost cannot be read back.
#[test]
fn a_sketch_with_no_scale_is_not_of_its_shape() {
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    q.add(2.0, 1.0);
    for (scale, sound) in [
        (1.0, true),
        (f64::MIN_POSITIVE, true),
        (0.0, false),
        (1.5, false),
    ] {
        q.scale = scale;
        assert_eq!(q.has_shape(), sound, "scale {scale}");
    }
}

/// A sketch with a level of 0 or 1 is not of its shape: a level lies
/// strictly between them.
#[test]
fn a_sketch_with_a_level_at_an_end_is_not_of_its_shape() {
    let mut q = EwQuantile::new(&[0.5]).unwrap();
    q.add(2.0, 1.0);
    for (level, sound) in [
        (0.5, true),
        (f64::MIN_POSITIVE, true),
        (0.0, false),
        (1.0, false),
    ] {
        q.levels[0] = level;
        assert_eq!(q.has_shape(), sound, "level {level}");
    }
}
