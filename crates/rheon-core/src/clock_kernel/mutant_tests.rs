//! The ring's and the buckets' shapes, the rows a kernel weight reaches, the
//! window's lag sum against its definition, a fold whose sums would pass any
//! number, the accounted bytes and the two forms of the lag part.

use super::*;
use crate::HacKernel;

const CAP: u64 = 1 << 20;

/// A ring of bandwidth 0 is of no settings' shape, and a ring that has
/// refused a row is still of its own.
#[test]
fn a_ring_is_of_its_settings_only_with_a_positive_bandwidth() {
    let zero = ClockKernel::new(0.0, None, 1, false, CAP);
    assert!(!zero.has_shape(0.0, None, 1, false));
    let mut ring = ClockKernel::new(10.0, None, 1, false, ClockKernel::bytes_for(1, 1, false));
    assert!(ring.has_shape(10.0, None, 1, false));
    ring.hand(0.0, None);
    ring.push(&[1.0]);
    ring.hand(1.0, None);
    assert!(!ring.admits());
    assert!(ring.state_over_cap().is_some());
    assert!(ring.has_shape(10.0, None, 1, false));
}

/// A row whose share of the bandwidth rounds to the whole of it, on a clock
/// of integer nanoseconds, weighs nothing and is given to no caller.
#[test]
fn a_row_at_the_edge_of_the_bandwidth_is_not_given() {
    let ns = 1i128 << 62;
    let mut ring = ClockKernel::ring_only(ns as f64 / 1e9, Some(ns), 1, CAP);
    ring.hand(0.0, Some(Stamp::Ns(0)));
    ring.push(&[1.0]);
    ring.hand(1.0, Some(Stamp::Ns(ns - 1)));
    let mut given = Vec::new();
    ring.weigh(|k, _| given.push(k));
    assert_eq!(given, Vec::<f64>::new());
    assert_eq!(ring.ring_len(), 1);
}

/// The window's sum beside Bartlett's: every pair at the window's weight of
/// its distance, `Σ_{s<t} w(r) (u_t u_s' + u_s u_t')`, or its diagonal.
#[test]
fn the_windows_lag_sum_is_its_definition() {
    let times = [0.0, 1.0, 2.5, 3.0, 7.0, 7.0, 12.0];
    let us: Vec<[f64; 2]> = (0..times.len())
        .map(|t| [1.0 + t as f64 * 0.3, (t * t % 5) as f64 - 2.0])
        .collect();
    let b = 5.0;
    for window in [HacKernel::Truncated, HacKernel::Trapezoid] {
        for full in [true, false] {
            let mut ring = ClockKernel::new(b, None, 2, full, CAP).with_window(window);
            let mut last = 0.0;
            for (t, u) in times.iter().zip(&us) {
                ring.hand(t - last, None);
                last = *t;
                assert!(ring.fold(u));
            }
            let mut want = vec![0.0; if full { 4 } else { 2 }];
            for t in 0..times.len() {
                for s in 0..t {
                    let r = (times[t] - times[s]) / b;
                    if r >= 1.0 {
                        continue;
                    }
                    let w = if window == HacKernel::Truncated {
                        f64::from(u8::from(r < 0.5))
                    } else {
                        (2.0 * (1.0 - r)).min(1.0)
                    };
                    for i in 0..2 {
                        if full {
                            for j in 0..2 {
                                want[i * 2 + j] += w * (us[t][i] * us[s][j] + us[s][i] * us[t][j]);
                            }
                        } else {
                            want[i] += w * us[t][i] * us[s][i];
                        }
                    }
                }
            }
            let got = ring.lagged_window().expect("a window is kept");
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-12, "{window:?} {full}: {got:?} {want:?}");
            }
        }
    }
}

/// One held row `[0, p]`, then a row `[0, q]` at `dt`, the lag sums set to
/// `lagged` and `lagged_w` first: whether it folds.
fn folds(window: HacKernel, dt: f64, p: f64, q: f64, lagged: f64, lagged_w: f64) -> bool {
    let mut ring = ClockKernel::new(10.0, None, 2, true, CAP).with_window(window);
    ring.hand(0.0, None);
    assert!(ring.fold(&[0.0, p]));
    ring.lagged[3] = lagged;
    if let Some(v) = ring.lagged_w.get_mut(3) {
        *v = lagged_w;
    }
    ring.hand(dt, None);
    let before = ring.clone();
    let done = ring.fold(&[0.0, q]);
    if !done {
        assert_eq!(ring.lagged(), before.lagged());
        assert_eq!(ring.ring_len(), 1);
    }
    done
}

/// A fold is refused exactly where a diagonal sum, `lagged + 2 q v`, would
/// pass any number, with the window's beside it.
#[test]
fn a_fold_past_any_number_is_refused() {
    let none = HacKernel::Bartlett;
    // `2qp` overflows where `qp` does not.
    assert!(!folds(none, 0.0, 1.2e154, 1.2e154, 0.0, 0.0));
    assert!(folds(none, 0.0, 9e153, 9e153, 0.0, 0.0));
    // The sum already held counts too.
    assert!(!folds(none, 0.0, 7e153, 7e153, 1e308, 0.0));
    // The window's sum, at the trapezoid's full weight where Bartlett's is
    // 0.6, overflows alone.
    assert!(!folds(
        HacKernel::Trapezoid,
        4.0,
        1.2e154,
        1.2e154,
        0.0,
        0.0
    ));
    assert!(folds(HacKernel::Trapezoid, 4.0, 9e153, 9e153, 0.0, 0.0));
    assert!(!folds(HacKernel::Trapezoid, 0.0, 7e153, 7e153, 0.0, 1e308));
}

/// The buckets keep a window's sum for every window but Bartlett's, and hold
/// `M d + d²` numbers.
#[test]
fn the_buckets_window_and_bytes() {
    let plain = ClockBuckets::new(10.0, None, 3, 5);
    assert!(
        plain
            .clone()
            .with_window(HacKernel::Bartlett)
            .lagged_window()
            .is_none()
    );
    let kept = plain.with_window(HacKernel::Trapezoid);
    assert_eq!(kept.lagged_window().map(<[f64]>::len), Some(9));
    assert_eq!(
        ClockBuckets::bytes_for(3, 5),
        8 * (5 * 3 + 3 * 3) + CLOCK_KERNEL_FIXED_BYTES
    );
}

/// The ring is read back from the lag part that holds one, and a fresh lag
/// part fits only its own form and settings.
#[test]
fn a_lag_part_fits_its_own_settings() {
    let ring = || ClockLags::Ring(ClockKernel::new(10.0, None, 2, true, CAP));
    let buckets = || ClockLags::Buckets(ClockBuckets::new(10.0, None, 2, 4));
    assert!(ring().ring_mut().is_some());
    assert!(buckets().ring_mut().is_none());
    assert!(ring().fits(&ring(), 2));
    assert!(buckets().fits(&buckets(), 2));
    assert!(!ring().fits(&ring(), 3));
    assert!(!buckets().fits(&buckets(), 3));
    assert!(!ring().fits(&buckets(), 2));
    let diagonal = ClockLags::Ring(ClockKernel::new(10.0, None, 2, false, CAP));
    assert!(!ring().fits(&diagonal, 2));
}

/// The accounted bytes are the fixed part, 8 a lag sum entry and, for each
/// row, its stamp and 8 a channel, the window's lag sum beside them.
#[test]
fn the_bytes_are_the_parts_they_name() {
    assert_eq!(
        ClockKernel::bytes_for(3, 2, true),
        CLOCK_KERNEL_FIXED_BYTES + 8 * 4 + 3 * (CLOCK_KERNEL_STAMP_BYTES + 16)
    );
    assert_eq!(
        ClockKernel::bytes_for(3, 3, false),
        CLOCK_KERNEL_FIXED_BYTES + 8 * 3 + 3 * (CLOCK_KERNEL_STAMP_BYTES + 24)
    );
    let mut ring = ClockKernel::new(10.0, None, 3, true, CAP).with_window(HacKernel::Trapezoid);
    assert_eq!(ring.row_bytes(), CLOCK_KERNEL_STAMP_BYTES + 24);
    ring.hand(0.0, None);
    assert!(ring.fold(&[1.0, 2.0, 3.0]));
    ring.hand(1.0, None);
    assert!(ring.fold(&[1.0, 0.0, 0.0]));
    assert_eq!(
        ring.state_bytes(),
        ClockKernel::bytes_for(2, 3, true) + 8 * 9
    );
    assert_eq!(
        ClockBuckets::bytes_for_window(3, 5, true),
        ClockBuckets::bytes_for(3, 5) + 8 * 9
    );
    assert_eq!(
        ClockBuckets::bytes_for_window(3, 5, false),
        ClockBuckets::bytes_for(3, 5)
    );
    assert_eq!(
        ClockBuckets::bytes_for(3, 5),
        CLOCK_KERNEL_FIXED_BYTES + 8 * (5 * 3 + 3 * 3)
    );
}

/// The bandwidth and cap are read back as set; a cap below the empty ring's
/// bytes is raised to them.
#[test]
fn the_settings_are_read_back() {
    let ring = ClockKernel::new(2.5, Some(2_500_000_000), 1, false, 1000);
    assert_eq!(ring.span(), (2.5, Some(2_500_000_000)));
    assert_eq!(ring.cap_bytes(), 1000);
    let low = ClockKernel::new(2.5, None, 3, true, 0);
    assert_eq!(low.cap_bytes(), ClockKernel::bytes_for(0, 3, true));
}

/// The half-cap latch is off until a row passes half of the cap, and a
/// caller can set it without a warning.
#[test]
fn the_half_cap_latch() {
    let cap = ClockKernel::bytes_for(4, 1, false);
    let mut ring = ClockKernel::new(10.0, None, 1, false, cap);
    assert!(!ring.warned());
    let mut marked = ring.clone();
    marked.mark_warned();
    assert!(marked.warned());
    assert_eq!(marked.take_state_warning(), None);
    for t in 0..3 {
        ring.hand(f64::from(t), None);
        assert!(ring.fold(&[1.0]));
    }
    assert!(ring.warned());
    assert_eq!(ring.take_state_warning().map(|(_, c)| c), Some(cap));
}

/// A ring with no lag sum of its own is of its settings only, and one with a
/// lag sum, a window or an entry out of shape is not.
#[test]
fn a_ring_only_ring_is_of_its_settings_only() {
    let mut ring = ClockKernel::ring_only(10.0, None, 2, CAP);
    assert!(ring.has_shape_ring(10.0, None, 2));
    assert!(!ring.has_shape_ring(5.0, None, 2));
    assert!(!ring.has_shape_ring(10.0, None, 3));
    let full = ClockKernel::new(10.0, None, 2, false, CAP);
    assert!(!full.has_shape_ring(10.0, None, 2));
    let mut windowed = ring.clone();
    windowed.window = Some(HacKernel::Trapezoid);
    assert!(!windowed.has_shape_ring(10.0, None, 2));
    let mut left = ring.clone();
    left.lagged_w.push(0.0);
    assert!(!left.has_shape_ring(10.0, None, 2));
    ring.hand(0.0, None);
    ring.push(&[1.0, 2.0]);
    assert!(ring.has_shape_ring(10.0, None, 2));
    for change in [
        |e: &mut KernelEntry| e.stamp = Stamp::from(f64::NAN),
        |e: &mut KernelEntry| e.u.push(1.0),
        |e: &mut KernelEntry| e.u[0] = f64::NAN,
    ] {
        let mut bad = ring.clone();
        change(&mut bad.ring[0]);
        assert!(!bad.has_shape_ring(10.0, None, 2));
    }
    // A refused row is past the cap it was saved under.
    let mut over = ring.clone();
    over.over = Some(over.cap_bytes);
    assert!(!over.has_shape_ring(10.0, None, 2));
    over.over = Some(over.cap_bytes + 1);
    assert!(over.has_shape_ring(10.0, None, 2));
}

/// Rows past the bandwidth are dropped before a new one is counted against
/// the cap.
#[test]
fn expired_rows_do_not_count_against_the_cap() {
    let cap = ClockKernel::bytes_for(2, 1, false);
    let mut ring = ClockKernel::new(5.0, None, 1, false, cap);
    for t in [0.0, 1.0] {
        ring.hand(t, None);
        assert!(ring.fold(&[1.0]));
    }
    ring.hand(100.0, None);
    assert!(ring.admits());
    assert!(ring.fold(&[1.0]));
    assert_eq!(ring.ring_len(), 1);
}

/// A decay takes each lag sum by `λ²` and each held score by `λ`.
#[test]
fn a_decay_ages_the_sums_by_its_square_and_the_scores_by_itself() {
    let mut ring = ClockKernel::new(10.0, None, 1, true, CAP).with_window(HacKernel::Trapezoid);
    for t in 0..3 {
        ring.hand(f64::from(t.min(1)), None);
        assert!(ring.fold(&[f64::from(t + 1)]));
    }
    let before = ring.clone();
    ring.age(0.5);
    assert_eq!(ring.lagged[0], 0.25 * before.lagged[0]);
    assert_eq!(ring.lagged_w[0], 0.25 * before.lagged_w[0]);
    for (a, b) in ring.ring.iter().zip(&before.ring) {
        assert_eq!(a.u[0], 0.5 * b.u[0]);
    }
    let same = ring.clone();
    ring.age(1.0);
    assert_eq!(ring, same);

    let mut b = ClockBuckets::new(10.0, None, 2, 4).with_window(HacKernel::Trapezoid);
    for t in 0..6 {
        b.hand(1.0, None);
        assert!(b.fold(&[f64::from(t), 1.0]));
    }
    let before = b.clone();
    b.age(0.5);
    for (g, w) in b.lagged.iter().zip(&before.lagged) {
        assert_eq!(*g, 0.25 * w);
    }
    for (g, w) in b.lagged_w.iter().zip(&before.lagged_w) {
        assert_eq!(*g, 0.25 * w);
    }
    for (g, w) in b.sums.iter().flatten().zip(before.sums.iter().flatten()) {
        assert_eq!(*g, 0.5 * w);
    }
    assert!(before.lagged.iter().any(|v| *v != 0.0));
    let same = b.clone();
    b.age(1.0);
    assert_eq!(b, same);
}

/// The newest held row's distance over the bandwidth, and none with no row.
#[test]
fn the_newest_ratio_is_the_newest_rows() {
    let mut ring = ClockKernel::ring_only(10.0, None, 1, CAP);
    ring.hand(0.0, None);
    ring.weigh(|_, _| {});
    assert_eq!(ring.newest_ratio(), None);
    ring.push(&[1.0]);
    ring.hand(2.0, None);
    ring.push(&[1.0]);
    ring.hand(4.0, None);
    ring.weigh(|_, _| {});
    assert_eq!(ring.newest_ratio(), Some(0.4));
}

/// The bucket grid puts a stamp on an edge in the bucket that edge opens, in
/// whole nanoseconds where the bandwidth is written as a duration: 0.3 s into
/// a bandwidth of 0.9 s over 3 buckets is bucket 1, where float arithmetic
/// reads `0.999…`. A duration of 0 takes the float grid.
#[test]
fn a_bucket_edge_is_read_in_nanoseconds() {
    for (ns, weight) in [(Some(900_000_000), 2.0 / 3.0), (None, 1.0)] {
        let mut b = ClockBuckets::new(0.9, ns, 1, 3);
        b.hand(0.0, Some(Stamp::Ns(0)));
        assert!(b.fold(&[1.0]));
        b.hand(0.3, Some(Stamp::Ns(300_000_000)));
        assert!(b.fold(&[1.0]));
        // Two rows: `L = 2 w u u`.
        assert!((b.lagged()[0] - 2.0 * weight).abs() < 1e-12, "{ns:?}");
    }
    let mut zero = ClockBuckets::new(0.9, Some(0), 1, 3);
    zero.hand(0.0, Some(Stamp::Ns(0)));
    assert!(zero.fold(&[1.0]));
    zero.hand(0.3, Some(Stamp::Ns(300_000_000)));
    assert!(zero.fold(&[1.0]));
    assert!((zero.lagged()[0] - 2.0).abs() < 1e-12);
}

/// Each step of a lag part reaches the form it holds.
#[test]
fn a_lag_part_passes_each_step_to_its_form() {
    let forms = [
        ClockLags::Ring(ClockKernel::new(10.0, None, 1, true, CAP)),
        ClockLags::Buckets(ClockBuckets::new(10.0, None, 1, 8)),
    ];
    for form in forms {
        let is_ring = matches!(form, ClockLags::Ring(_));
        let mut lags = form.with_window(HacKernel::Trapezoid);
        assert_eq!(lags.window(), Some(HacKernel::Trapezoid));
        assert_eq!(lags.ring().is_some(), is_ring);
        assert_eq!(lags.ring_mut().is_some(), is_ring);
        lags.hand(0.0, None);
        assert!(lags.admits());
        assert!(lags.fold(&[2.0]));
        lags.hand(1.0, None);
        assert!(lags.fold(&[3.0]));
        // Two rows 1 apart of bandwidth 10 (buckets of 1.25 wide: one bucket).
        let weight = if is_ring { 0.9 } else { 1.0 };
        assert!((lags.lagged()[0] - 2.0 * weight * 6.0).abs() < 1e-12);
        assert_eq!(lags.lagged_window(), Some(&[12.0][..]));
        lags.age(0.5);
        assert!((lags.lagged()[0] - 0.25 * 2.0 * weight * 6.0).abs() < 1e-12);
        let emptied = lags.emptied();
        assert_eq!(emptied.lagged(), [0.0]);
        assert_eq!(emptied.lagged_window(), Some(&[0.0][..]));
        lags.clear_lags();
        lags.hand(1.0, None);
        let held = lags.lagged()[0];
        assert!(lags.fold(&[5.0]));
        assert_eq!(lags.lagged()[0], held, "no row behind is a lag");
    }
    // A row past the cap is refused by the ring and taken by the buckets.
    let mut ring = ClockLags::Ring(ClockKernel::new(10.0, None, 1, true, 0));
    ring.hand(0.0, None);
    assert!(!ring.admits());
    assert!(!ring.fold(&[1.0]));
}

/// A window's sum is kept for a window other than Bartlett's beside a lag
/// sum alone: none for Bartlett's, and none on a ring with no lag sum.
#[test]
fn a_window_s_sum_is_kept_beside_a_lag_sum_alone() {
    let ring = ClockKernel::new(10.0, None, 2, true, CAP);
    let bartlett = ring.clone().with_window(HacKernel::Bartlett);
    assert_eq!(bartlett.lagged_window(), None);
    assert_eq!(bartlett, ring);
    let only = ClockKernel::ring_only(10.0, None, 2, CAP).with_window(HacKernel::Truncated);
    assert_eq!(only.lagged_window(), None);
    assert!(only.has_shape_ring(10.0, None, 2));
}

/// The full lag sum of three channels is nine numbers, and its shape and
/// bytes are read as such.
#[test]
fn three_channels_have_nine_lag_sums() {
    let ring = ClockKernel::new(10.0, None, 3, true, CAP);
    assert!(ring.has_shape(10.0, None, 3, true));
    assert_eq!(
        ClockKernel::bytes_for(0, 3, true),
        CLOCK_KERNEL_FIXED_BYTES + 8 * 9
    );
    assert_eq!(ring.lagged().len(), 9);
}

/// The buckets' window sum: every pair of rows under `M` buckets apart, at
/// the window's weight of `j / M`, `Σ w(j/M) (u_t u_s' + u_s u_t')`.
#[test]
fn the_buckets_window_sum_is_its_definition() {
    let (b, m) = (8.0, 8usize);
    let times = [0.0, 0.5, 2.0, 3.0, 6.5, 7.0, 9.0, 20.0, 27.5];
    let us: Vec<[f64; 2]> = (0..times.len())
        .map(|t| [1.0 + t as f64 * 0.3, (t * t % 5) as f64 - 2.0])
        .collect();
    let bucket = |t: f64| (t * m as f64 / b).floor() as usize;
    for window in [HacKernel::Truncated, HacKernel::Trapezoid] {
        let mut sums = ClockBuckets::new(b, None, 2, m).with_window(window);
        let mut last = 0.0;
        for (t, u) in times.iter().zip(&us) {
            sums.hand(t - last, None);
            last = *t;
            assert!(sums.fold(u));
        }
        let mut want = [0.0; 4];
        for t in 0..times.len() {
            for s in 0..t {
                let apart = bucket(times[t]) - bucket(times[s]);
                if apart >= m {
                    continue;
                }
                let w = window.clock_weight(apart as f64 / m as f64);
                for i in 0..2 {
                    for j in 0..2 {
                        want[i * 2 + j] += w * (us[t][i] * us[s][j] + us[s][i] * us[t][j]);
                    }
                }
            }
        }
        let got = sums.lagged_window().expect("a window is kept");
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{window:?}: {got:?} {want:?}");
        }
    }
}

/// One folded row `[0, p]`, then a row `[0, q]` at `dt`, the lag sums set to
/// `lagged` and `lagged_w` in the second channel first: whether it folds.
fn bucket_folds(window: HacKernel, dt: f64, p: f64, q: f64, lagged: f64, lagged_w: f64) -> bool {
    let mut sums = ClockBuckets::new(8.0, None, 2, 4).with_window(window);
    sums.hand(0.0, None);
    assert!(sums.fold(&[0.0, p]));
    sums.lagged[3] = lagged;
    if let Some(v) = sums.lagged_w.get_mut(3) {
        *v = lagged_w;
    }
    sums.hand(dt, None);
    let before = sums.clone();
    let done = sums.fold(&[0.0, q]);
    if !done {
        assert_eq!(sums.lagged(), before.lagged());
    }
    done
}

/// A bucket fold is refused exactly where a diagonal sum, `lagged + 2 q v`,
/// would pass any number, the window's beside it, or a score is not finite.
#[test]
fn a_bucket_fold_past_any_number_is_refused() {
    let none = HacKernel::Bartlett;
    // `2qp` overflows where `qp` does not.
    assert!(!bucket_folds(none, 0.0, 1.2e154, 1.2e154, 0.0, 0.0));
    assert!(bucket_folds(none, 0.0, 9e153, 9e153, 0.0, 0.0));
    // The sum already held counts too.
    assert!(!bucket_folds(none, 0.0, 7e153, 7e153, 1e308, 0.0));
    // Two buckets apart, the trapezoid's weight is 1 where Bartlett's is a
    // half: the window's sum overflows alone.
    assert!(!bucket_folds(
        HacKernel::Trapezoid,
        4.0,
        1.2e154,
        1.2e154,
        0.0,
        0.0
    ));
    assert!(bucket_folds(
        HacKernel::Trapezoid,
        4.0,
        9e153,
        9e153,
        0.0,
        0.0
    ));
    assert!(!bucket_folds(
        HacKernel::Trapezoid,
        0.0,
        7e153,
        7e153,
        0.0,
        1e308
    ));
    let mut empty = ClockBuckets::new(8.0, None, 1, 4);
    empty.hand(0.0, None);
    assert!(!empty.fold(&[f64::INFINITY]));
}

/// Restored buckets are of their settings only: a positive bandwidth, the
/// sums' numbers as their shape says, every sum of the dimension and finite.
#[test]
fn restored_buckets_are_checked() {
    let filled = || {
        let mut b = ClockBuckets::new(8.0, None, 3, 4).with_window(HacKernel::Trapezoid);
        b.hand(0.0, None);
        assert!(b.fold(&[1.0, 2.0, 3.0]));
        b
    };
    let ok = filled();
    assert!(ok.has_shape(8.0, None, 3, 4));
    let zero = ClockBuckets::new(0.0, None, 1, 4);
    assert!(!zero.has_shape(0.0, None, 1, 4));
    for change in [
        |b: &mut ClockBuckets| {
            b.lagged_w.pop();
        },
        |b: &mut ClockBuckets| {
            b.sums[0].pop();
        },
        |b: &mut ClockBuckets| b.sums[0][1] = f64::NAN,
    ] {
        let mut bad = filled();
        change(&mut bad);
        assert!(!bad.has_shape(8.0, None, 3, 4));
    }
}

/// A lag part fits a fresh one only where their windows, settings and
/// dimension all agree.
#[test]
fn a_lag_part_of_another_window_or_dimension_does_not_fit() {
    let buckets = |dim: usize| ClockLags::Buckets(ClockBuckets::new(10.0, None, dim, 4));
    let ring = |dim: usize| ClockLags::Ring(ClockKernel::new(10.0, None, dim, true, CAP));
    for form in [buckets as fn(usize) -> ClockLags, ring] {
        let windowed = form(2).with_window(HacKernel::Trapezoid);
        assert!(!windowed.fits(&form(2), 2));
        assert!(!form(2).fits(&windowed, 2));
        assert!(!form(2).fits(&form(3), 2));
    }
}
