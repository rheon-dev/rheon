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
