//! What a read costs, held where its result cannot show it: a window's work
//! done for a sandwich or a read that has no window gives the same numbers,
//! only slower.

use super::*;

/// The definiteness tests and floored pairs `read` makes on this thread.
fn made(read: impl FnOnce()) -> (usize, usize) {
    let before = (DEFINITE_TESTS.get(), FLOORED_PAIRS.get());
    read();
    (
        DEFINITE_TESTS.get() - before.0,
        FLOORED_PAIRS.get() - before.1,
    )
}

fn folded(lags: usize, window: bool) -> Sandwich {
    let mut s = Sandwich::new(1, true, lags);
    if window {
        s = s.with_kernel(crate::LagKernel {
            kernel: crate::HacKernel::Trapezoid,
            horizon: lags,
        });
    }
    for i in 0..20 {
        let x = f64::from(i % 7);
        s.update(&[x], f64::from(i % 5) - 2.0, 1.0, 1.0);
    }
    s
}

/// The window's meat is tested for definiteness, and floored meats are built,
/// only for a read with lags of a sandwich that has a window: Bartlett's
/// weights need neither, and a read without lags no lag sum.
#[test]
fn a_read_does_a_windows_work_only_where_there_is_a_window() {
    for (window, hac) in [(false, false), (false, true), (true, false), (true, true)] {
        let s = folded(3, window);
        let want = usize::from(window && hac);
        let tag = format!("window {window}, hac {hac}");
        let covariance = made(|| assert!(s.covariance(&[0], hac).is_some()));
        assert_eq!(covariance, (want, 0), "covariance, {tag}");
        let both = made(|| assert!(s.standard_errors_both(&[0], hac, None).0.is_some()));
        assert_eq!(both, (0, want), "both, {tag}");
    }
}
