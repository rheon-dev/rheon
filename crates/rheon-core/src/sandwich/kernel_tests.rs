//! A declared horizon's window beside Bartlett's ([`crate::HacKernel`]):
//! each read against the sandwich's definition, `B⁻¹ M B⁻¹` by faer's LU
//! (`crate::oracle`), with the meat's lag products weighed by hand.

use super::*;
use crate::{HacKernel, LagKernel};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Rows of `k` features with no intercept and errors that sum the next
/// `h` shocks, or alternate in sign where `alternate`.
fn rows(n: usize, k: usize, h: usize, alternate: bool, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut st = seed;
    let shocks: Vec<f64> = (0..n + h).map(|_| lcg(&mut st)).collect();
    (0..n)
        .map(|t| {
            let x: Vec<f64> = (0..k).map(|_| 1.0 + lcg(&mut st)).collect();
            let e = if alternate {
                if t % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                shocks[t..t + h].iter().sum()
            };
            (x, e)
        })
        .collect()
}

/// The covariance by definition, the meat's lag `l` products weighed by
/// `w(l)`.
fn definition(rows: &[(Vec<f64>, f64)], k: usize, w: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut b = vec![0.0; k * k];
    let mut m = vec![0.0; k * k];
    let u: Vec<Vec<f64>> = rows
        .iter()
        .map(|(x, e)| x.iter().map(|v| v * e).collect())
        .collect();
    for (t, (x, _)) in rows.iter().enumerate() {
        for i in 0..k {
            for j in 0..k {
                b[i * k + j] += x[i] * x[j];
                m[i * k + j] += u[t][i] * u[t][j];
                for l in 1..=t {
                    let wl = w(l);
                    if wl != 0.0 {
                        m[i * k + j] += wl * (u[t][i] * u[t - l][j] + u[t - l][i] * u[t][j]);
                    }
                }
            }
        }
    }
    let x = crate::oracle::solve_columns(&b, &m, k);
    let xt: Vec<f64> = (0..k * k).map(|n| x[(n % k) * k + n / k]).collect();
    crate::oracle::solve_columns(&b, &xt, k)
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * want.abs().max(1e-300),
        "{what}: {got} against {want}"
    );
}

/// Under a horizon of `h` rows, lags kept at `2h`: each coefficient's
/// variance is the larger of the window's and Bartlett's, both by
/// definition; Bartlett's alone where the window is Bartlett's.
#[test]
fn a_coefficients_variance_is_the_larger_of_the_window_and_bartlett() {
    let (k, h) = (2, 4);
    let lags = 2 * h;
    let bart = |l: usize| {
        if l <= lags {
            1.0 - l as f64 / (lags as f64 + 1.0)
        } else {
            0.0
        }
    };
    for (kernel, seed) in [
        (HacKernel::Truncated, 3),
        (HacKernel::Trapezoid, 4),
        (HacKernel::Bartlett, 5),
    ] {
        let data = rows(400, k, h, false, seed);
        let mut s = Sandwich::new(k, false, lags).with_kernel(LagKernel { kernel, horizon: h });
        assert_eq!(s.kernel().is_some(), kernel != HacKernel::Bartlett);
        for (x, e) in &data {
            s.update(x, *e, 1.0, 1.0);
        }
        let win = |l: usize| {
            if l <= lags {
                kernel.row_weight(l, lags, h)
            } else {
                0.0
            }
        };
        let vw = definition(&data, k, win);
        let vb = definition(&data, k, bart);
        let got = s.standard_errors(&[0, 1], true).unwrap();
        for a in 0..k {
            let want = vw[a * k + a].max(vb[a * k + a]).sqrt();
            close(got[a], want, &format!("{kernel:?} coefficient {a}"));
        }
        // The Wald form reads the window's meat where it is positive
        // definite, as on this stream.
        let cov = s.covariance(&[0, 1], true).unwrap();
        for (g, w) in cov.iter().zip(&vw) {
            close(*g, *w, &format!("{kernel:?} covariance"));
        }
    }
}

/// Errors that alternate in sign make the truncated meat's lag 1 cancel
/// lag 0 and more, so it is not positive definite: the Wald form reads
/// Bartlett's meat, and a coefficient's variance Bartlett's, the larger.
/// On the side where it is positive definite (the test above), the
/// window's.
#[test]
fn a_window_that_is_not_positive_definite_reads_bartletts() {
    let h = 2;
    let lags = 2 * h;
    let data = rows(200, 1, h, true, 9);
    let mut s = Sandwich::new(1, false, lags).with_kernel(LagKernel {
        kernel: HacKernel::Truncated,
        horizon: h,
    });
    for (x, e) in &data {
        s.update(x, *e, 1.0, 1.0);
    }
    let vw = definition(&data, 1, |l| f64::from(u8::from(l < h)));
    assert!(
        vw[0] <= 0.0,
        "the truncated meat is not positive here: {}",
        vw[0]
    );
    let vb = definition(&data, 1, |l| {
        if l <= lags {
            1.0 - l as f64 / (lags as f64 + 1.0)
        } else {
            0.0
        }
    });
    assert!(vb[0] > 0.0);
    let cov = s.covariance(&[0], true).unwrap();
    close(cov[0], vb[0], "the Wald form");
    let se = s.standard_errors(&[0], true).unwrap();
    close(se[0], vb[0].sqrt(), "the coefficient");
}

/// The window is a setting the sums are read under, kept beside them: a
/// sandwich restored under another window does not fit, and an emptied one
/// keeps its window.
#[test]
fn the_window_is_part_of_the_shape() {
    let truncated = LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 3,
    };
    let a = Sandwich::new(2, true, 6).with_kernel(truncated);
    let b = Sandwich::new(2, true, 6);
    assert!(!a.clock_fits(&b) && !b.clock_fits(&a));
    assert!(a.clock_fits(&a.emptied()));
    assert_eq!(a.emptied().kernel(), Some(truncated));
    // No lags, no window.
    assert_eq!(
        Sandwich::new(2, true, 0).with_kernel(truncated).kernel(),
        None
    );
}

/// LRV-03: under a horizon window, `Sandwich::wald` returns the smaller of the
/// window's and Bartlett's Wald statistics (falling back to Bartlett alone when
/// the window meat does not factor), so a barely-positive-definite window meat
/// never inflates a Wald statistic past Bartlett's.
#[test]
fn wald_under_window_never_exceeds_bartletts() {
    let (k, h) = (3, 4);
    let lags = 2 * h;
    let kernel = LagKernel {
        kernel: HacKernel::Truncated,
        horizon: h,
    };
    let mut saw_window_strictly_smaller = false;
    let mut saw_bartlett_floor_active = false;
    for seed in 1..40u64 {
        let data = rows(60, k, h, false, seed);
        let mut sw = Sandwich::new(k, false, lags).with_kernel(kernel);
        let mut sb = Sandwich::new(k, false, lags);
        for (x, e) in &data {
            sw.update(x, *e, 1.0, 1.0);
            sb.update(x, *e, 1.0, 1.0);
        }
        let d = [0.3, -0.2, 0.1];
        let ww = sw.wald(&[0, 1, 2], true, &[0, 1, 2], &d).unwrap();
        let wb = sb.wald(&[0, 1, 2], true, &[0, 1, 2], &d).unwrap();
        assert!(
            ww <= wb * (1.0 + 1e-12),
            "seed {seed}: window wald {ww} exceeded bartlett {wb}"
        );
        // Compute unfloored window Wald from definition to confirm both regimes hit.
        let vw = definition(&data, k, |l| {
            if l <= lags {
                HacKernel::Truncated.row_weight(l, lags, h)
            } else {
                0.0
            }
        });
        let mut work = Vec::new();
        if crate::positive_definite(&vw, k, &mut work) {
            let x = crate::oracle::solve(&vw, &d);
            let raw_win: f64 = x.iter().zip(&d).map(|(a, b)| a * b).sum();
            if raw_win > wb * 1.01 {
                saw_bartlett_floor_active = true;
                close(ww, wb, "floored to bartlett");
            } else if raw_win < wb * 0.99 {
                saw_window_strictly_smaller = true;
                close(ww, raw_win, "window smaller than bartlett");
            }
        }
    }
    assert!(
        saw_bartlett_floor_active,
        "expected at least one seed where Bartlett floored a noisy PD window meat"
    );
    assert!(
        saw_window_strictly_smaller,
        "expected at least one seed where window Wald was strictly below Bartlett"
    );
}
