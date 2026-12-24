//! The exact refit's stops and fallbacks: a first pass that fails, a target's
//! units, a level far from zero; and two settings the validation and the load
//! check read at their edges.

use super::*;

/// `n` rows of `p` numbers each as a buffer, each of weight 1.
fn fit_of(z: &[&[f64]], y: &[f64], icpt: bool) -> Fit {
    let mut fit = Fit {
        icpt,
        ..Fit::default()
    };
    for (z, &y) in z.iter().zip(y) {
        fit.z.extend_from_slice(z);
        fit.y.push(y);
        fit.v.push(1.0);
    }
    fit
}

/// Without an intercept of its own to fall back on, a refit whose sides leave
/// one row with all but `1e-15` of the weight has no first pass: from least
/// squares it keeps least squares, unconverged, and does not start again.
#[test]
fn a_cold_refit_whose_first_pass_fails_keeps_least_squares() {
    let z: [&[f64]; 5] = [
        &[1.0, 1.0],
        &[1.0, 2.0],
        &[1.0, 3.0],
        &[1.0, 4.0],
        &[1.0, 5.0],
    ];
    let mut fit = fit_of(&z, &[0.0, 0.0, 10.0, 0.0, 0.0], false);
    let got = fit.refit(2, 1.0 - 1e-15, None).unwrap();
    assert!(!got.converged);
    assert_eq!(got.passes, 1);
    // Least squares of one 10 among four 0s at the middle of x: the mean.
    assert!((got.beta[0] - 2.0).abs() < 1e-12, "{:?}", got.beta);
    assert!(got.beta[1].abs() < 1e-12, "{:?}", got.beta);
}

/// The target in other units is the same fit in those units: nothing in the
/// refit's stops reads a fixed scale.
#[test]
fn a_refit_does_not_depend_on_the_targets_units() {
    let n = 200;
    let mut g = crate::SplitMix64::new(11);
    let rows: Vec<[f64; 2]> = (0..n).map(|_| [1.0, 4.0 * g.uniform() - 2.0]).collect();
    let y: Vec<f64> = rows
        .iter()
        .map(|z| 0.5 + 1.5 * z[1] + (g.uniform() - 0.3) * (1.0 + z[1].abs()))
        .collect();
    let z: Vec<&[f64]> = rows.iter().map(|z| &z[..]).collect();
    for tau in [0.1, 0.9] {
        let base = fit_of(&z, &y, true).refit(2, tau, None).unwrap();
        assert!(base.converged && base.passes > 1, "{tau}: {base:?}");
        for unit in [1e-20, 1e20] {
            let scaled: Vec<f64> = y.iter().map(|v| v * unit).collect();
            let got = fit_of(&z, &scaled, true).refit(2, tau, None).unwrap();
            assert!(got.converged, "{tau} {unit}");
            assert_eq!(got.passes, base.passes, "{tau} {unit}");
            for (a, b) in got.beta.iter().zip(&base.beta) {
                assert!(
                    (a / unit - b).abs() < 1e-9 * b.abs().max(1.0),
                    "{tau} {unit}: {a} {b}"
                );
            }
        }
    }
}

/// A feature far from zero and a target farther, where the raw system fails
/// its pivot floor: the fit about the means is the least squares of the
/// centred rows, to the rounding the levels leave.
#[test]
fn the_fit_about_the_means_reads_its_residuals_about_the_targets_mean() {
    let n = 50;
    let (level_x, level_y) = (1e9, 1e12);
    let mut g = crate::SplitMix64::new(3);
    let dx: Vec<f64> = (0..n).map(|_| g.uniform() - 0.5).collect();
    let dy: Vec<f64> = dx
        .iter()
        .map(|d| 2.0 * d + 0.1 * (g.uniform() - 0.5))
        .collect();
    let rows: Vec<[f64; 2]> = dx.iter().map(|d| [1.0, level_x + d]).collect();
    let y: Vec<f64> = dy.iter().map(|d| level_y + d).collect();
    let z: Vec<&[f64]> = rows.iter().map(|z| &z[..]).collect();
    let mut fit = fit_of(&z, &y, true);
    let got = fit.refit(2, 0.5, None).unwrap();
    // The slope of the deviations as the rows hold them.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (xs, ys): (Vec<f64>, Vec<f64>) = rows
        .iter()
        .zip(&y)
        .map(|(z, y)| (z[1] - level_x, y - level_y))
        .unzip();
    let (mx, my) = (mean(&xs), mean(&ys));
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let slope = sxy / sxx;
    assert!(
        (got.beta[1] - slope).abs() < 1e-3,
        "{} vs {slope}",
        got.beta[1]
    );
}

/// A model of no target has nothing to refit, and its refusal says so: not
/// that a buffer or its state would not fit under the cap.
#[test]
fn no_target_is_not_refused_for_its_size() {
    for adaptive_refit in [true, false] {
        let c = ExpectileCfg {
            n_targets: 0,
            adaptive_refit,
            max_state_bytes: Some(1),
            ..super::tests::cfg_of(2, 0.7)
        };
        let said = c.validate().unwrap_err();
        assert!(!said.contains("needs room"), "{said}");
        assert!(!said.contains("would hold"), "{said}");
    }
}

/// An adaptive buffer that holds as many rows as the room takes has been
/// tried and slid, so a saved one that holds them is refused.
#[test]
fn a_buffer_at_the_room_is_refused() {
    let base = ExpectileCfg {
        adaptive_refit: true,
        ..super::tests::cfg_of(2, 0.7)
    };
    let room = |rows: u32| {
        (1..1_000_000u64)
            .map(|bytes| ExpectileCfg {
                max_state_bytes: Some(bytes),
                ..base.clone()
            })
            .find(|c| c.adaptive_cap_rows() == rows)
            .expect("a cap that holds that many rows")
    };
    let six = Refit {
        rows: vec![0.0; 6 * 4],
        learned: 6,
        ..Refit::new()
    };
    assert!(six.fits(4, &room(7)));
    assert!(!six.fits(4, &room(6)));
}
