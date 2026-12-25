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

/// The sums a try installs beside an intercept are the weighted means and,
/// about them, the co-moments: with the features and the target far from
/// zero, each reads its spread and not its level.
#[test]
fn the_sums_a_try_installs_are_about_the_means() {
    let (level_x, level_y) = (1e9, 1e12);
    // Deviations in sixteenths and units, so each row is exact.
    let dx = [0.0, 0.0625, 0.1875];
    let dy = [0.0, 1.0, 5.0];
    let rows: Vec<[f64; 2]> = dx.iter().map(|d| [1.0, level_x + d]).collect();
    let y: Vec<f64> = dy.iter().map(|d| level_y + d).collect();
    let z: Vec<&[f64]> = rows.iter().map(|z| &z[..]).collect();
    let fit = fit_of(&z, &y, true);
    // At τ = 1/2 every row weighs a half, whatever its side.
    let (s, g, c) = sums_at(&fit, &[level_y, 0.0], 2, 0.5);
    assert_eq!(s, 1.5);
    assert_eq!(g[0], 1.0);
    // The deviations' means are 1/12 and 2; their covariance is 0.5 / 3 and
    // the feature's variance 7/1152.
    assert!((g[1] - (level_x + 1.0 / 12.0)).abs() < 1e-6, "{g:?}");
    assert!((c[0] - (level_y + 2.0)).abs() < 1e-3, "{c:?}");
    let var: f64 = dx.iter().map(|d| (d - 1.0 / 12.0f64).powi(2)).sum::<f64>() / 3.0;
    let cov: f64 = dx
        .iter()
        .zip(&dy)
        .map(|(x, y)| (x - 1.0 / 12.0) * (y - 2.0))
        .sum::<f64>()
        / 3.0;
    assert!((g[2] - var).abs() < 1e-6, "{} {var}", g[2]);
    assert!((c[1] - cov).abs() < 1e-3, "{} {cov}", c[1]);
}

/// A window's refit that stops unconverged counts in `solve_failures`, as
/// the cold one above does: the fit is where it stopped.
#[test]
fn a_windows_unconverged_refit_is_counted() {
    let c = ExpectileCfg {
        fit_intercept: false,
        window_rows: Some(5),
        ..super::tests::cfg_of(2, 1.0 - 1e-15)
    };
    let mut m = Expectile::new(c).unwrap();
    let mut before = 0;
    for (i, y) in [0.0, 0.0, 10.0, 0.0, 0.0].into_iter().enumerate() {
        before = m.solve_failures();
        crate::OnlineModel::step(&mut m, &[1.0, 1.0 + i as f64], &[Some(y)], 1.0, 1.0);
    }
    assert!(
        m.solve_failures() > before,
        "{before} {}",
        m.solve_failures()
    );
}

/// The loss is convex, so a refit from a poor start ends at the fit a refit
/// from least squares ends at, also with the targets' level far above their
/// spread, where an increase in the loss is far below the loss of the level.
#[test]
fn a_refit_from_a_poor_start_reaches_the_fit_least_squares_does() {
    let x = [5.0, 0.0, 0.0, 6.0, 6.0, 0.0, 7.0];
    let y = [1.0, 1.0, 5.0, 5.0, 11.0, 3.0, 9.0];
    let v = [2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0];
    let rows: Vec<[f64; 2]> = x.iter().map(|&x| [1.0, x]).collect();
    let z: Vec<&[f64]> = rows.iter().map(|z| &z[..]).collect();
    let y: Vec<f64> = y.iter().map(|d| 10_000.0 + d).collect();
    let mut fit = fit_of(&z, &y, true);
    fit.v = v.to_vec();
    fit.raw = true;
    let cold = fit.refit(2, 1e-9, None).unwrap();
    let warm = fit.refit(2, 1e-9, Some(&[-1.0, -1.0])).unwrap();
    assert!(cold.converged && warm.converged);
    for (a, b) in cold.beta.iter().zip(&warm.beta) {
        assert!((a - b).abs() < 1e-9 * a.abs(), "{a} {b}");
    }
}

/// The first step of a refit from least squares: the weighted least squares
/// at the sides of that fit.
fn first_step(fit: &mut Fit, tau: f64) -> Vec<u64> {
    let (mut cold, mut step) = (Vec::new(), Vec::new());
    fit.set_penalty(2);
    assert!(fit.wls(None, 2, tau, &mut cold));
    assert!(fit.wls(Some(&cold), 2, tau, &mut step));
    step.iter().map(|b| b.to_bits()).collect()
}

/// Where the first step settles the sides, the refit is that step, whole:
/// on rows a line fits exactly, a loss that rose by its own rounding does
/// not halve it.
#[test]
fn a_step_on_an_exact_fit_is_not_halved_for_the_losss_rounding() {
    let rows: [&[f64]; 3] = [&[-1.0, 7.0], &[-2.0, 1.0], &[1.0, 4.0]];
    let mut fit = fit_of(&rows, &[14.0, 2.0, 8.0], false);
    fit.v = vec![1.0, 2.0, 1.0];
    fit.raw = true;
    let want = first_step(&mut fit, 0.9999);
    let got = fit.refit(2, 0.9999, None).unwrap();
    assert_eq!(got.passes, 1);
    assert_eq!(
        got.beta.iter().map(|b| b.to_bits()).collect::<Vec<_>>(),
        want
    );
}

/// The same beside frozen rows, whose loss is read from their sums: its
/// rounding is that of their squared targets, which the floor holds too.
#[test]
fn a_step_beside_frozen_rows_is_not_halved_for_their_rounding() {
    // Every row, frozen or held, lies on `y = 2x`.
    let rows: [&[f64]; 2] = [&[1.0, 2.0], &[1.0, 1.0]];
    let mut fit = fit_of(&rows, &[4.0, 2.0], true);
    fit.raw = true;
    // The sums of `(1, 2)` and `(3, 6)` at a weight of 1/2 each.
    fit.frozen_g = vec![1.0, 2.0, 5.0];
    fit.frozen_c = vec![4.0, 10.0, 20.0, 1.0];
    let want = first_step(&mut fit, 0.99);
    let got = fit.refit(2, 0.99, None).unwrap();
    assert_eq!(got.passes, 1);
    assert_eq!(
        got.beta.iter().map(|b| b.to_bits()).collect::<Vec<_>>(),
        want
    );
}

/// A pattern of sides met again with no lower loss ends the refit: rows on
/// the fit trade sides at the rounding, which no further pass settles.
#[test]
fn a_side_pattern_met_again_ends_the_refit() {
    let rows: [&[f64]; 4] = [&[1.0, 7.0], &[1.0, 7.0], &[1.0, 2.0], &[1.0, 2.0]];
    let mut fit = fit_of(&rows, &[6.0, 14.0, 8.0, 8.0], true);
    fit.v = vec![3.0, 2.0, 2.0, 2.0];
    fit.raw = true;
    let got = fit.refit(2, 1e-9, None).unwrap();
    assert!(got.converged);
    assert_eq!(got.passes, 2);
}
