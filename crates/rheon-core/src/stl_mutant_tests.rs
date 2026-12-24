//! STL's tests for what a changed operator could slip past, read against the
//! module's equations and statsmodels' rules.

use super::*;

/// A span of 3 is the smallest taken, for every smoother; 1 is refused for
/// each, and an even span for the seasonal.
#[test]
fn a_span_of_three_is_the_smallest_taken() {
    let base = StlCfg::new(2, 3);
    assert!(Stl::new(&base).is_ok());
    let with_trend = StlCfg {
        trend: Some(3),
        low_pass: Some(3),
        ..base.clone()
    };
    assert!(Stl::new(&with_trend).is_ok());
    for seasonal in [1, 2] {
        let e = Stl::new(&StlCfg::new(2, seasonal)).unwrap_err();
        assert!(e.contains("odd integer of at least 3"), "{e}");
    }
    for (trend, low_pass) in [(Some(1), None), (None, Some(1))] {
        let e = Stl::new(&StlCfg {
            trend,
            low_pass,
            ..base.clone()
        })
        .unwrap_err();
        assert!(e.contains("odd integer of at least 3"), "{e}");
    }
}

/// The local line is fitted while the weighted spread of positions is above a
/// thousandth of `n - 1`: two rows with weights 1 and `w` have a spread of
/// `sqrt(w) / (1 + w)`, here 0.0015 against 0.001, so the value at the
/// second row is the line's, that row's own value, not the weighted mean.
#[test]
fn the_line_is_fitted_down_to_a_thousandth_of_the_range() {
    let y = [3.0, 7.0];
    // A span far past the series gives both rows a tricube weight near 1.
    let at_second = |w2: f64| {
        let mut w = vec![0.0; 2];
        est(&y, 2, 101, 1, 2, 1, 2, &mut w, Some(&[1.0, w2]))
    };
    let line = at_second(2.25e-6);
    assert!((line - 7.0).abs() < 1e-6, "{line}");
    // Below the threshold, the weighted mean: nearly the first row's value.
    let mean = at_second(2.5e-7);
    assert!((mean - 3.0).abs() < 1e-5, "{mean}");
    // With three rows the threshold is 0.002: a spread of 0.001 is not past it.
    let y = [3.0, 7.0, 11.0];
    let mut w = vec![0.0; 3];
    let mean = est(&y, 3, 101, 1, 2, 1, 2, &mut w, Some(&[1.0, 1e-6, 0.0]));
    assert!((mean - 3.0).abs() < 1e-5, "{mean}");
}

/// A series with a season of 4 and one far spike, at row 7.
fn spiked() -> Vec<f64> {
    (0..30)
        .map(|i| {
            [1.5, -0.5, 2.0, -3.0][i % 4] + 0.1 * i as f64 + f64::from(u8::from(i == 7)) * 25.0
        })
        .collect()
}

/// The weight the fit's last passes gave the spike, at `outer` outer passes.
fn spike_weight(outer: usize) -> f64 {
    let cfg = StlCfg {
        outer_iter: Some(outer),
        ..StlCfg::new(4, 7)
    };
    Stl::new(&cfg).unwrap().fit(&spiked()).weights[7]
}

/// One outer pass after the first fit already weighs the spike out. (A test
/// apart from the next, and none with no outer pass, so that either fails
/// where the other would never end.)
#[test]
fn one_outer_pass_weighs_the_spike_out() {
    assert!(spike_weight(1) < 0.01);
}

/// So do two.
#[test]
fn two_outer_passes_weigh_the_spike_out() {
    assert!(spike_weight(2) < 0.01);
}

/// The loess's cutoffs are fractions of the radius, seen at a radius of
/// 2,000: a row within a thousandth of the position weighs as it does, and
/// one past 0.999 of the radius weighs nothing.
#[test]
fn the_cutoffs_scale_with_the_radius() {
    let n = 4001;
    let weight = |j: usize| {
        let mut y = vec![0.0; n];
        y[j - 1] = 1.0;
        let mut w = vec![0.0; n];
        est(&y, n, n, 0, 2001, 1, n, &mut w, None)
    };
    assert_eq!(weight(2002), weight(2001));
    assert_eq!(weight(2), 0.0);
    assert!(weight(4) > 0.0);
}

/// One row has no spread for a line: the local line of one row is that row.
#[test]
fn one_row_is_its_own_value() {
    let mut w = vec![0.0; 1];
    assert_eq!(est(&[5.0], 1, 3, 1, 0, 1, 1, &mut w, None), 5.0);
}

/// Two rows go through the loess as any others do. Each fit's other row is at
/// its radius and weighs nothing, so each row reads itself.
#[test]
fn two_rows_are_smoothed() {
    let y = [3.0, 7.0];
    let (mut ys, mut res) = (vec![f64::NAN; 2], vec![0.0; 2]);
    ess(&y, 2, 3, 1, 1, None, &mut ys, &mut res);
    assert!(
        (ys[0] - 3.0).abs() < 1e-12 && (ys[1] - 7.0).abs() < 1e-12,
        "{ys:?}"
    );
}

/// A jump past the series fits its first and last rows, each over its own
/// window, and draws the line between them.
#[test]
fn a_jump_past_the_series_fits_both_ends() {
    let y = [1.0, 8.0, 2.0, 9.0, 4.0];
    let (n, len) = (y.len(), 3);
    let (mut ys, mut res) = (vec![0.0; n], vec![0.0; n]);
    ess(&y, n, len, 1, 10, None, &mut ys, &mut res);
    let mut w = vec![0.0; n];
    let first = est(&y, n, len, 1, 1, 1, len, &mut w, None);
    let last = est(&y, n, len, 1, n, n - len + 1, n, &mut w, None);
    for (i, got) in ys.iter().enumerate() {
        let want = first + (last - first) * i as f64 / (n - 1) as f64;
        assert!((got - want).abs() < 1e-12, "row {i}: {got} {want}");
    }
}

/// A trend jump past half the trend's span: the last row reuses the window of
/// the last row the jump fitted, as the Fortran does. statsmodels 0.15.0's
/// `STL(y, period=4, seasonal=7, trend_jump=8).fit()` on `y[i] = ((i * 37) %
/// 11) / 4 + i / 10 + [1.5, -0.5, 2, -3, 0.75, -1.25][i % 6]`, printed as each
/// value's bits (Linux x86-64; within 1e-12 elsewhere, as `stl_tests.rs`).
#[test]
fn a_long_trend_jump_is_statsmodels() {
    let y: Vec<f64> = (0..30)
        .map(|i| {
            ((i * 37) % 11) as f64 * 0.25
                + i as f64 * 0.1
                + [1.5, -0.5, 2.0, -3.0, 0.75, -1.25][i % 6]
        })
        .collect();
    let cfg = StlCfg {
        trend_jump: 8,
        ..StlCfg::new(4, 7)
    };
    let fit = Stl::new(&cfg).unwrap().fit(&y);
    for (got, want) in [
        (&fit.seasonal, &LONG_JUMP_SEASONAL),
        (&fit.trend, &LONG_JUMP_TREND),
    ] {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let w = f64::from_bits(*w);
            if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                assert_eq!(g.to_bits(), w.to_bits(), "row {i}: {g} against {w}");
            } else {
                assert!((g - w).abs() <= 1e-12 * w.abs().max(30.0), "row {i}");
            }
        }
    }
}

const LONG_JUMP_SEASONAL: [u64; 30] = [
    0x3ff0ab888050d2c2,
    0xbfe0c36b452444a8,
    0x4001fa20cf2d8609,
    0xc005f2d794f7c2ec,
    0x3ff5ee43264e8dcb,
    0xbfeb81cfb2234f66,
    0x3ffd78a44bc44f4e,
    0xc002762c06ff11a4,
    0x3ffa193eb580e1a0,
    0xbff2b767695400e0,
    0x3ff6fd9586b0ca28,
    0xbffcd6e70437538d,
    0x3ffe98227e7165cb,
    0xbff8e115edac45ab,
    0x3ff25d893aa1ff7e,
    0xbff6a5f096277e50,
    0x3ffd46f09c6484c7,
    0xbff9093de8af8ea6,
    0x3ff201918be651e6,
    0xbff59a15e0643cac,
    0x3ff9ec76e605a0fe,
    0xbff6b86305770e58,
    0x3ff32c17cbd44956,
    0xbff4146d17eca948,
    0x3ff52f30dfeb965e,
    0xbff45d76380f5d33,
    0x3ff3f661576e4654,
    0xbff310d15d15207f,
    0x3ff07fd960b0f1e1,
    0xbff12bae46c8f59e,
];
const LONG_JUMP_TREND: [u64; 30] = [
    0x3fe8b8194c85e8ef,
    0x3fee3f7ea6bc00eb,
    0x3ff1e37200790c74,
    0x3ff4a724ad941872,
    0x3ff76ad75aaf2470,
    0x3ffa2e8a07ca306e,
    0x3ffcf23cb4e53c6c,
    0x3fffb5ef6200486a,
    0x40013cd1078daa34,
    0x4001bb4e63e8eafc,
    0x400239cbc0442bc4,
    0x4002b8491c9f6c8d,
    0x400336c678faad55,
    0x4003b543d555ee1d,
    0x400433c131b12ee6,
    0x4004b23e8e0c6fae,
    0x400530bbea67b076,
    0x4006142657f3d2af,
    0x4006f790c57ff4e8,
    0x4007dafb330c1722,
    0x4008be65a098395b,
    0x4009a1d00e245b94,
    0x400a853a7bb07dce,
    0x400b68a4e93ca007,
    0x400c4c0f56c8c240,
    0x400bff0fded6b3f8,
    0x400bb21066e4a5af,
    0x400b6510eef29767,
    0x400b18117700891e,
    0x400acb11ff0e7ad6,
];

/// Where every weight vanishes the last row fitted past the jump takes its
/// own value, as every row does.
#[test]
fn the_row_past_the_jump_takes_its_own_value_when_no_weight_is_left() {
    let y = [1.0, 8.0, 2.0, 9.0, 4.0, 7.0];
    let (mut ys, mut res) = (vec![0.0; 6], vec![0.0; 6]);
    ess(&y, 6, 3, 1, 2, Some(&[0.0; 6]), &mut ys, &mut res);
    assert_eq!(ys[5], y[5]);
}

/// A last row one past the jump's last is the loess at that row itself, to
/// the bit: nothing lies between to interpolate (`a + (b - a)` is not `b`
/// across so large a step).
#[test]
fn the_row_right_past_the_jump_is_its_own_fit() {
    // The last row's two weights, `t = (1 - 1/8)^3` and 1, nearly cancel
    // these two values, to a fit of a few hundred beside `1e17`.
    let y = [0.0, 0.0, 0.0, 0.0, 1e17, -0.669921875e17 + 1000.0];
    let (mut ys, mut res) = (vec![0.0; 6], vec![0.0; 6]);
    ess(&y, 6, 3, 0, 2, None, &mut ys, &mut res);
    let mut w = vec![0.0; 6];
    let last = est(&y, 6, 3, 0, 6, 4, 6, &mut w, None);
    assert_eq!(ys[5].to_bits(), last.to_bits());
}

/// A residual within a thousandth of `6 median |R|` keeps a weight of exactly
/// 1: residuals 0.01, 4, 5, 6, 7 have median 5, so up to 0.03.
#[test]
fn a_residual_near_zero_weighs_exactly_one() {
    let y = [0.01, 4.0, 5.0, 6.0, 7.0];
    let mut rw = [0.0; 5];
    rwts(&y, &[0.0; 5], &mut rw);
    assert_eq!(rw[0], 1.0);
    assert!(rw[1] < 1.0);
}
