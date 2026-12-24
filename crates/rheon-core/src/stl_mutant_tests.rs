//! STL's tests for what a changed operator could slip past, read against the
//! module's equations and statsmodels' rules.

use super::*;

/// A span of 3 is the smallest taken, for every smoother; 1 is refused.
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

/// Two rows are smoothed like any others: the local line of two rows is the
/// two rows.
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
