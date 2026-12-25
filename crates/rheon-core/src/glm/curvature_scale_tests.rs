//! The re-read's scale, penalty and power, each in closed form, and the rows
//! it applies to.

use super::*;
use crate::glm::tests::cfg_of;

/// A `3 × 3` matrix packed lower by rows, diagonal `d`, the rest `off`.
fn packed(d: [f64; 3], off: f64) -> Vec<f64> {
    vec![d[0], off, d[1], off, off, d[2]]
}

/// `σ = (1 + s / G'₀₀)^e`.
#[test]
fn the_scale_is_the_corners_move_to_the_power() {
    let g = packed([4.0, 2.0, 1.0], 0.5);
    for (e, s, want) in [
        (1.0, 2.0, 1.5),
        (-1.0, 2.0, 1.0 / 1.5),
        (0.5, 2.0, 1.5_f64.sqrt()),
        (1.0, -2.0, 0.5),
    ] {
        let got = scale(e, s, &g).expect("a scale");
        assert!((got - want).abs() < 1e-15, "{e} {s}: {got}");
    }
}

/// `G` is left as it is where the corner is not above 0, `1 + a` is not, the
/// scale is 1 or not a finite number above 0, or the scaled `G` would not be
/// finite.
#[test]
fn g_is_left_where_the_scale_cannot_be_taken() {
    let g = packed([4.0, 2.0, 1.0], 0.5);
    for corner in [0.0, -4.0, f64::NAN] {
        assert_eq!(scale(1.0, 2.0, &packed([corner, 2.0, 1.0], 0.5)), None);
    }
    assert_eq!(scale(1.0, 2.0, &[]), None);
    // `1 + a` of 0, and of −1.5, whose square is a number.
    assert_eq!(scale(1.0, -4.0, &g), None);
    assert_eq!(scale(2.0, -10.0, &g), None);
    assert_eq!(scale(1.0, f64::INFINITY, &g), None);
    // No move; a power past the doubles; one under them.
    assert_eq!(scale(1.0, 0.0, &g), None);
    assert_eq!(scale(2000.0, 4.0, &g), None);
    assert_eq!(scale(2000.0, -2.0, &g), None);
}

/// `G` is finite after the scale where its largest diagonal entry is: an
/// entry on the diagonal that would overflow refuses it, wherever it stands,
/// and one off it does not.
#[test]
fn a_diagonal_that_would_overflow_refuses_the_scale() {
    for at in [0, 1, 2] {
        let mut d = [1.0, 1.0, 1.0];
        d[at] = 1e308;
        // `a = G'₀₀` doubles, whatever the corner.
        assert_eq!(scale(1.0, d[0], &packed(d, 0.0)), None, "diagonal {at}");
    }
    assert_eq!(scale(1.0, 1.0, &packed([1.0, 1.0, 1.0], 1e308)), Some(2.0));
}

/// The penalty is divided by `σ`, the one it held kept, and `1/σ` returned.
#[test]
fn softening_divides_the_penalty_by_the_scale() {
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 2, 0)).unwrap();
    m.work.pen = vec![4.0, 0.0, 6.0];
    assert_eq!(m.work.soften(2.0), 0.5);
    assert_eq!(m.work.pen, [2.0, 0.0, 3.0]);
    assert_eq!(m.work.pen_kept, [4.0, 0.0, 6.0]);
}

/// Under the log link of a variance `μᵖ` a row's weight moves as `e^{(2−p)δ}`;
/// under another link, for no power of the mean, or at `p = 2`, not at all.
#[test]
fn the_curvatures_power_is_two_less_the_variance_power() {
    let power = |family, link, p| {
        curvature_power(&Family {
            family,
            link,
            power: p,
        })
    };
    use crate::glm::GlmLink::{Inverse, Log, Logit};
    assert_eq!(power(GlmFamily::Poisson, Log, 0.0), Some(1.0));
    assert_eq!(power(GlmFamily::Tweedie, Log, 1.5), Some(0.5));
    assert_eq!(power(GlmFamily::Tweedie, Log, 3.0), Some(-1.0));
    assert_eq!(power(GlmFamily::Gamma, Log, 0.0), None);
    assert_eq!(power(GlmFamily::Binomial, Logit, 0.0), None);
    assert_eq!(power(GlmFamily::NegativeBinomial, Log, 0.5), None);
    assert_eq!(power(GlmFamily::Gamma, Inverse, 0.0), None);
    assert_eq!(power(GlmFamily::Tweedie, Log, f64::INFINITY), None);
}

/// The past rows are re-read beside an intercept once the start is over: the
/// level found and the refit run.
#[test]
fn the_reread_applies_once_the_start_is_over() {
    let poisson = |refit_rows, fit_intercept| {
        Glm::new(GlmCfg {
            max_step: f64::INFINITY,
            fit_intercept,
            ..cfg_of(GlmFamily::Poisson, 1, refit_rows)
        })
        .unwrap()
    };
    let fed = |mut m: Glm, rows: usize| {
        for i in 0..rows {
            m.step(&[0.1 * (i % 7) as f64], &[Some(4.0)], 1.0, 1.0);
        }
        m
    };
    let waiting = poisson(0, true);
    assert!(waiting.waits(0) && waiting.rereads(0).is_none());
    let started = fed(poisson(0, true), 30);
    assert!(!started.waits(0));
    assert_eq!(started.rereads(0), Some(1.0));
    let pending = fed(poisson(1000, true), 30);
    assert!(!pending.refit[0].done);
    assert_eq!(pending.rereads(0), None);
    let refit = fed(poisson(20, true), 30);
    assert!(refit.refit[0].done);
    assert_eq!(refit.rereads(0), Some(1.0));
    assert_eq!(fed(poisson(0, false), 30).rereads(0), None);
}
