//! The lognormal binned to a lattice of step `h`: its bins' probabilities,
//! their slopes and the expected information, against their definitions.

use super::*;
use crate::dist_fit::start::Start;

fn phi(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

/// `P(a < X <= b)` of the lognormal `(mu, s)`, from whichever tail keeps its
/// digits.
fn bin(a: f64, b: f64, mu: f64, s: f64) -> f64 {
    let z = |x: f64| {
        if x > 0.0 {
            (libm::log(x) - mu) / s
        } else {
            f64::NEG_INFINITY
        }
    };
    let (za, zb) = (z(a), z(b));
    if za > 0.0 {
        phi(-za) - phi(-zb)
    } else {
        phi(zb) - phi(za)
    }
}

/// `ln P` of the bin of the value `y`, and its slopes in `μ` and `ln s`.
fn binned(y: f64, floc: f64, h: f64, mu: f64, ln_s: f64) -> (f64, [f64; 2]) {
    let lp = |mu: f64, ln_s: f64| {
        let a = (y - 0.5 * h - floc).max(0.0);
        let b = y + 0.5 * h - floc;
        libm::log(bin(a, b, mu, ln_s.exp()))
    };
    let d = 1e-5;
    let g = [
        (lp(mu + d, ln_s) - lp(mu - d, ln_s)) / (2.0 * d),
        (lp(mu, ln_s + d) - lp(mu, ln_s - d)) / (2.0 * d),
    ];
    (lp(mu, ln_s), g)
}

/// Every bin's log probability and slopes, and a value in no bin refused.
#[test]
fn a_bins_log_probability_and_slopes_are_its_definitions() {
    let (floc, h) = (1.5, 0.5);
    let m = LognormalLattice { floc, h };
    for (mu, ln_s) in [(0.0, 0.0), (0.9, -0.6), (-0.4, 0.5)] {
        for k in [0, 1, 2, 5, 12] {
            let y = floc + f64::from(k) * h;
            let (ll, g) = m.eval(y, &[mu, ln_s]).expect("a bin");
            let (want, slopes) = binned(y, floc, h, mu, ln_s);
            assert!(
                (ll - want).abs() <= 1e-10 * (1.0 + want.abs()),
                "{ll} {want}"
            );
            for i in 0..2 {
                assert!(
                    (g[i] - slopes[i]).abs() <= 1e-4 * (1.0 + slopes[i].abs()),
                    "mu {mu} ln_s {ln_s} k {k} slope {i}: {} {}",
                    g[i],
                    slopes[i]
                );
            }
        }
    }
    // The bin of a value half a step or more below `floc` holds nothing.
    assert!(m.eval(floc - 0.5 * h, &[0.0, 0.0]).is_none());
    assert!(m.eval(floc - 3.0, &[0.0, 0.0]).is_none());
    // A spread that is no number, or 0, or past the range.
    for ln_s in [f64::NAN, -1000.0, 1000.0] {
        assert!(m.eval(floc + h, &[0.0, ln_s]).is_none(), "{ln_s}");
        assert!(m.info(&[0.0, ln_s]).is_none(), "{ln_s}");
    }
}

/// The expected information is the bins' mean outer product of their slopes,
/// summed far past the mass; on a fine lattice it is the continuous one.
#[test]
fn the_information_is_the_bins_mean_outer_product() {
    for (floc, h, mu, s) in [
        (1.5, 1.0, 0.0, 0.8),
        (0.0, 0.5, 0.6, 0.5),
        (0.0, 0.8, -1.0, 1.1),
        (0.0, 0.02, 0.5, 0.4),
        (0.0, 0.3, -3.5, 1.4),
    ] {
        let ln_s = f64::ln(s);
        let m = LognormalLattice { floc, h };
        let got = m.info(&[mu, ln_s]).expect("information");
        let mut want = [0.0f64; 3];
        for k in 0..40_000 {
            let y = floc + f64::from(k) * h;
            let a = (y - 0.5 * h - floc).max(0.0);
            let b = y + 0.5 * h - floc;
            let p = bin(a, b, mu, s);
            if p > 1e-14 {
                let (_, g) = binned(y, floc, h, mu, ln_s);
                want[0] += p * g[0] * g[0];
                want[1] += p * g[0] * g[1];
                want[2] += p * g[1] * g[1];
            }
        }
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() <= 5e-4 * (want[0] + want[2]),
                "floc {floc} h {h} mu {mu} s {s} [{i}]: {} {}",
                got[i],
                want[i]
            );
        }
    }
}

/// The start is the mean and spread of `ln max(x, h/4)`, the spread held to
/// `[0.05, 10]`; rows that do not differ start nothing.
#[test]
fn the_start_is_the_logs_mean_and_spread() {
    let (floc, h) = (2.0, 1.0);
    let m = LognormalLattice { floc, h };
    let guess = |rows: &[(f64, f64)]| {
        let mut start = Start::default();
        for &(y, w) in rows {
            start.push(y, w, 1000);
        }
        let total: f64 = rows.iter().map(|r| r.1).sum();
        m.initial_guess(&start, total, 1.0, None)
    };
    let rows = [(2.0, 1.0), (3.0, 2.0), (6.0, 1.0), (12.0, 0.5), (4.0, 1.5)];
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let l = |y: f64| libm::log((y - floc).max(0.25 * h));
    let mean: f64 = rows.iter().map(|r| r.1 * l(r.0)).sum::<f64>() / total;
    let var: f64 = rows
        .iter()
        .map(|r| r.1 * (l(r.0) - mean).powi(2))
        .sum::<f64>()
        / total;
    let got = guess(&rows).expect("a start");
    assert!((got[0] - mean).abs() <= 1e-12, "{} {mean}", got[0]);
    assert!(
        (got[1] - f64::ln(var.sqrt())).abs() <= 1e-12,
        "{got:?} {var}"
    );
    // A spread under the floor, and one over the ceiling.
    let tight = guess(&[(100.0, 1.0), (100.0001, 1.0)]).expect("a start");
    assert!((tight[1] - f64::ln(0.05)).abs() <= 1e-12, "{tight:?}");
    let wide = guess(&[(2.0, 1.0), (1e40, 1.0)]).expect("a start");
    assert!((wide[1] - f64::ln(10.0)).abs() <= 1e-12, "{wide:?}");
    assert_eq!(guess(&[(5.0, 1.0), (5.0, 1.0)]), None);
}

/// The fit's box: `μ` free, `s` in `[1e-4, 50]`, and two parameters that pin
/// the fit, one in each coordinate.
#[test]
fn the_box_holds_the_shape_to_its_bounds() {
    let m = LognormalLattice { floc: 0.0, h: 1.0 };
    let (lo, hi) = m.param_box(None);
    assert_eq!((lo[0], hi[0]), (f64::NEG_INFINITY, f64::INFINITY));
    assert!((lo[1] - f64::ln(1e-4)).abs() <= 1e-12 && (hi[1] - f64::ln(50.0)).abs() <= 1e-12);
    for (theta, inside) in [
        ([0.0, 0.0], true),
        ([1e9, lo[1]], true),
        ([1.0, hi[1]], true),
        ([1.0, hi[1] + 1e-9], false),
        ([1.0, lo[1] - 1e-9], false),
        ([f64::INFINITY, 0.0], false),
        ([f64::NAN, 0.0], false),
    ] {
        assert_eq!(m.theta_in_bounds(&theta, None), inside, "{theta:?}");
    }
    assert_eq!(m.pinned(&[0.0, 0.0]), vec![[1.0, 0.0], [0.0, 1.0]]);
}

/// A bin whose slope overflows has no evaluation, though its log probability
/// is a number: `s` subnormal and `μ` on the bin's upper edge, where the
/// slope in `μ` is `-φ(0) / (0.5 s)`.
#[test]
fn a_bin_whose_slope_overflows_is_refused() {
    let m = LognormalLattice { floc: 0.0, h: 1.0 };
    let mu = libm::log(2.5);
    assert!(libm::exp(-740.0) > 0.0);
    assert!(m.eval(2.0, &[mu, -740.0]).is_none());
    // At an ordinary spread the same bin has one.
    assert!(m.eval(2.0, &[mu, 0.0]).is_some());
}

/// Where the mass runs past the 80th bin above the mode's, the information is
/// the bins' sum to there and the integral of the score's outer product over
/// the law beyond, which with `u = (ln x - mu) / s` is of a normal's moments.
#[test]
fn a_heavy_tail_past_the_summed_bins_is_integrated() {
    for (floc, h, mu, s) in [(3.0, 0.1, 0.0, 2.0), (1.0, 0.2, 1.0, 1.5)] {
        let m = LognormalLattice { floc, h };
        let got = m.info(&[mu, f64::ln(s)]).expect("information");
        let last = (f64::exp(mu - s * s) / h).round() as i32 + 80;
        // From `u` up: `E[(u/s)²]`, `E[(u/s)(u² - 1)]` and `E[(u² - 1)²]`.
        let u = (f64::ln((f64::from(last) + 0.5) * h) - mu) / s;
        let (above, d) = (
            phi(-u),
            f64::exp(-0.5 * u * u) / f64::sqrt(2.0 * std::f64::consts::PI),
        );
        let mut want = [
            (u * d + above) / (s * s),
            (u * u + 1.0) * d / s,
            (u * u * u + u) * d + 2.0 * above,
        ];
        for k in 0..=last {
            let y = floc + f64::from(k) * h;
            let a = (y - 0.5 * h - floc).max(0.0);
            let b = y + 0.5 * h - floc;
            let (_, g) = binned(y, floc, h, mu, f64::ln(s));
            let p = bin(a, b, mu, s);
            want[0] += p * g[0] * g[0];
            want[1] += p * g[0] * g[1];
            want[2] += p * g[1] * g[1];
        }
        for i in 0..3 {
            let d = (got[i] - want[i]).abs() / (want[0] + want[2]);
            assert!(
                d <= 1e-8,
                "floc {floc} h {h} mu {mu} s {s} [{i}]: {d:e} {} {}",
                got[i],
                want[i]
            );
        }
    }
}

/// At a step other than 1 the start floors each value at a quarter step, and
/// a row sitting exactly at the mean counts towards the spread like any other.
#[test]
fn the_starts_floor_is_the_steps_and_a_row_at_the_mean_is_no_fault() {
    let (floc, h) = (2.0, 0.5);
    let m = LognormalLattice { floc, h };
    let mut start = Start::default();
    let rows = [(2.0, 1.0), (4.0, 2.0), (6.0, 1.0)];
    for (y, w) in rows {
        start.push(y, w, 1000);
    }
    // x = 0, 2, 4 at shares ¼, ½, ¼: the mean is 2, where the middle row is.
    let l = [libm::log(0.25 * h), libm::log(2.0), libm::log(4.0)];
    let mean = 0.25 * l[0] + 0.5 * l[1] + 0.25 * l[2];
    let var =
        0.25 * (l[0] - mean).powi(2) + 0.5 * (l[1] - mean).powi(2) + 0.25 * (l[2] - mean).powi(2);
    let got = m.initial_guess(&start, 4.0, 1.0, None).expect("a start");
    assert!((got[0] - mean).abs() <= 1e-12, "{got:?} {mean}");
    assert!(
        (got[1] - f64::ln(var.sqrt())).abs() <= 1e-12,
        "{got:?} {var}"
    );
}

/// A law narrow beside the step, far above its floor, has the bins'
/// information, short of the continuous one.
#[test]
fn a_narrow_law_far_above_its_floor_is_binned() {
    let (h, mu, s) = (1.0, f64::ln(20.0), 0.05);
    let m = LognormalLattice { floc: 0.0, h };
    let got = m.info(&[mu, f64::ln(s)]).expect("information");
    let mut want = 0.0;
    for k in 0..=60 {
        let y = f64::from(k) * h;
        let p = bin((y - 0.5 * h).max(0.0), y + 0.5 * h, mu, s);
        if p > 1e-14 {
            let (_, g) = binned(y, 0.0, h, mu, f64::ln(s));
            want += p * g[0] * g[0];
        }
    }
    assert!(want < 0.95 / (s * s), "{want}");
    assert!((got[0] - want).abs() <= 5e-4 * want, "{} {want}", got[0]);
}
