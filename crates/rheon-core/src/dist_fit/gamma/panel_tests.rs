//! The panels of the bin quadrature in `u = ln z`: the part of a wide bin that
//! holds the law ([`bulk_within`]) and the number laid over it.

use super::*;
use crate::dist_fit::fit2::Family2;

/// The least `d > 0` at which one of the two lower bounds on the fall of the
/// log density over `d`, away from a point where its slope is `slope >= 0` and
/// its curvature `mass = A`, reaches `40`: `slope * d`, and `A` times
/// `quadratic(d)`, the bound on `e^±d - 1 ∓ d`, which rises on each of its
/// pieces. Each piece is bisected on its own, as the bound may drop where they
/// meet.
fn reach(slope: f64, mass: f64, quadratic: impl Fn(f64) -> f64, pieces: &[(f64, f64)]) -> f64 {
    let reaches = |d: f64| mass * quadratic(d) >= 40.0;
    let mut least = if slope > 0.0 {
        40.0 / slope
    } else {
        f64::INFINITY
    };
    for &(lo, hi) in pieces {
        let (mut lo, mut hi) = (lo, hi);
        if !reaches(hi) {
            continue;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if reaches(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        least = least.min(hi);
    }
    least
}

/// Past the law's bulk, where the density of `u` is under `e^-40` of its largest
/// in the bin, a bin is cut: at the point of the bin nearest the mode `ln a`,
/// `A = e^t` and the fall over `d` is at least
/// `(a - A) d + A (e^-d - 1 + d)` leftward, where `e^-d - 1 + d >= d^2/3` up to
/// `d = 1` and `d - 1` past it, and `(A - a) d + A (e^d - 1 - d)` rightward,
/// where `e^d - 1 - d >= d^2/2`.
#[test]
fn a_bin_is_cut_where_the_density_has_fallen_by_forty_nats() {
    // Shapes on both sides of `A = 120`, where the leftward bound changes its
    // piece, and modes left of, inside and right of the bin.
    for a in [0.5, 3.0, 50.0, 100.0, 119.0, 121.0, 500.0, 2e4] {
        let mode = libm::log(a);
        for (lo, hi) in [
            (-60.0, 60.0),
            (-0.01, 30.0),
            (-30.0, 0.01),
            (2.0, 50.0),
            (-50.0, -2.0),
        ] {
            let (ua, ub) = (mode + lo, mode + hi);
            let t = mode.clamp(ua, ub);
            let at = libm::exp(t);
            let left = reach(
                (a - at).max(0.0),
                at,
                |d| if d <= 1.0 { d * d / 3.0 } else { d - 1.0 },
                &[(0.0, 1.0), (1.0 + 1e-12, 1e6)],
            );
            let right = reach((at - a).max(0.0), at, |d| d * d / 2.0, &[(0.0, 1e6)]);
            let want = ((t - left).max(ua), (t + right).min(ub));
            let got = bulk_within(a, ua, ub);
            let close = |g: f64, w: f64| (g - w).abs() <= 1e-9 * (1.0 + w.abs());
            assert!(
                close(got.0, want.0) && close(got.1, want.1),
                "a {a} bin ({lo}, {hi}): {got:?}, not {want:?}"
            );
            // The sufficiency the bounds give: the density has fallen by 40 nats
            // wherever the bin was cut, from its largest at `t`.
            let ln_f = |u: f64| a * u - libm::exp(u);
            for (end, cut) in [(got.0, got.0 > ua), (got.1, got.1 < ub)] {
                if cut {
                    assert!(ln_f(t) - ln_f(end) >= 40.0 * (1.0 - 1e-9), "a {a} at {end}");
                }
            }
        }
    }
}

/// A panel spans at most 1/2 and 4 of the law's spreads `1/sqrt(a)`, at most 16
/// of them: the least such count, over the whole bin where 16 span it, and over
/// its bulk where they do not.
#[test]
fn a_bins_panels_are_the_fewest_that_hold_each_to_half_and_four_spreads() {
    let least = |width: f64, a: f64| {
        let widest = 0.5_f64.min(4.0 / libm::sqrt(a));
        (1..).find(|&n| width / n as f64 <= widest).unwrap()
    };
    // (shape, ln za, ln zb): narrow and wide bins, a law narrower than a half
    // step, exactly 16 panels' worth of a bin wider than its bulk, and bins
    // that need more than 16.
    for (a, ua, ub) in [
        (1.0, -1.0, 0.3),
        (1.0, -5.0, -2.2),
        (4.0, 0.5, 0.6),
        (400.0, 5.5, 6.4),
        (1e4, 9.2, 9.4),
        (64.0, libm::log(64.0) - 5.0, libm::log(64.0) + 2.9),
        (64.0, libm::log(64.0) - 9.0, libm::log(64.0) + 3.0),
        (1e4, 8.0, 10.0),
    ] {
        let (za, zb) = (libm::exp(ua), libm::exp(ub));
        let (ua, ub) = (libm::log(za), libm::log(zb));
        assert!(gamma_positive_bin_gl(a, za, zb).is_some(), "a {a}");
        let (l, r, n) = PANELS_LAID.with(std::cell::Cell::get);
        let want = if least(ub - ua, a) > 16 {
            bulk_within(a, ua, ub)
        } else {
            (ua, ub)
        };
        assert_eq!((l, r), want, "a {a} ({ua}, {ub}): the range");
        assert_eq!(n, least(r - l, a).min(16), "a {a} ({ua}, {ub}): the panels");
    }
}

/// A row's bin takes its probability from the incomplete gamma at its edges,
/// not from the quadrature: an exponential's bin is `e^-za - e^-zb`, at a
/// place where the quadrature's one panel of 8 points misses `ln P` by 0.008.
#[test]
fn a_rows_bin_takes_its_probability_from_the_incomplete_gamma() {
    let (za, zb) = (100.0, 150.0);
    let family = GammaLattice {
        floc: 0.0,
        h: zb - za,
    };
    let (ll, _) = family.eval(0.5 * (za + zb), &[0.0, 0.0]).unwrap();
    let want = -za + libm::log1p(-libm::exp(za - zb));
    assert!((ll - want).abs() <= 1e-10, "{ll} not {want}");
}
