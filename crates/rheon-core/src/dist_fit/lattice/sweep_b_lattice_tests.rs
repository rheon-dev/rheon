//! Tests for surviving mutants of `lattice`: the interval probabilities and
//! their scores in the tails, the panels of the quadrature, and the
//! phase-averaged information's guards.
//!
//! The reference values are mpmath's at 60 digits:
//! `mp.log(mp.ncdf(-za) - mp.ncdf(-zb))`, `(npdf(za) - npdf(zb))/P` and
//! `(za npdf(za) - zb npdf(zb))/P` for a standard normal interval,
//! `sqrt(pi/2) exp(z²/2) erfc(z/√2)` for Mills' ratio.

use super::*;

const INF: f64 = f64::INFINITY;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got} vs {want}"
    );
}

fn pdf(z: f64) -> f64 {
    INV_SQRT_TAU * libm::exp(-0.5 * z * z)
}

/// `(Φ(z), 1 − Φ(z))`, from the error function.
fn phi_sf(z: f64) -> (f64, f64) {
    let r = std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * libm::erfc(-z * r), 0.5 * libm::erfc(z * r))
}

/// `ln pdf` of `N(c, s²)` at `t` with its score in `(c, ln s)`.
fn ll_score(t: f64, c: f64, s: f64) -> (f64, [f64; 2]) {
    let z = (t - c) / s;
    (
        -0.5 * z * z - HALF_LN_TAU - libm::log(s),
        [z / s, z * z - 1.0],
    )
}

#[test]
fn mills_ratio_is_the_normals_scaled_upper_tail() {
    for (z, want) in [
        (5.0, 0.192_808_104_715_315_76),
        (10.0, 0.099_028_596_471_731_92),
        (40.0, 0.024_984_404_205_720_57),
        (1e8, 9.999_999_999_999_999e-9),
        (2e8, 4.999_999_999_999_999_9e-9),
        (1e200, 1e-200),
    ] {
        let got = mills_ratio(z);
        assert!(
            (got - want).abs() <= 4e-16 * want,
            "R({z}) = {got:e}, want {want:e}"
        );
    }
}

/// The difference `p` is taken as it is only when positive, at least `1e-4`
/// of the smaller of `F(b)` and `S(a)`, and at least `1e-300`.
#[test]
fn a_difference_is_well_conditioned_only_above_both_floors() {
    for (p, fb, sa, want) in [
        (0.5, 0.6, 0.5, true),
        (5e-5, 0.5, 0.5, true),
        (4.9e-5, 0.5, 0.5, false),
        (2e-6, 0.5, 0.5, false),
        (2e-6, 1e-2, 0.5, true),
        (2e-6, 0.5, 1e-2, true),
        (1e-300, 1e-300, 1.0, true),
        (1e-301, 1e-301, 1.0, false),
        (0.0, 0.0, 0.0, false),
        (-1.0, 0.0, 0.0, false),
    ] {
        assert_eq!(
            prob_well_conditioned(p, fb, sa),
            want,
            "({p:e}, {fb:e}, {sa})"
        );
    }
}

fn normal_log_prob(a: f64, b: f64) -> f64 {
    interval_log_prob(a, b, phi_sf, |x| -0.5 * x * x - HALF_LN_TAU)
}

/// Narrow intervals and those past where `Φ` underflows are integrated in
/// logs, to the reference value.
#[test]
fn a_narrow_or_deep_interval_has_its_log_probability() {
    for (a, b, want) in [
        (2.0, 2.000_01, -14.431_873_998_168_35),
        (40.0, 40.2, -804.608_769_253_416_5),
        (-40.2, -40.0, -804.608_769_253_416_5),
    ] {
        close(normal_log_prob(a, b), want, 1e-11, &format!("[{a}, {b}]"));
    }
}

/// A tail bin many units wide, over which the log density falls by thousands,
/// still has a finite log probability below the tail's own, `ln Φ(−38)`.
#[test]
fn a_wide_deep_tail_bin_has_a_finite_log_probability() {
    for (a, b) in [(38.0, 80.0), (-80.0, -38.0)] {
        let got = normal_log_prob(a, b);
        assert!(got.is_finite() && got < -700.0, "[{a}, {b}]: {got}");
    }
}

#[test]
fn an_empty_or_undefined_interval_has_no_probability() {
    let flat = |a, b| interval_log_prob(a, b, |_| (0.5, 0.5), |_| 0.0);
    for (a, b) in [(2.0, 1.0), (1.0, 1.0), (f64::NAN, 1.0), (1.0, f64::NAN)] {
        assert_eq!(flat(a, b), -INF, "[{a}, {b}]");
    }
}

/// Where the density is nowhere finite the distribution function's difference
/// is used, however small a part of it that is.
#[test]
fn without_a_finite_density_the_cdfs_difference_is_taken() {
    let cdf = |x: f64| {
        let f = if x == 1.0 { 0.1 } else { 0.1 + 1e-9 };
        (f, 1.0 - f)
    };
    let got = interval_log_prob(1.0, 2.0, cdf, |_| -INF);
    assert_eq!(got, libm::log((0.1 + 1e-9) - 0.1));
    let got = interval_log_prob(1.0, 2.0, |_| (0.5, 0.5), |_| -INF);
    assert_eq!(got, -INF);
}

#[test]
fn a_normal_intervals_log_probability_and_scores() {
    for (za, zb, want, tol) in [
        (
            2.0,
            2.000_01,
            [
                -14.431_873_998_168_35,
                2.000_004_999_983_333,
                3.000_019_999_966_666_5,
            ],
            1e-12,
        ),
        (
            40.0,
            40.2,
            [
                -804.608_769_253_416_5,
                40.024_903_429_121_96,
                1_600.993_504_101_142_6,
            ],
            1e-9,
        ),
        (
            -40.2,
            -40.0,
            [
                -804.608_769_253_416_5,
                -40.024_903_429_121_96,
                1_600.993_504_101_142_6,
            ],
            1e-9,
        ),
        (
            -INF,
            -40.0,
            [
                -804.608_442_013_753_8,
                -40.024_968_847_207_26,
                1_600.998_753_888_290_5,
            ],
            1e-12,
        ),
        // The bulk on one side of a huge interval: the upper survivals.
        (
            0.1,
            1000.0,
            [
                -0.776_154_592_730_273_3,
                0.862_617_471_530_936_1,
                0.086_261_747_153_093_62,
            ],
            1e-12,
        ),
        // Wider than 2 units in the tail: two panels of the rule.
        (
            38.0,
            40.5,
            [
                -726.557_216_018_820_1,
                38.026_279_466_575_87,
                1_444.998_619_729_883,
            ],
            5e-4,
        ),
    ] {
        let (ll, gc, gs) = normal_interval_ll_score(za, zb).unwrap();
        for (got, want) in [ll, gc, gs].into_iter().zip(want) {
            close(got, want, tol, &format!("[{za}, {zb}]"));
        }
    }
}

#[test]
fn a_normal_interval_that_is_empty_undefined_or_out_of_range_has_none() {
    for (za, zb) in [(1.0, 0.0), (1.0, 1.0), (f64::NAN, 0.0), (0.0, f64::NAN)] {
        assert_eq!(normal_interval_ll_score(za, zb), None, "[{za}, {zb}]");
    }
    // The score in `ln s`, about `z²`, is past the largest double.
    assert_eq!(normal_interval_ll_score(-INF, -1.5e154), None);
    assert_eq!(
        normal_interval_ll_score(1.5e154, 1.5e154_f64.next_up()),
        None
    );
}

/// [`interval_eval`] of `N(c, s²)` with the step's scale `s`, against the
/// closed forms `ln(Φ(z_b) − Φ(z_a))`, `(φ(z_a) − φ(z_b))/(P s)` and
/// `(z_a φ(z_a) − z_b φ(z_b))/P`.
fn check_normal(a: f64, b: f64, c: f64, s: f64, tol: f64) {
    let (za, zb) = ((a - c) / s, (b - c) / s);
    let p = phi_sf(zb).0 - phi_sf(za).0;
    let (ll, g) = interval_eval(
        a,
        b,
        &[],
        s,
        |x| phi_sf((x - c) / s),
        |t| Some(ll_score(t, c, s)),
    )
    .unwrap();
    let what = format!("[{a}, {b}] c={c} s={s}");
    close(ll, libm::log(p), tol, &what);
    close(g[0] * s, (pdf(za) - pdf(zb)) / p, tol, &what);
    close(g[1], (za * pdf(za) - zb * pdf(zb)) / p, tol, &what);
}

/// The interval is cut into panels no wider than twice the scale, wherever it
/// lies and whatever the scale.
#[test]
fn an_interval_many_scales_wide_is_integrated_to_the_closed_form() {
    check_normal(-8.0, 8.0, 0.3, 1.0, 1e-10);
    check_normal(-0.8, 0.8, 0.03, 0.1, 1e-10);
    check_normal(0.0, 1.6e-8, 8.3e-9, 1e-9, 1e-6);
    check_normal(1e-30, 8.0, 4.0, 0.5, 1e-10);
    check_normal(1e13, 1e13 + 8.0, 1e13 + 4.0, 0.5, 1e-2);
}

#[test]
fn an_interval_or_scale_out_of_range_gives_nothing() {
    let run = |a: f64, b: f64, s: f64| {
        interval_eval(a, b, &[], s, |x| phi_sf(x), |t| Some(ll_score(t, 0.0, 1.0)))
    };
    assert!(run(0.0, 1.0, 1.0).is_some());
    for (a, b, s) in [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, -1.0),
        (0.0, 1.0, f64::NAN),
        (0.0, 1.0, INF),
    ] {
        assert_eq!(run(a, b, s), None, "[{a}, {b}] s={s}");
    }
}

/// A kink splits the interval once, however often it is named, and only the
/// first two named split it.
#[test]
fn a_kink_splits_the_interval_once_and_two_kinks_at_most() {
    let run = |a: f64, b: f64, kinks: &[f64]| {
        interval_eval(
            a,
            b,
            kinks,
            1.0,
            |x| phi_sf((x - 1.5) / 0.1),
            |t| Some(ll_score(t, 1.5, 0.1)),
        )
    };
    assert_eq!(run(-16.0, 16.0, &[0.0]), run(-16.0, 16.0, &[0.0, 0.0]));
    assert_eq!(
        run(-16.0, 16.0, &[-1.0, 0.0]),
        run(-16.0, 16.0, &[-1.0, 0.0, 1.0])
    );
    // Two segments that take the whole budget of panels leave none for a
    // third.
    assert!(run(-24.0, 24.0, &[-8.0, 8.0]).is_some());
}

/// Segments of 8, 4 and 8 panels' width: the last gets the 4 panels left of
/// the 16, and they cover all of it.
#[test]
fn the_last_segment_is_covered_by_the_panels_left() {
    let (a, b, c) = (-24.0, 16.0, 12.0);
    let (_, g) = interval_eval(
        a,
        b,
        &[-8.0, 0.0],
        1.0,
        |x| phi_sf(x - c),
        |t| Some(ll_score(t, c, 1.0)),
    )
    .unwrap();
    let (za, zb) = (a - c, b - c);
    let p = phi_sf(zb).0 - phi_sf(za).0;
    close(g[0], (pdf(za) - pdf(zb)) / p, 1e-3, "score in c");
    close(
        g[1],
        (za * pdf(za) - zb * pdf(zb)) / p,
        1e-3,
        "score in ln s",
    );
}

/// On an interval with a kink inside or more than four scales wide, the log
/// probability is the distribution function's difference; otherwise it is the
/// density's integral. The two closures here disagree on purpose: a logistic
/// distribution function and a normal density.
#[test]
fn which_of_the_cdf_and_the_density_gives_the_log_probability() {
    let run = |a: f64, b: f64, kinks: &[f64], c: f64, s: f64, cdf_flat: bool| {
        let got = interval_eval(
            a,
            b,
            kinks,
            s,
            |x| {
                if cdf_flat {
                    return (0.5, 0.5);
                }
                let f = 1.0 / (1.0 + libm::exp(-(x - c) / s));
                (f, 1.0 - f)
            },
            |t| Some(ll_score(t, c, s)),
        )
        .unwrap()
        .0;
        let logistic = |x: f64| 1.0 / (1.0 + libm::exp(-(x - c) / s));
        let from_cdf = libm::log(logistic(b) - logistic(a));
        let from_density = libm::log(phi_sf((b - c) / s).0 - phi_sf((a - c) / s).0);
        assert!((from_cdf - from_density).abs() > 1e-3);
        if (got - from_cdf).abs() < 1e-6 {
            "cdf"
        } else if (got - from_density).abs() < 1e-6 {
            "density"
        } else {
            panic!("[{a}, {b}] s={s}: {got}, not {from_cdf} nor {from_density}")
        }
    };
    // (a, b, kinks, centre, scale, which)
    for (a, b, kinks, c, s, want) in [
        (-0.5, 0.5, &[][..], 0.0, 1.0, "density"),
        (-0.5, 0.5, &[0.0][..], 0.0, 1.0, "cdf"),
        (-0.5, 0.5, &[-0.5][..], 0.0, 1.0, "density"),
        (-0.5, 0.5, &[0.5][..], 0.0, 1.0, "density"),
        (-0.5, 0.5, &[2.0][..], 0.0, 1.0, "density"),
        (-0.5, 0.5, &[-2.0][..], 0.0, 1.0, "density"),
        (-2.0, 2.0, &[][..], 0.0, 1.0, "density"),
        (-3.0, 3.0, &[][..], 0.0, 1.0, "cdf"),
        (0.0, 2.0, &[][..], 1.0, 0.25, "cdf"),
        (0.0, 30.0, &[][..], 12.0, 10.0, "density"),
        (100.0, 101.0, &[][..], 100.3, 1.0, "density"),
        (-1.0, 10.0, &[][..], 4.0, 1.0, "cdf"),
    ] {
        assert_eq!(
            run(a, b, kinks, c, s, false),
            want,
            "[{a}, {b}] {kinks:?} s={s}"
        );
    }
    // A difference that says nothing leaves the density's integral.
    let (a, b) = (-3.0, 3.0);
    let got = interval_eval(
        a,
        b,
        &[],
        1.0,
        |_| (0.5, 0.5),
        |t| Some(ll_score(t, 0.0, 1.0)),
    )
    .unwrap()
    .0;
    close(got, libm::log(phi_sf(b).0 - phi_sf(a).0), 1e-9, "flat cdf");
}

/// A normal bin's log probability and score about `(c, ln s)`.
fn normal_bin(y: f64, h: f64, c: f64, s: f64) -> (f64, [f64; 2]) {
    let (za, zb) = ((y - 0.5 * h - c) / s, (y + 0.5 * h - c) / s);
    let p = if za > 0.0 {
        phi_sf(za).1 - phi_sf(zb).1
    } else {
        phi_sf(zb).0 - phi_sf(za).0
    };
    (
        libm::log(p),
        [
            (pdf(za) - pdf(zb)) / (p * s),
            (za * pdf(za) - zb * pdf(zb)) / p,
        ],
    )
}

fn normal_info(c: f64, s: f64, h: f64, cont: [f64; 3]) -> Option<[f64; 3]> {
    phase_avg_info(
        c,
        s,
        h,
        cont,
        |y| Some(normal_bin(y, h, c, s)),
        |x| phi_sf((x - c) / s),
        |x| Some(ll_score(x, c, s).1),
    )
}

/// The average over the two half-shifted grids of `Σ_k P_k g_k g_kᵀ`, against
/// the sum over every bin within 9 scales.
#[test]
fn the_information_is_the_average_over_two_grids_of_the_bins() {
    let (c, s) = (1.7, 1.3);
    // The coarse step is one where the grid's phase matters.
    for h in [0.8, 4.0 * 1.3] {
        let mut want = [0.0; 3];
        for phase in [0.0, 0.5] {
            for k in -15..=15 {
                let (l, g) = normal_bin(c + (k as f64 + phase) * h, h, c, s);
                let p = 0.5 * libm::exp(l);
                if p > 0.0 {
                    want[0] += p * g[0] * g[0];
                    want[1] += p * g[0] * g[1];
                    want[2] += p * g[1] * g[1];
                }
            }
        }
        let got = normal_info(c, s, h, [0.0; 3]).unwrap();
        for k in 0..3 {
            close(got[k], want[k], 1e-6, &format!("h={h} entry {k}"));
        }
    }
}

/// From `h ≥ 0.15 s` on the information is the bins'; below, the continuous
/// one given.
#[test]
fn the_information_is_the_bins_from_fine_ratio_times_the_scale() {
    let cont = [7.0, 8.0, 9.0];
    let at = normal_info(0.4, 2.0, FINE_RATIO * 2.0, cont).unwrap();
    assert_ne!(at, cont);
    assert_eq!(normal_info(0.4, 2.0, 0.2, cont), Some(cont));
}

#[test]
fn a_step_or_scale_out_of_range_has_no_information() {
    let cont = [1.0, 0.0, 2.0];
    for (s, h) in [
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (0.0, 1.0),
        (-1.0, 1.0),
        (INF, 1.0),
        (f64::NAN, 1.0),
    ] {
        assert_eq!(normal_info(0.0, s, h, cont), None, "s={s} h={h}");
    }
}

/// The scale is checked itself: bins that would read at any scale give none
/// at a scale of 0.
#[test]
fn a_scale_of_zero_has_no_information_whatever_the_bins() {
    let got = phase_avg_info(
        0.0,
        0.0,
        1.0,
        [1.0, 0.0, 2.0],
        |y| Some(normal_bin(y, 1.0, 0.0, 1.0)),
        phi_sf,
        |x| Some(ll_score(x, 0.0, 1.0).1),
    );
    assert_eq!(got, None);
}

/// A wide bin far out in a tail, over which the density falls by hundreds of
/// orders of magnitude, has the tail's log probability, `−z²/2 − ln(z√(2π))`
/// at its near end `z`, and that end's score. The rule's panels are too coarse
/// there for more than a few digits.
#[test]
fn a_wide_bin_far_out_is_read_at_its_near_end() {
    for (za, zb, near, slack) in [
        (-116.0_f64, -100.0_f64, -100.0_f64, 10.0),
        (100.0, 116.0, 100.0, 10.0),
        (-40.5, -38.0, -38.0, 0.1),
        (-501.9, -500.0, -500.0, 30.0),
    ] {
        let (ll, gc, _) = normal_interval_ll_score(za, zb).unwrap();
        let z = near.abs();
        let tail = -0.5 * z * z - libm::log(z) - HALF_LN_TAU;
        assert!((ll - tail).abs() < slack, "[{za}, {zb}]: {ll} vs {tail}");
        assert!(
            (gc - near).abs() < 0.1 * slack.min(1.0) + 1.0,
            "[{za}, {zb}]: {gc}"
        );
    }
}

/// A kink given at an end of the interval splits nothing and leaves both
/// interior ones their place: the score of a step function, split at each of
/// its steps, is its exact conditional mean.
#[test]
fn a_kink_at_an_end_takes_no_interior_kinks_place() {
    // Density 1 below 2.5 and 3 from there on, over [0, 3]: `P(t < 2.5) = 5/8`.
    let step = |t: f64| {
        Some(if t < 2.5 {
            (0.0, [1.0])
        } else {
            (libm::log(3.0), [0.0])
        })
    };
    for kinks in [[0.0, 1.0, 2.5], [3.0, 1.0, 2.5]] {
        let (_, g) =
            interval_eval(0.0, 3.0, &kinks, 2.0, |x| (x / 4.0, 1.0 - x / 4.0), step).unwrap();
        close(g[0], 0.625, 1e-14, &format!("{kinks:?}"));
    }
}
