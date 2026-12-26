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

/// Against 80-digit `mpmath.quad` values, `gamma_positive_bin_gl` retains full
/// precision up to `A_MAX = 1e6` (both with the mode inside the bin and with
/// the mode to either side), avoiding the 7-digit cancellation of
/// `a * u - exp(u) - ln_gamma(a)`.
#[test]
fn large_shape_quadrature_matches_high_precision_without_cancellation() {
    let cases = [
        (
            0.5,
            0.1,
            2.0,
            -0.495_574_873_039_039_24,
            0.087_738_816_470_972_04,
            0.564_095_158_588_811_2,
        ),
        (
            19.99,
            15.0,
            25.0,
            -0.298_911_734_177_319_5,
            -0.266_131_180_370_882_1,
            0.054_741_673_050_394_47,
        ),
        (
            20.0,
            10.0,
            40.0,
            -0.003_637_251_660_807_481,
            0.033_603_676_113_451_976,
            0.049_661_041_507_559_48,
        ),
        (
            20.0,
            25.0,
            60.0,
            -2.013_093_408_000_703_5,
            7.773_540_262_256_199_5,
            6.996_498_157_416_706,
        ),
        (
            20.0,
            5.0,
            15.0,
            -2.081_196_121_503_607_4,
            -6.701_354_292_633_725_5,
            -7.775_755_392_273_356,
        ),
        (
            1e4,
            9_950.0,
            10_050.0,
            -0.959_917_291_342_401_7,
            -0.076_618_037_119_690_6,
            0.383_094_809_204_973_24,
        ),
        (
            5e4,
            49_505.0,
            49_800.0,
            -1.757_928_696_223_181_5,
            -302.555_523_956_783_6,
            -303.032_493_493_406_8,
        ),
        (
            1e6,
            999_500.0,
            1_000_500.0,
            -0.959_916_343_272_811_4,
            -0.076_617_575_116_572_38,
            0.383_087_921_819_432_3,
        ),
        (
            1e6,
            1_005_000.0,
            1_006_000.0,
            -15.027_215_598_205_977,
            5_183.949_368_596_798,
            5_171.044_278_739_757,
        ),
        (
            1e6,
            994_000.0,
            995_000.0,
            -15.109_991_223_404_991,
            -5_182.342_564_272_772,
            -5_195.332_246_985_61,
        ),
        // Deep right/left tails (`ln_p < -745`), where failing to clamp `u*`
        // to `[ua, ub]` underflows `exp(dl)` to `0.0` (`None`).
        (
            20.0,
            1_000.0,
            1_001.0,
            -908.543_254_688_062_4,
            980.419_531_173_081_9,
            78.753_013_804_691_2,
        ),
        (
            1_000.0,
            19.9,
            20.0,
            -2_936.383_103_218_981_4,
            -980.019_646_534_695_8,
            -3_912.506_158_241_766_6,
        ),
    ];
    for (a, za, zb, want_ln_p, want_lns, want_lna) in cases {
        let (ln_p, g_lns, g_lna) = gamma_positive_bin_gl(a, za, zb).unwrap();
        // Wide bins (`a = 20 [10, 40]` spans 2.07 spreads/panel) have ~3e-12
        // 8-point GL truncation error; narrow/large-`a` bins hold to 1e-12.
        let ln_p_tol = if a >= 1e4 { 1e-12 } else { 1e-11 };
        assert!(
            (ln_p - want_ln_p).abs() <= ln_p_tol * want_ln_p.abs().max(1.0),
            "a={a} [{za},{zb}] ln_p={ln_p:.16} want={want_ln_p:.16} err={:e}",
            (ln_p - want_ln_p).abs()
        );
        let score_tol = if a >= 1e4 { 1e-11 } else { 1e-10 };
        assert!(
            (g_lns - want_lns).abs() <= score_tol * want_lns.abs().max(a.sqrt()).max(1.0),
            "a={a} [{za},{zb}] g_lns={g_lns:.16} want={want_lns:.16} err={:e}",
            (g_lns - want_lns).abs()
        );
        assert!(
            (g_lna - want_lna).abs() <= score_tol * want_lna.abs().max(a.sqrt()).max(1.0),
            "a={a} [{za},{zb}] g_lna={g_lna:.16} want={want_lna:.16} err={:e}",
            (g_lna - want_lna).abs()
        );
    }

    // Seam-adjacent single-panel bin (`h` down to `-0.00995` inside `|h| < 1e-2`):
    // 8-point GL truncation error is 2.99e-12; 4-term Horner pushed error to 5.86e-12.
    let (ln_p, g_lns, g_lna) = gamma_positive_bin_gl(5e4, 49_505.0, 50_000.0).unwrap();
    assert!((ln_p - (-0.718_730_691_077_264_4)).abs() <= 4e-12);
    assert!((g_lns - (-167.499_767_096_165_39)).abs() <= 2e-8);
    assert!((g_lna - (-167.422_912_389_648_1)).abs() <= 2e-8);

    // Pin both branches, the `< 1e-2` boundary (`0.01` takes `libm::expm1`),
    // and every Horner term of `expm1_and_minus` against 100-digit exact values.
    let (eh_at, em_at) = expm1_and_minus(0.01);
    assert!((eh_at - 0.010_050_167_084_168_058).abs() <= 1e-16);
    assert!(
        (em_at - 5.016_708_416_805_754e-5).abs() <= 1.5e-18,
        "at 0.01: em={em_at:e}"
    );
    for (h, want_eh_m1, want_em) in [
        (0.009, 0.009_040_621_773_867_814, 4.062_177_386_781_406e-5),
        (-0.009, -0.008_959_621_227_116_337, 4.037_877_288_366_216e-5),
        (1e-10, 1.000_000_000_05e-10, 5.000_000_000_166_667e-21),
        (0.02, 0.020_201_340_026_755_81, 2.013_400_267_558_101_8e-4),
        (-0.02, -0.019_801_326_693_244_7, 1.986_733_067_553_022_2e-4),
    ] {
        let (eh_m1, em) = expm1_and_minus(h);
        assert!(
            (eh_m1 - want_eh_m1).abs() <= 1e-15 * want_eh_m1.abs(),
            "h={h}: eh_m1={eh_m1:e} want={want_eh_m1:e}"
        );
        assert!(
            (em - want_em).abs() <= 1e-13 * want_em.abs(),
            "h={h}: em={em:e} want={want_em:e}"
        );
    }
    // Extreme underflow / non-finite `lmax` bins cleanly return `None`.
    assert!(gamma_positive_bin_gl(1e6, 1e307, 1.5e307).is_none());
    assert!(gamma_positive_bin_gl(1e6, 1e-320, 2e-320).is_none());
}
