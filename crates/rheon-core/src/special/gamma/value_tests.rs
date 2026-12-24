//! `ln Γ`, `ψ`, `ψ′`, the incomplete gamma functions, their logs and their
//! inverses on each form and at each end of their domains, against mpmath at
//! 60 digits or more; and the inverses' step counts, which their starting
//! guesses set.

use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        got == want || (got - want).abs() <= tol * want.abs(),
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// As [`near`], with the tolerance in units in the last place of the value,
/// or of 1 where the value is smaller.
fn near_one(got: f64, want: f64, units: f64, at: impl std::fmt::Debug) {
    assert!(
        got == want || (got - want).abs() <= units * EPS * want.abs().max(1.0),
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// `(x, ln Γ, ψ, ψ′)` on both sides of the shift to 20.
#[test]
fn the_log_gamma_and_its_derivatives_are_mpmaths() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (1e-10, 23.025_850_929_882_736, -10_000_000_000.577_215, 1e20),
        (
            0.1,
            2.252_712_651_734_206,
            -10.423_754_940_411_076,
            101.433_299_150_792_75,
        ),
        (
            0.5,
            0.572_364_942_924_700_1,
            -1.963_510_026_021_423_5,
            4.934_802_200_544_679,
        ),
        (
            1.5,
            -0.120_782_237_635_245_22,
            0.036_489_973_978_576_52,
            0.934_802_200_544_679_3,
        ),
        (
            3.0,
            0.693_147_180_559_945_3,
            0.922_784_335_098_467_1,
            0.394_934_066_848_226_46,
        ),
        (
            5.5,
            3.957_813_967_618_716_5,
            1.611_093_148_581_751_2,
            0.199_342_386_989_627_67,
        ),
        (
            19.5,
            37.861_086_508_961_094,
            2.944_554_343_425_595,
            0.052_619_441_213_655_93,
        ),
        (
            20.0,
            39.339_884_187_199_495,
            2.970_523_992_242_149,
            0.051_270_822_935_203_12,
        ),
        (
            20.5,
            40.831_500_974_530_8,
            2.995_836_394_707_646_7,
            0.049_989_592_429_960_99,
        ),
        (
            100.0,
            359.134_205_369_575_4,
            4.600_161_852_738_087,
            0.010_050_166_663_333_571,
        ),
        (
            1e5,
            1_051_287.708_973_656_9,
            11.512_920_464_961_896,
            1.000_005_000_016_666_7e-5,
        ),
        (
            1e300,
            6.897_755_278_982_137e302,
            690.775_527_898_213_7,
            1e-300,
        ),
    ];
    for &(x, lg, psi, tri) in ROWS {
        // Below 20 the recurrence's sum of logs carries its rounding, up to
        // 40 units of 1 at x = 1.5.
        near_one(ln_gamma(x), lg, if x < 20.0 { 64.0 } else { 4.0 }, x);
        near(digamma(x), psi, if x == 1.5 { 100.0 } else { 4.0 } * EPS, x);
        near(trigamma(x), tri, 4.0 * EPS, x);
    }
    near(ln_gamma(1e-300), 690.775_527_898_213_7, 4.0 * EPS, "tiny");
    near(digamma(1e-300), -1e300, 4.0 * EPS, "tiny");
    for f in [ln_gamma as fn(f64) -> f64, digamma, trigamma] {
        for x in [0.0, -1.0, -0.5, f64::NAN] {
            assert!(f(x).is_nan(), "{x}");
        }
    }
    assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
}

/// The Taylor series of `ln Γ(1 + a)` on `[0, 1]` keeps the digits where the
/// function is small, and outside it `ln Γ` is read.
#[test]
fn the_log_gamma_of_one_plus_is_mpmaths() {
    const ROWS: &[(f64, f64, f64)] = &[
        (0.0, 0.0, 0.0),
        (1e-10, -5.772_156_648_192_861_6e-11, 4.0),
        (0.001, -0.000_576_393_598_283_369_6, 4.0),
        (0.25, -0.098_271_836_421_813_16, 4.0),
        (0.5, -0.120_782_237_635_245_22, 4.0),
        (0.75, -0.084_401_121_020_485_55, 4.0),
        (0.999, -0.000_422_461_800_692_154_13, 200.0),
        (1.0, 0.0, 0.0),
        (1.5, 0.284_682_870_472_919_2, 200.0),
        (-0.5, 0.572_364_942_924_700_1, 8.0),
    ];
    for &(a, want, units) in ROWS {
        near(ln_gamma_1p(a), want, units * EPS, a);
    }
}

/// `ln(xᵃ e⁻ˣ/Γ(a))` on each of its forms: `a < 1`, below 20, and from 20 up
/// on both sides of `|x/a − 1| = ½`.
#[test]
fn the_log_prefix_is_mpmaths_on_each_form() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (0.3, 0.7, -1.902_800_477_999_695_2, 4.0),
        (1.0, 3.0, -1.901_387_711_331_890_2, 4.0),
        (7.5, 2.0, -4.335_760_382_559_143, 4.0),
        (19.999, 25.0, 0.037_383_932_696_045_09, 64.0),
        (20.0, 20.5, 0.568_613_535_687_755_9, 4.0),
        (20.0, 29.999, -1.315_603_231_734_410_8, 4.0),
        (20.0, 30.0, -1.315_936_553_956_386_5, 4.0),
        (20.0, 31.0, -1.660_140_097_496_569_2, 4.0),
        (50.0, 1.0, -145.565_743_946_344_9, 4.0),
        (1000.0, 900.0, -2.825_659_884_870_461, 8.0),
        (1e6, 3e6, -901_381.722_515_227_9, 4.0),
        (25.0, 1e-3, -227.479_611_372_665_74, 4.0),
    ];
    for &(a, x, want, units) in ROWS {
        near_one(ln_prefix(a, x), want, units, (a, x));
    }
}

#[test]
fn log_one_plus_t_less_t_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (-0.9, -1.402_585_092_994_046),
        (-0.5, -0.193_147_180_559_945_31),
        (-0.499, -0.192_149_177_897_272_26),
        (-0.3, -0.056_674_943_938_732_375),
        (-1e-8, -5.000_000_033_333_334e-17),
        (0.0, 0.0),
        (1e-8, -4.999_999_966_666_667e-17),
        (0.3, -0.037_635_735_532_508_94),
        (0.499, -0.094_201_780_879_539_34),
        (0.5, -0.094_534_891_891_835_62),
        (3.0, -1.613_705_638_880_109_4),
    ];
    for &(t, want) in ROWS {
        near(log1pmx(t), want, 2.0 * EPS, t);
    }
    assert!(log1pmx(f64::NAN).is_nan());
}

/// `Σ c_k(η) a⁻ᵏ` read back from mpmath's `Q` and `P` at `a = 10⁴`.
#[test]
fn the_expansions_sum_is_mpmaths() {
    for (eta, want) in [
        (0.2, -0.317_249_735_122_449_6),
        (-0.2, -0.350_601_332_031_929_9),
        (0.05, -0.329_203_758_735_597_26),
    ] {
        near(temme_eval(1e4, eta), want, 4.0 * EPS, eta);
    }
}

/// The logs of the two tails where the tails themselves leave the doubles,
/// and on both sides of `a = 1`.
#[test]
fn the_logs_of_the_incomplete_gamma_tails_are_mpmaths() {
    const LOWER: &[(f64, f64, f64, f64)] = &[
        (0.5, 1e-5, -5.635_683_828_178_758, 4.0),
        (0.999, 0.5, -0.931_508_437_937_327_3, 4.0),
        (1.0, 0.5, -0.932_752_129_567_188_6, 4.0),
        (3.0, 1e-200, -1_383.342_815_265_655_4, 4.0),
        (100.0, 0.01, -824.266_295_139_666, 4.0),
        (500.0, 100.0, -408.522_844_391_304_26, 4.0),
        (2000.0, 1000.0, -390.321_641_891_102_73, 4.0),
        (5.0, 5.9, -0.354_769_313_323_262_84, 24.0),
    ];
    for &(a, x, want, units) in LOWER {
        near_one(ln_gamma_p(a, x), want, units, (a, x));
    }
    const UPPER: &[(f64, f64, f64, f64)] = &[
        (0.5, 1000.0, -1_004.026_741_958_951_9, 4.0),
        (1.0, 800.0, -800.0, 4.0),
        (2.0, 900.0, -893.196_494_742_391_7, 4.0),
        (100.0, 2000.0, -1_606.594_122_122_188_8, 4.0),
        (5.0, 6.0, -1.255_067_871_636_75, 24.0),
        (500.0, 2500.0, -1_200.694_371_730_472_5, 4.0),
    ];
    for &(a, x, want, units) in UPPER {
        near_one(ln_gamma_q(a, x), want, units, (a, x));
    }
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (a, x) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (inf, 1.0),
        (nan, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, inf),
        (1.0, nan),
    ] {
        assert!(ln_gamma_p(a, x).is_nan(), "p {a} {x}");
        assert!(ln_gamma_q(a, x).is_nan(), "q {a} {x}");
    }
    // Past the series' cap: no value rather than a partial one.
    assert!(ln_gamma_p(1e12, 1e12).is_nan());
    // And past the fraction's, far below `x = a`, where the product so far
    // is finite and above 0.
    assert!(ln_gamma_q(0.5, 1e-12).is_nan());
    // A denominator of the fraction that is exactly 0 at `a = 7/4`,
    // `x = 1/4`: floored, and the fraction goes on to the value.
    near(
        ln_gamma_q(1.75, 0.25),
        -0.048_102_578_382_687_29,
        1e-13,
        "a zero denominator",
    );
    // A partial numerator that cancels `c` to exactly 0, at `a = 123/16`,
    // `x = 47/16`: floored the same way.
    near(
        ln_gamma_q(7.6875, 2.9375),
        -0.015_040_226_186_033_314,
        1e-12,
        "a zero numerator",
    );
    // Thousands of terms: the series runs until a term is under half a unit
    // of the sum, and the terms it leaves off stay under 4·10⁻¹⁴ of the log
    // (a 40-digit sum of the same series).
    near(
        ln_gamma_p(1e6, 1e6),
        -0.692_881_254_399_695_9,
        4e-14,
        "a = x = 1e6",
    );
}

/// `(P, Q)` by the small-`x` series, the lower series, the fraction and, past
/// their cap, Temme's expansion.
#[test]
fn the_incomplete_gamma_pair_is_mpmaths() {
    // Thousands of terms of the lower series at `x = a = 10⁶`: it runs until
    // a term is under half a unit of the sum, and what it leaves off stays
    // under 3·10⁻¹⁴ of `P`.
    near(
        gamma_pq(1e6, 1e6).0,
        0.500_132_980_760_872_6,
        3e-14,
        "a = x = 1e6",
    );
    const ROWS: &[(f64, f64, f64, f64, f64)] = &[
        (
            0.5,
            0.3,
            0.561_421_973_919_000_2,
            0.438_578_026_080_999_9,
            4.0,
        ),
        (
            0.5,
            1.49,
            0.915_700_727_596_740_7,
            0.084_299_272_403_259_34,
            6.0,
        ),
        (
            0.5,
            1.5,
            0.916_735_483_336_449_6,
            0.083_264_516_663_550_4,
            6.0,
        ),
        (
            0.999,
            1.499,
            0.776_966_045_138_353_2,
            0.223_033_954_861_646_82,
            4.0,
        ),
        (
            1.0,
            1.0,
            0.632_120_558_828_557_7,
            0.367_879_441_171_442_33,
            4.0,
        ),
        (
            2.5,
            1.0,
            0.150_854_963_915_390_36,
            0.849_145_036_084_609_7,
            4.0,
        ),
        (
            2.5,
            3.4,
            0.764_055_462_305_478_6,
            0.235_944_537_694_521_4,
            24.0,
        ),
        (
            2.5,
            3.6,
            0.793_814_080_290_444_1,
            0.206_185_919_709_555_88,
            8.0,
        ),
        (
            10.0,
            4.0,
            0.008_132_242_796_933_864,
            0.991_867_757_203_066_2,
            4.0,
        ),
        (
            10.0,
            25.0,
            0.999_778_523_361_751_2,
            0.000_221_476_638_248_783_57,
            4.0,
        ),
        (
            30.0,
            28.0,
            0.377_389_694_314_397_6,
            0.622_610_305_685_602_4,
            4.0,
        ),
        (
            100.0,
            150.0,
            0.999_994_075_459_664_6,
            5.924_540_335_483_916e-6,
            4.0,
        ),
        (
            1e-5,
            0.5,
            0.999_994_402_234_714_6,
            5.597_765_285_422_66e-6,
            4.0,
        ),
        (
            0.5,
            1e-10,
            1.128_379_167_057_9e-5,
            0.999_988_716_208_329_4,
            6.0,
        ),
        (
            200.0,
            150.0,
            5.709_688_574_208_244_6e-5,
            0.999_942_903_114_257_9,
            4.0,
        ),
        (
            1000.0,
            1001.0,
            0.516_811_452_929_786_3,
            0.483_188_547_070_213_8,
            6.0,
        ),
        (5.0, 1e-3, 8.326_391_864_211_503e-18, 1.0, 4.0),
        (0.3, 40.0, 1.0, 1.055_651_493_979_834_8e-19, 4.0),
        (
            1e9,
            1e9,
            0.500_004_205_220_870_1,
            0.499_995_794_779_129_9,
            4.0,
        ),
        (
            1e10,
            1.000_01e10,
            0.841_344_746_072_575_8,
            0.158_655_253_927_424_28,
            4.0,
        ),
        (
            1e16,
            1e16,
            0.500_000_001_329_807_6,
            0.499_999_998_670_192_4,
            4.0,
        ),
    ];
    for &(a, x, p, q, units) in ROWS {
        near(gammainc(a, x), p, units * EPS, (a, x));
        near(gammaincc(a, x), q, units * EPS, (a, x));
    }
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (a, x, p) in [
        (0.0, 1.0, 1.0),
        (2.0, 0.0, 0.0),
        (2.0, inf, 1.0),
        (inf, 1.0, 0.0),
        (1e-310, 1.0, 1.0),
    ] {
        assert_eq!(gamma_pq(a, x), (p, 1.0 - p), "{a} {x}");
    }
    for (a, x) in [
        (nan, 1.0),
        (1.0, nan),
        (-1.0, 1.0),
        (1.0, -1.0),
        (0.0, 0.0),
        (inf, inf),
        // A NaN beside an end of the other argument is still a NaN.
        (nan, 0.0),
        (nan, inf),
    ] {
        let (p, q) = gamma_pq(a, x);
        assert!(p.is_nan() && q.is_nan(), "{a} {x}: {p} {q}");
    }
    // The expansion alone: outside `|η| ≤ 0.3`, and at a shape too small for
    // its four terms in `1/a`.
    for (a, x) in [(1e10, 2e10), (10.0, 10.0)] {
        let (p, q) = temme_pq(a, x);
        assert!(p.is_nan() && q.is_nan(), "{a} {x}: {p} {q}");
    }
}

/// `(a, p, x, units, steps)`: the lower quantile to the given units in no
/// more steps than its start takes today, and the upper one at `1 − p`.
#[test]
fn the_gamma_quantiles_are_mpmaths_in_few_steps() {
    const ROWS: &[(f64, f64, f64, f64, u32)] = &[
        (0.3, 0.5, 0.073_131_135_866_951_9, 4.0, 4),
        (0.3, 0.99, 2.639_409_157_070_533, 8.0, 6),
        (0.99, 0.3, 0.350_068_563_692_400_64, 4.0, 4),
        (1.0, 0.5, 0.693_147_180_559_945_3, 4.0, 4),
        (1.5, 0.05, 0.175_923_158_874_635_7, 10.0, 5),
        (2.0, 0.999_5, 9.998_677_497_623_925, 4.0, 4),
        (2.0, 0.998_9, 9.127_721_462_470_685, 4.0, 4),
        (3.0, 0.2, 1.535_044_202_644_643_6, 4.0, 3),
        (5.0, 0.999_999, 23.431_523_423_357_84, 4.0, 4),
        (10.0, 0.5, 9.668_714_614_714_132, 4.0, 3),
        (20.0, 0.97, 29.213_921_794_083_728, 4.0, 3),
        (100.0, 0.001, 71.921_397_495_000_4, 4.0, 4),
        (100.0, 0.95, 116.997_134_446_162_46, 4.0, 3),
        (1e4, 0.3, 9_947.319_262_019_584, 4.0, 3),
        (0.05, 0.7, 0.000_466_563_684_895_258_37, 4.0, 6),
        (50.0, 0.09, 40.812_543_062_899_735, 4.0, 4),
        (50.0, 0.91, 59.718_892_716_495_85, 4.0, 4),
    ];
    for &(a, p, x, units, steps) in ROWS {
        for upper in [false, true] {
            costs::take_steps();
            let got = if upper {
                gamma_q_inv(a, 1.0 - p)
            } else {
                gamma_p_inv(a, p)
            };
            let taken = costs::take_steps();
            near(got, x, units * EPS, (a, p, upper));
            assert!(taken <= steps, "{a} {p} {upper}: {taken} steps");
        }
    }
    // Far down the lower tail.
    const LOWER: &[(f64, f64, f64, f64, u32)] = &[
        (0.3, 0.001, 6.972_699_096_783_344e-11, 32.0, 7),
        (1.0, 1e-12, 1.000_000_000_000_5e-12, 4.0, 6),
        (5.0, 1e-12, 0.010_389_344_852_501_8, 4.0, 4),
        (2.0, 1e-300, 1.414_213_562_373_095_2e-150, 150.0, 2),
        (30.0, 1e-30, 1.254_143_451_091_675_6, 4.0, 6),
        (0.01, 0.001, 5.660_738_147_061_974e-301, 130.0, 7),
        // A level of exactly 0.1, where the Halley step is still the one
        // taken, and two where a step lands on the bracket's end and is
        // bisected.
        (2.0, 0.1, 0.531_811_608_389_612_1, 4.0, 3),
        (0.1, 0.9, 0.266_154_553_738_837_84, 4.0, 8),
        (0.7, 0.9, 1.757_128_510_704_42, 4.0, 7),
    ];
    for &(a, p, x, units, steps) in LOWER {
        costs::take_steps();
        let got = gamma_p_inv(a, p);
        let taken = costs::take_steps();
        near(got, x, units * EPS, (a, p));
        assert!(taken <= steps, "{a} {p}: {taken} steps");
    }
    // Far up the upper tail, on both sides of `q = 10⁻³`.
    const UPPER: &[(f64, f64, f64, u32)] = &[
        (2.0, 1e-10, 26.333_981_605_530_87, 3),
        (10.0, 1e-300, 737.414_312_455_694_4, 3),
        (10.0, 5e-4, 23.749_225_942_735_83, 5),
        (3.0, 2e-3, 10.395_583_858_615_376, 4),
        (1.01, 1e-4, 9.239_250_381_257_179, 3),
        (100.0, 1e-50, 330.655_759_043_654_77, 4),
        (0.5, 1e-10, 20.910_728_182_380_648, 4),
        (1.0, 1e-200, 460.517_018_598_809_16, 2),
        (50.0, 0.999_999, 23.250_665_357_970_863, 4),
        (5.0, 0.999_999_999_9, 0.026_165_533_250_837_182, 4),
        (2.0, 0.5, 1.678_346_990_016_660_5, 3),
        // An upper level of exactly 0.1: the Halley step's.
        (2.0, 0.1, 3.889_720_169_867_429, 3),
    ];
    for &(a, q, x, steps) in UPPER {
        costs::take_steps();
        let got = gamma_q_inv(a, q);
        let taken = costs::take_steps();
        near(got, x, 4.0 * EPS, (a, q));
        assert!(taken <= steps, "{a} {q}: {taken} steps");
    }
}

#[test]
fn the_ends_of_the_gamma_quantiles_and_their_domain() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    assert_eq!(gamma_p_inv(2.0, 0.0), 0.0);
    assert_eq!(gamma_p_inv(2.0, 1.0), inf);
    assert_eq!(gamma_q_inv(2.0, 0.0), inf);
    assert_eq!(gamma_q_inv(2.0, 1.0), 0.0);
    // The power law of the start underflows: the root is below the doubles.
    assert_eq!(gamma_p_inv(1e-3, 1e-10), 0.0);
    for (a, p) in [
        (nan, 0.5),
        (2.0, nan),
        (2.0, -0.1),
        (2.0, 1.1),
        (0.0, 0.5),
        (-1.0, 0.5),
        (inf, 0.5),
        // A NaN shape at an end of the levels is still a NaN.
        (nan, 0.0),
        (nan, 1.0),
    ] {
        assert!(gamma_p_inv(a, p).is_nan(), "{a} {p}");
        assert!(gamma_q_inv(a, p).is_nan(), "{a} {p}");
    }
}

/// A step inside the bracket: doubling or halving at an open end, the
/// geometric mean while the ends are more than a factor of 2 apart, however
/// large or small, else the midpoint.
#[test]
fn the_bisection_takes_a_point_inside_the_bracket() {
    assert_eq!(bisect(1.0, f64::INFINITY, 3.0), 6.0);
    assert_eq!(bisect(0.0, 10.0, 3.0), 1.5);
    assert_eq!(bisect(4.0, 16.0, 5.0), 8.0);
    assert_eq!(bisect(1.0, 2.0, 1.5), 1.5);
    assert_eq!(bisect(2.0, 3.0, 2.5), 2.5);
    near(bisect(1.0, 3.0, 2.0), 3.0f64.sqrt(), EPS, "past twice");
    near(bisect(1e200, 1e300, 1e250), 1e250, 4.0 * EPS, "overflow");
    near(
        bisect(1e-300, 1e-200, 1e-250),
        1e-250,
        4.0 * EPS,
        "underflow",
    );
}
