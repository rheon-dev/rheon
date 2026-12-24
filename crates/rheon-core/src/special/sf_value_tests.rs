//! The Student-t, F and trigamma-difference values the tests of the tails'
//! exact cases do not reach, against mpmath at fifty digits.

use super::*;

/// `got` within `tol` of `want`, relative to it.
fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= tol * want.abs(),
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// `ψ₁(x) − ψ₁(x + ½)`, whose two terms agree to every digit but the last
/// few at large `x`, to the last bits of the difference: each term of the
/// asymptotic series counts at `x` just past the shift to 20.
#[test]
fn the_trigamma_half_difference_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (1e-3, 999_996.724_511_215_7),
        (0.5, 3.289_868_133_696_453),
        (1.0, 0.710_131_866_303_547_1),
        (3.0, 0.064_576_310_747_991_57),
        (19.5, 0.001_348_618_278_452_810_5),
        (20.0, 0.001_281_230_505_242_127),
        (20.5, 0.001_218_769_494_757_872_9),
        (25.5, 0.000_784_006_392_337_344_9),
        (100.0, 5.024_999_375_046_869e-5),
        (1e6, 5.000_002_5e-13),
    ];
    for &(x, want) in ROWS {
        near(trigamma_half_diff(x), want, 2.0 * f64::EPSILON, x);
    }
    for x in [0.0, -0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(trigamma_half_diff(x).is_nan(), "{x}");
    }
}

/// `P(T_df > t)` on each of its forms: the beta function's tail, the
/// Cornish–Fisher expansion from `df = 5·10⁵` up at `|t| ≤ 10`, each term of
/// which counts at some `t`, and the log form where `t²` overflows. Each row
/// is held to the form's own accuracy, measured against these numbers: the
/// last bits in most; `2·10⁻¹¹` at `t = 10`, `df = 5·10⁵`, where the three
/// terms of the expansion leave the next one out; and `9·10⁻¹²` where the
/// beta function's tail is read at a shape of a quarter of a million.
#[test]
fn the_student_tail_is_mpmaths_on_each_form() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (0.3, 3.0, 0.391_881_646_019_959_5, 1e-15),
        (2.5, 3.0, 0.043_853_323_504_032_77, 1e-15),
        (-2.5, 3.0, 0.956_146_676_495_967_2, 1e-15),
        (0.7, 1.5, 0.288_219_120_441_343_35, 1e-15),
        (4.0, 7.5, 0.002_253_055_175_092_588_8, 1e-15),
        (-4.0, 7.5, 0.997_746_944_824_907_4, 1e-15),
        (1.0, 30.0, 0.162_654_307_713_014_95, 3e-15),
        (12.0, 30.0, 2.790_092_707_599_628e-13, 5e-15),
        (0.5, 2e5, 0.308_537_813_776_810_7, 2e-15),
        (10.0, 5e5, 7.658_804_812_373_115e-24, 4e-11),
        (3.0, 5e5, 0.001_349_964_510_227_131, 4e-15),
        (1.0, 5e5, 0.158_655_495_902_060_57, 2e-15),
        (10.0, 1e6, 7.639_305_384_089_125e-24, 3e-12),
        (-10.0, 5e5, 1.0, 1e-16),
        (3.0, 1e7, 0.001_349_901_355_518_580_6, 4e-15),
        (0.01, 1e7, 0.496_010_643_785_108_95, 1e-15),
        (11.0, 1e6, 1.917_780_880_197_422_8e-28, 3e-12),
        (2.0, 499_999.0, 0.022_750_401_903_808_14, 2e-11),
        (20.0, 6e5, 2.944_349_091_145_478e-89, 2e-12),
        // Next to 0, where each term of the expansion is proportional to `t`.
        (1e-12, 5e5, 0.499_999_999_999_601_04, 1e-15),
        (40.0, 0.05, 0.373_009_914_849_779_24, 2e-15),
        (1e200, 0.01, 0.004_852_632_857_558_7, 3e-15),
        (1e160, 1.0, 3.183_098_861_837_906_7e-161, 4e-14),
        (1e200, 0.5, 3.207_009_754_142_229e-101, 3e-14),
    ];
    for &(t, df, want, tol) in ROWS {
        near(student_t_sf(t, df), want, tol, (t, df));
    }
    for (t, df) in [(f64::NAN, 3.0), (1.0, f64::NAN), (1.0, 0.0), (1.0, -1.0)] {
        assert!(student_t_sf(t, df).is_nan(), "{t} {df}");
    }
    assert_eq!(student_t_sf(f64::INFINITY, 3.0), 0.0);
    assert_eq!(student_t_sf(f64::NEG_INFINITY, 3.0), 1.0);
    assert_eq!(student_t_sf(0.0, 3.0), 0.5);
    // An infinite df is the normal tail.
    near(
        student_t_sf(1.0, f64::INFINITY),
        0.158_655_253_931_457_05,
        1e-15,
        "inf",
    );
}

/// `ln P(T_df > t)` past the doubles' range, where `t²` overflows or the
/// tail underflows, and as `ln` of the tail within it.
#[test]
fn the_log_of_a_far_student_tail_is_mpmaths() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (100.0, 1000.0, -1_203.273_147_257_507_8, 4e-15),
        (50.0, 1e4, -1_120.437_570_855_082_4, 2e-14),
        (1e200, 5.0, -2_300.334_836_758_232, 2e-15),
        (1e160, 3.0, -1_105.143_121_198_097_3, 1e-15),
        (1e150, 30.0, -10_313.242_826_764_483, 1e-15),
        (40.0, 1e7, -804.544_368_870_876_3, 1e-11),
        (1e80, 100.0, -18_193.646_258_237_5, 2e-15),
        (30.0, 1e3, -324.927_507_901_071_2, 2e-15),
        (5.0, 4.0, -5.587_275_735_616_685, 2e-15),
        (60.0, 1e5, -1_773.353_071_467_671_3, 1e-13),
        (1e3, 200.0, -855.308_565_353_256_1, 2e-15),
    ];
    for &(t, df, want, tol) in ROWS {
        near(ln_student_t_sf(t, df), want, tol, (t, df));
    }
    for (t, df) in [
        (f64::NAN, 3.0),
        (1.0, f64::NAN),
        (1.0, 0.0),
        (-1.0, 3.0),
        (f64::INFINITY, f64::NAN),
    ] {
        assert!(ln_student_t_sf(t, df).is_nan(), "{t} {df}");
    }
    // Where the tail is a normal number it is the log of the tail, to the
    // bit, on each of the tail's forms.
    for (t, df) in [(10.0, 5e5), (5.0, 4.0), (3.0, 1e4), (12.0, 30.0)] {
        assert_eq!(
            ln_student_t_sf(t, df),
            libm::log(student_t_sf(t, df)),
            "{t} {df}"
        );
    }
    assert_eq!(ln_student_t_sf(f64::INFINITY, 3.0), f64::NEG_INFINITY);
    assert_eq!(ln_student_t_sf(0.0, 3.0), libm::log(0.5));
    // With an infinite df, the normal tail, which underflows to −∞.
    assert_eq!(ln_student_t_sf(40.0, f64::INFINITY), f64::NEG_INFINITY);
}

/// `P(F > f)` on both sides of `x = d₁f/(d₁f + d₂) = ½`, where it is read as
/// the complement or through `1 − x`, and its ends and domain.
#[test]
fn the_f_tail_is_mpmaths() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (0.5, 3.0, 10.0, 0.690_622_245_533_557_4),
        (2.5, 3.0, 10.0, 0.119_039_562_658_278_16),
        (8.0, 5.0, 2.0, 0.114_829_865_806_319_11),
        (1.2, 40.0, 60.0, 0.257_495_641_559_025_77),
        (60.0, 2.0, 50.0, 5.164_485_637_024_869_6e-14),
        (1e3, 1.0, 1.0, 0.020_124_978_303_644_132),
        (1e-3, 7.0, 4.0, 0.999_999_998_998_623_4),
        (30.0, 100.0, 3.0, 0.008_216_352_463_855_381),
        // `d₁` under ½, where `x` is read on its own side.
        (1.0, 0.1, 5.0, 0.126_607_570_720_671_64),
        // `x = 2·10⁻²⁰`: `1 − x` is 1, and only the form in `x` keeps the
        // mass `I_x` holds there.
        (5e-17, 0.002, 5.0, 0.043_121_408_583_682_97),
    ];
    for &(f, d1, d2, want) in ROWS {
        near(f_sf(f, d1, d2), want, 4e-14, (f, d1, d2));
    }
    assert_eq!(f_sf(0.0, 3.0, 4.0), 1.0);
    assert_eq!(f_sf(-2.0, 3.0, 4.0), 1.0);
    assert_eq!(f_sf(f64::INFINITY, 3.0, 4.0), 0.0);
    for (f, d1, d2) in [
        (f64::NAN, 3.0, 4.0),
        (1.0, 0.0, 4.0),
        (1.0, 3.0, 0.0),
        (1.0, -1.0, 4.0),
        (1.0, 3.0, -1.0),
        (1.0, f64::NAN, 4.0),
        (1.0, 3.0, f64::NAN),
        (0.0, 0.0, 4.0),
    ] {
        assert!(f_sf(f, d1, d2).is_nan(), "{f} {d1} {d2}");
    }
}

/// The upper quantile of Student's t: through the beta inverse on both sides
/// of `q = ¼`, and through the Cornish–Fisher series in `1/df` below `10⁻⁵`,
/// each to mpmath's root of the tail.
#[test]
fn the_student_quantile_is_mpmaths() {
    const ROWS: &[(f64, f64, f64)] = &[
        (0.4, 3.0, 0.276_670_662_332_689_83),
        (0.2, 3.0, 0.978_472_312_363_304_3),
        (0.01, 7.5, 2.943_099_323_406_722),
        (1e-5, 100.0, 4.478_426_902_992_736),
        (0.7, 4.0, -0.568_649_063_049_705_3),
        (0.999, 2.5, -13.822_193_110_865_96),
        (0.3, 1.0, 0.726_542_528_005_360_9),
        (0.26, 30.0, 0.651_003_323_444_263_8),
        (0.24, 30.0, 0.715_224_491_880_717_5),
        (0.6, 9.0, -0.260_955_336_473_910_95),
        (0.025, 2e5, 1.959_975_845_966_768_4),
        (1e-4, 1e7, 3.719_017_864_382_25),
        (0.9, 3e5, -1.281_554_387_500_167_6),
        (1e-6, 100_002.0, 4.753_704_710_782_96),
        // Far enough out that each term of the third-order polynomial of
        // the series in `1/df` counts to some ulps.
        (1e-20, 100_002.0, 9.264_350_136_071_13),
        (0.025, 9e4, 1.959_990_343_457_74),
        (1e-10, 0.7, 36_370_146_906_967.47),
    ];
    for &(q, df, want) in ROWS {
        // At `df = 9·10⁴` the quantile is read through the beta inverse at
        // a shape of 45,000, whose own error is some `4·10⁻¹³`.
        let tol = match df {
            9e4 => 1e-12,
            100_002.0 => 1e-15,
            _ => 2e-14,
        };
        near(student_t_isf(q, df), want, tol, (q, df));
    }
    assert_eq!(student_t_isf(0.0, 3.0), f64::INFINITY);
    assert_eq!(student_t_isf(1.0, 3.0), f64::NEG_INFINITY);
    assert_eq!(student_t_isf(0.5, 3.0), 0.0);
    for (q, df) in [
        (f64::NAN, 3.0),
        (0.5, f64::NAN),
        (0.5, 0.0),
        (0.5, -1.0),
        (-0.1, 3.0),
        (1.1, 3.0),
    ] {
        assert!(student_t_isf(q, df).is_nan(), "{q} {df}");
    }
}

/// At `t = 5`, `df = 5·10⁵`, where the terms the expansion leaves out are
/// under `10⁻¹⁶` of the tail, mpmath's tail to a few units in the last
/// place: the small terms of the third one, `t·(…)/df³`, count here to some
/// ulps each.
#[test]
fn the_expansion_counts_its_third_term() {
    near(
        student_t_sf(5.0, 5e5),
        2.867_482_217_725_495_3e-7,
        2e-15,
        5.0,
    );
}

/// At `q = ¼` the quantile comes from the beta inverse in `1 − 2q`, which is
/// exact there to the last bits where the form in `2q`, used below `¼`, is
/// some hundred units off at `df = 1000`.
#[test]
fn the_student_quantile_at_a_quarter_is_mpmaths() {
    for (df, want) in [
        (100.0, 0.676_951_043_011_471_5),
        (1000.0, 0.674_735_164_607_009_4),
    ] {
        near(student_t_isf(0.25, df), want, 2e-15, df);
        near(student_t_isf(0.75, df), -want, 2e-15, df);
    }
}

/// The Lanczos `ln Γ` `bocpd` reads, to its stated 10⁻¹³ (of 1 where the
/// value is smaller), on both sides of the reflection at ½.
#[test]
fn the_lanczos_log_gamma_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (0.25, 1.288_022_524_698_077_4),
        (0.4, 0.796_677_817_701_783_7),
        (0.5, 0.572_364_942_924_700_1),
        (1.0, 0.0),
        (2.0, 0.0),
        (3.5, 1.200_973_602_347_074_3),
        (10.0, 12.801_827_480_081_469),
        (100.25, 360.284_559_637_764_23),
        (1e4, 82_099.717_496_442_38),
    ];
    for &(x, want) in ROWS {
        let got = ln_gamma_lanczos(x);
        assert!(
            (got - want).abs() <= 1e-13 * want.abs().max(1.0),
            "{x}: {got:.17e} vs {want:.17e}"
        );
    }
}
