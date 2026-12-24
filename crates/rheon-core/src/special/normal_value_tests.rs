//! The normal CDF and its two inverses, and the scaled Bessel pair on each of
//! its three forms, against mpmath at sixty digits.

use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= tol * want.abs(),
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// `Φ⁻¹` on Acklam's two tails, its centre and both sides of the switch at
/// `p = 0.02425`: [`norm_ppf`] to its `1.2·10⁻⁹` and [`ndtri`] to the last
/// bits.
#[test]
fn the_normal_quantile_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (1e-300, -37.047_096_299_361_2),
        (1e-50, -14.933_337_534_788_489),
        (1e-10, -6.361_340_902_404_057),
        (0.001, -3.090_232_306_167_813_6),
        (0.0242, -1.973_839_463_313_199_3),
        (0.02425, -1.972_961_051_311_885),
        (0.0243, -1.972_084_159_029_288_6),
        (0.1, -1.281_551_565_544_600_4),
        (0.3, -0.524_400_512_708_040_8),
        (0.45, -0.125_661_346_855_074_02),
        (0.7, 0.524_400_512_708_040_7),
        (0.975_74, 1.972_785_551_467_861_4),
        (0.975_75, 1.972_961_051_311_885),
        (0.976, 1.977_368_428_181_946_4),
        (0.999, 3.090_232_306_167_813),
        (0.999_999_999_9, 6.361_340_889_697_422),
    ];
    for &(p, want) in ROWS {
        near(norm_ppf(p), want, 1.2e-9, p);
        near(ndtri(p), want, 4.0 * EPS, p);
    }
    // At the switch itself the centre serves (Acklam's `p_low ≤ p`), and
    // its bits are the same on every platform: its rational in `q = p − ½`,
    // evaluated outside this crate.
    assert_eq!(
        norm_ppf(0.02425).to_bits(),
        (-1.972_961_049_084_871_2_f64).to_bits()
    );
    for p in [0.0, 1.0, -0.1, 1.1, f64::NAN] {
        assert!(norm_ppf(p).is_nan(), "{p}");
    }
    assert_eq!(ndtri(0.0), f64::NEG_INFINITY);
    assert_eq!(ndtri(1.0), f64::INFINITY);
    assert!(ndtri(-0.1).is_nan() && ndtri(1.1).is_nan() && ndtri(f64::NAN).is_nan());
}

#[test]
fn the_normal_cdf_is_mpmaths() {
    const ROWS: &[(f64, f64)] = &[
        (-37.0, 5.725_571_222_524_577e-300),
        (-10.0, 7.619_853_024_160_525e-24),
        (-1.5, 0.066_807_201_268_858_07),
        (-0.3, 0.382_088_577_811_047_4),
        (0.0, 0.5),
        (0.7, 0.758_036_347_776_927),
        (2.5, 0.993_790_334_674_223_8),
        (8.0, 0.999_999_999_999_999_3),
    ];
    // `z²/2` in the exponent carries its own rounding, `z²` units.
    for &(z, want) in ROWS {
        near(norm_cdf(z), want, (4.0 + z * z) * EPS, z);
    }
}

/// The log of a probability that would underflow, from Laplace's expansion,
/// takes few Newton steps from `√(−2 lp)`.
#[test]
fn the_log_quantile_steps_to_its_root() {
    use gamma::costs;
    for lp in [-709.0, -1000.0, -1e6, -1e300] {
        costs::take_steps();
        let z = ndtri_ln(lp);
        let steps = costs::take_steps();
        assert!(z < -37.0 && steps <= 5, "{lp}: {z}, {steps} steps");
    }
    assert_eq!(ndtri_ln(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert!(ndtri_ln(0.5).is_nan() && ndtri_ln(f64::NAN).is_nan());
    // A NaN is refused at once, not stepped on fifty times to the same NaN.
    costs::take_steps();
    assert!(ndtri_ln(f64::NAN).is_nan());
    assert_eq!(costs::take_steps(), 0);
    assert_eq!(ndtri_ln(0.0), f64::INFINITY);
    near(
        ndtri_ln(-1.0),
        ndtri(libm::exp(-1.0)),
        0.0,
        "within the range",
    );
}

/// `(K₀ eˣ, K₁ eˣ)` by Temme's series below 2, by Steed's fraction from 2
/// and by Hankel's expansion from `10⁸`, each side of each switch.
#[test]
fn the_scaled_bessel_pair_is_mpmaths_on_each_form() {
    const ROWS: &[(f64, f64, f64)] = &[
        (1e-300, 690.891_459_413_872_1, 9.999_999_999_999_999e299),
        (1e-30, 69.193_484_305_479_79, 9.999_999_999_999_999e29),
        (1e-3, 7.030_716_002_378_251, 1_000.996_734_559_068_4),
        (0.1, 2.682_326_102_262_894_4, 10.890_182_683_049_696),
        (0.9, 1.197_163_380_251_850_9, 1.762_388_219_605_919_7),
        (1.0, 1.144_463_079_806_895, 1.636_153_486_263_258_3),
        (1.5, 0.958_210_053_294_896_5, 1.243_165_873_552_553),
        (
            1.999_999_99,
            0.841_568_216_989_857_7,
            1.033_476_850_316_986_4,
        ),
        (2.0, 0.841_568_215_070_771_4, 1.033_476_847_068_688_6),
        (2.000_001, 0.841_568_023_162_205_8, 1.033_476_522_239_041),
        (5.0, 0.547_807_564_313_519, 0.600_273_858_788_312_6),
        (20.0, 0.278_544_876_657_182_25, 0.285_425_496_940_726_44),
        (100.0, 0.125_175_621_659_126_57, 0.125_799_950_479_578_54),
        (1e4, 0.012_532_984_717_699_286, 0.012_533_611_351_270_506),
        (1e7, 3.963_327_248_064_422_4e-4, 3.963_327_446_230_78e-4),
        (
            99_999_000.0,
            1.253_320_402_366_520_4e-4,
            1.253_320_408_633_185e-4,
        ),
        (1e8, 1.253_314_135_748_857_5e-4, 1.253_314_142_015_428e-4),
        (3e8, 7.236_012_542_567_671e-5, 7.236_012_554_627_693e-5),
        (1e15, 3.963_327_297_606_01e-8, 3.963_327_297_606_012e-8),
    ];
    for &(x, k0, k1) in ROWS {
        // Hankel's expansion is good to a unit in the last place, where the
        // `1/x²` term of its sum counts to a few at the switch.
        let units = if x >= 1e8 { 2.0 } else { 8.0 };
        let (g0, g1) = bessel_k01e(x);
        near(g0, k0, units * EPS, ("K0", x));
        near(g1, k1, units * EPS, ("K1", x));
    }
    for x in [0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
        let (k0, k1) = bessel_k01e(x);
        assert!(k0.is_nan() && k1.is_nan(), "{x}: {k0} {k1}");
    }
    assert_eq!(bessel_k01e(f64::INFINITY), (0.0, 0.0));
}
