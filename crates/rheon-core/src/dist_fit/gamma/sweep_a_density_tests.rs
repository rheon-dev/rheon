//! The gamma family's density, distribution function, quantile, expected
//! shortfall, lattice probability and the two pieces of a lattice bin: the
//! left bin's series and the quadrature in `ln z`. Reference values are
//! mpmath's at 60 digits, rounded to the nearest double: `gammainc` for the
//! distribution function (regularized), `findroot` for the quantile, `quad` in
//! `u = ln z` for the bin moments and `diff` for the series' derivative.

use super::*;

/// `|got − want|` within `tol` of `want`'s size, or of 1 where `want` is under
/// it.
fn close(what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{what}: {got:?}, not {want:?}"
    );
}

/// `(x, scale, a, ln f, tolerance)`, with `ln f = (a − 1) ln z − z −
/// loggamma(a) − ln scale`: both sides of `a = 20`, and past it both forms of
/// `z/a − 1 − ln(z/a)`, its series inside 0.1 of the mode. The series ends at
/// `r¹¹/11`, so near `|r| = 0.1` it is `a r¹²/12` from the true value (7.4e-11
/// at `a = 1000`), and the tolerance there is that bound.
const DENSITY: [(f64, f64, f64, f64, f64); 13] = [
    (0.3, 2.0, 0.5, -0.466_952_131_041_704_74, 4e-15),
    (4.0, 1.5, 2.5, -1.885_570_765_730_160_8, 8e-15),
    (10.0, 1.0, 19.9, -5.524_230_323_648_746, 2e-14),
    (21.98, 1.0, 20.0, -2.607_358_156_665_463_3, 2e-12),
    (18.02, 1.0, 20.0, -2.421_721_395_775_848_8, 2e-12),
    (1099.0, 1.0, 1000.0, -9.066_624_759_963_47, 1e-10),
    (901.0, 1.0, 1000.0, -9.518_670_858_451_635, 1e-10),
    (26.25, 1.0, 25.0, -2.610_745_661_209_133_3, 1e-14),
    (1_050_000.0, 1.0, 1e6, -1_217.711_314_627_686_5, 4e-11),
    (420.0, 2.0, 200.0, -4.552_418_393_641_115, 2e-14),
    (30.0, 1.0, 20.0, -4.717_133_935_618_542, 2e-14),
    (100.0, 1.0, 200.0, -41.504_802_814_227_254, 1e-13),
    (0.7, 0.25, 3.0, -0.047_613_985_077_738_16, 4e-15),
];

#[test]
fn the_log_density_is_the_gammas_at_both_shapes_and_forms() {
    for &(x, scale, a, want, tol) in &DENSITY {
        let got = log_density(x, scale, a);
        assert!(
            (got - want).abs() <= tol,
            "ln f({x}; {scale}, {a}): {got:?}, not {want:?}"
        );
    }
}

/// `x`, the scale and the shape must be above 0.
#[test]
fn the_log_density_is_minus_infinity_off_its_support() {
    for (x, scale, a) in [
        (0.0, 1.0, 0.5),
        (0.0, 1.0, 1.0),
        (0.0, 1.0, 2.0),
        (-1.0, 1.0, 2.0),
        (1.0, 0.0, 2.0),
        (1.0, -1.0, 2.0),
        (1.0, 1.0, 0.0),
        (1.0, 1.0, -0.5),
        (f64::NAN, 1.0, 2.0),
    ] {
        assert_eq!(
            log_density(x, scale, a),
            f64::NEG_INFINITY,
            "({x}, {scale}, {a})"
        );
    }
}

#[test]
fn the_distribution_function_scales_x() {
    for (x, scale, a, f, s) in [
        (
            3.0,
            2.0,
            2.5,
            0.300_014_164_121_372_5,
            0.699_985_835_878_627_5,
        ),
        (
            0.5,
            4.0,
            0.7,
            0.244_003_185_873_232_33,
            0.755_996_814_126_767_7,
        ),
    ] {
        let (got_f, got_s) = cdf_sf(x, scale, a);
        close("F", got_f, f, 1e-14);
        close("S", got_s, s, 1e-14);
    }
}

/// The quantile `scale · P⁻¹(a, p)`, to the digits of the small tail at both
/// ends.
#[test]
fn the_quantile_keeps_its_digits_in_both_tails() {
    for (p, scale, a, want) in [
        (1e-20, 2.0, 3.0, 7.829_736_048_647_264e-7),
        (0.3, 2.0, 3.0, 3.827_551_588_254_125),
        (0.5, 1.5, 0.5, 0.341_202_317_339_679_54),
        (0.999_999_999_999, 2.0, 3.0, 68.104_795_298_972_56),
        (0.999_999_999_999_999, 1.0, 0.5, 32.216_019_484_681_77),
    ] {
        let got = ppf_offset(p, scale, a);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "ppf({p}; {scale}, {a}): {got:?}, not {want:?}"
        );
    }
}

/// `E[X | X ≤ q_α] = scale · a · P(a + 1, q_α / scale) / α`, and the mean at
/// `α = 1`.
#[test]
fn the_expected_shortfall_is_the_lower_tail_mean() {
    for (alpha, scale, a, want) in [
        (1e-10, 2.0, 3.0, 0.001_265_362_464_066_11),
        (0.05, 2.0, 3.0, 1.172_975_781_782_352),
        (0.5, 1.5, 0.5, 0.106_988_876_616_389_1),
        (0.75, 1.5, 0.5, 0.276_393_038_237_671_75),
        (0.999_999_999, 2.0, 3.0, 5.999_999_950_505_851),
        (1.0, 2.0, 3.0, 6.0),
        (1.0, 1.5, 0.5, 0.75),
    ] {
        let got = lower_es_offset(alpha, scale, a);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "es({alpha}; {scale}, {a}): {got:?}, not {want:?}"
        );
    }
}

/// `(a, z, ln P(a, z), ∂ ln P / ∂a)`.
const SERIES: [(f64, f64, f64, f64); 6] = [
    (0.5, 0.1, -1.063_402_047_154_528_7, -2.383_393_516_493_252),
    (
        3.0,
        4.0,
        -0.271_944_304_078_727_66,
        -0.233_952_134_420_049_83,
    ),
    (200.0, 0.1, -1_323.848_508_156_203, -7.603_402_852_613_981),
    (
        0.02,
        1.02,
        -0.004_340_540_868_398_743,
        -0.221_883_856_646_995_78,
    ),
    (50.0, 40.0, -2.654_484_790_031_476, -0.281_820_915_564_327_1),
    (3.0, 0.001, -22.515_775_287_423_423, -8.163_935_454_289_232),
];

#[test]
fn the_left_bin_series_is_ln_p_and_its_shape_derivative() {
    for &(a, z, ln_p, d_a) in &SERIES {
        let (got, got_d) = left_bin_series(a, z).expect("series");
        close(&format!("ln P({a}, {z})"), got, ln_p, 1e-14);
        close(&format!("d ln P({a}, {z})"), got_d, d_a, 1e-13);
    }
}

/// A shape or an argument that is not above 0, or a shape so large that
/// `ln Γ(a + 1)` is past `f64`, has no series.
#[test]
fn the_left_bin_series_refuses_what_it_cannot_sum() {
    for (a, z) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, f64::INFINITY),
        (1e306, 1.0),
    ] {
        assert_eq!(left_bin_series(a, z), None, "({a}, {z})");
    }
}

/// `(a, za, zb, ln P, E[z − a], E[a (ln z − ψ(a))])` over `z ∈ [za, zb]`
/// under `Gamma(a, 1)`.
const BINS: [(f64, f64, f64, f64, f64, f64); 6] = [
    (
        2.5,
        1.0,
        1.2,
        -2.853_002_296_844_351_4,
        -1.398_782_473_966_022_4,
        -1.520_291_443_203_587,
    ),
    (
        3.0,
        0.01,
        30.0,
        -1.654_666_766_635_776e-7,
        4.937_617_194_748_946e-7,
        2.908_723_459_160_487e-6,
    ),
    (
        0.3,
        0.001,
        10.0,
        -0.151_108_167_363_696_56,
        0.048_862_896_613_904_83,
        0.329_779_782_070_210_25,
    ),
    (
        20.0,
        4.0,
        60.0,
        -1.083_571_399_871_26e-8,
        1.392_307_539_050_539_8e-7,
        3.210_343_749_922_714e-7,
    ),
    (
        0.02,
        1.02,
        1e5,
        -5.441_925_800_001_775,
        1.684_581_788_814_697_7,
        1.020_161_605_425_761,
    ),
    (
        5.0,
        0.5,
        9.0,
        -0.056_714_020_141_638_656,
        -0.320_516_566_851_054_73,
        -0.241_871_865_025_317_07,
    ),
];

/// A wide bin takes enough panels that 8-point Gauss–Legendre holds it: the
/// widest here is 11.5 in `ln z`.
#[test]
fn a_bin_in_ln_z_has_the_probability_and_score_of_its_mass() {
    for &(a, za, zb, ln_p, g_lns, g_lna) in &BINS {
        let (got_p, got_s, got_a) = gamma_positive_bin_gl(a, za, zb).expect("bin");
        let what = format!("a={a} [{za}, {zb}]");
        close(&format!("ln P, {what}"), got_p, ln_p, 1e-9);
        close(&format!("g_lns, {what}"), got_s, g_lns, 1e-9);
        close(&format!("g_lna, {what}"), got_a, g_lna, 1e-9);
    }
}

#[test]
fn a_bin_with_no_width_or_an_end_at_0_has_no_quadrature() {
    for (za, zb) in [(1.0, 1.0), (2.0, 1.0), (0.0, 1.0), (1.0, f64::INFINITY)] {
        assert_eq!(gamma_positive_bin_gl(2.0, za, zb), None, "[{za}, {zb}]");
    }
}

/// A bin from `floc` whose probability is under `1e-300` takes the series'
/// `ln P`, at any scale; a narrow bin away from it, too thin for the
/// difference of the two distribution functions, takes the quadrature.
#[test]
fn a_lattice_probability_too_small_to_difference_keeps_its_digits() {
    // ln P(200, 0.05), at scale 1 and at scale 2.
    let deep = -1_462.428_193_116_346_4;
    let (_, ll) = lattice_scores(0.0, 0.0, 1.0, 200.0, 0.1);
    close("a = 200, the bin [0, 0.05]", ll, deep, 1e-13);
    let (_, ll) = lattice_scores(0.0, 0.0, 2.0, 200.0, 0.2);
    close("a = 200, scale 2, the bin [0, 0.1]", ll, deep, 1e-13);
    // ln(P(3, 5 + 5e-7) − P(3, 5 − 5e-7)).
    let (_, ll) = lattice_scores(5.0, 0.0, 1.0, 3.0, 1e-6);
    close(
        "a = 3, a bin of 1e-6 at 5",
        ll,
        -16.289_781_914_404_408,
        1e-9,
    );
}

/// A bin wholly at or below `floc` holds no mass.
#[test]
fn a_lattice_bin_below_floc_has_no_probability() {
    for y in [-1.0, -0.25] {
        let (pit, ll) = lattice_scores(y, 0.0, 1.0, 2.0, 0.5);
        assert_eq!((pit, ll), (0.0, f64::NEG_INFINITY), "y={y}");
    }
}
