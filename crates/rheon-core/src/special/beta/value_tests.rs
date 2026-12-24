//! `ln B`, `I_x(a, b)` with its complement and its log, and the quantile, on
//! each branch and at each end of their domains, against mpmath at 50 to 700
//! digits; and the quantile's step count, which its starting guess sets.

use super::super::gamma::costs;
use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= tol * want.abs(),
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// Each form of `ln B`: both shapes from 20 up, one below, both below, and
/// the log gammas where `Γ`'s ratio leaves the doubles. To 4 units of the
/// value, or of 1 where the value is smaller, in either order.
#[test]
fn ln_beta_is_mpmaths_on_each_form() {
    const ROWS: &[(f64, f64, f64)] = &[
        (20.0, 20.0, -27.951_991_886_244_47),
        (25.0, 300.0, -88.783_669_740_855_87),
        (1e6, 3e7, -4_417_687.861_596_623),
        (0.3, 20.0, 0.202_345_346_580_331_38),
        (1.0, 50.0, -3.912_023_005_428_146),
        (1.5, 25.0, -4.963_898_935_407_253),
        (2.0, 1e5, -23.025_860_929_890_456),
        (5.0, 40.0, -15.507_457_058_365_49),
        (19.999, 20.0, -27.951_286_069_884_485),
        (2.5, 1e300, -1_726.654_136_875_061_3),
        (1e-300, 30.0, 690.775_527_898_213_7),
        (0.3, 0.4, 1.631_608_565_988_192_7),
        (1.0, 1.0, 0.0),
        (3.0, 4.0, -4.094_344_562_222_1),
        (10.0, 19.0, -18.692_470_449_067_013),
        (19.0, 19.0, -26.539_722_038_721_32),
        (1e-200, 1e-200, 461.210_165_779_369_1),
        (1e-310, 3.0, 713.801_378_828_154_2),
    ];
    for &(a, b, want) in ROWS {
        for got in [ln_beta(a, b), ln_beta(b, a)] {
            assert!(
                (got - want).abs() <= 4.0 * EPS * want.abs().max(1.0),
                "{a} {b}: {got:.17e} vs {want:.17e}"
            );
        }
    }
    assert_eq!(ln_beta(3.0, f64::INFINITY), f64::NEG_INFINITY);
    assert_eq!(ln_beta(f64::INFINITY, 3.0), f64::NEG_INFINITY);
    for (a, b) in [
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 2.0),
        (2.0, -1.0),
        (f64::INFINITY, f64::NAN),
        (f64::NAN, f64::INFINITY),
    ] {
        assert!(ln_beta(a, b).is_nan(), "{a} {b}");
    }
}

/// `(a, b, x, I, 1 − I, units)`: the side the continued fraction forms, the
/// smaller of the two, to the given units in the last place.
const PAIRS: &[(f64, f64, f64, f64, f64, f64)] = &[
    (2.0, 3.0, 0.3, 0.348_3, 0.651_700_000_000_000_1, 4.0),
    (2.0, 3.0, 0.8, 0.972_8, 0.027_199_999_999_999_985, 4.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 4.0),
    (
        10.0,
        10.0,
        0.45,
        0.328_964_087_578_392_3,
        0.671_035_912_421_607_8,
        4.0,
    ),
    (
        11.0,
        10.0,
        0.55,
        0.591_361_184_671_627_6,
        0.408_638_815_328_372_4,
        4.0,
    ),
    (
        30.0,
        5.0,
        0.9,
        0.750_408_283_787_877_4,
        0.249_591_716_212_122_62,
        30.0,
    ),
    (
        5.0,
        30.0,
        0.1,
        0.249_591_716_212_122_8,
        0.750_408_283_787_877_2,
        24.0,
    ),
    (500.0, 500.0, 0.1, 2.232_124_561_106_592_3e-224, 1.0, 1000.0),
    (500.0, 500.0, 0.9, 1.0, 2.232_124_561_106_592_3e-224, 1000.0),
    (
        2000.0,
        3.0,
        0.99,
        4.120_765_849_215_834_6e-7,
        0.999_999_587_923_415,
        48.0,
    ),
    (
        3.0,
        2000.0,
        0.01,
        0.999_999_587_923_415,
        4.120_765_849_215_9e-7,
        56.0,
    ),
    (
        0.001,
        0.001,
        0.3,
        0.499_576_962_139_676_45,
        0.500_423_037_860_323_5,
        4.0,
    ),
    (
        100.0,
        0.5,
        0.999,
        0.655_043_516_324_429_6,
        0.344_956_483_675_570_4,
        6.0,
    ),
    (1000.0, 1000.0, 0.5, 0.5, 0.5, 800.0),
    (1.0, 1.0, 1e-300, 1e-300, 1.0, 4.0),
    (300.0, 2.0, 0.2, 4.909_256_702_966_193e-208, 1.0, 4.0),
];

#[test]
fn the_incomplete_beta_is_mpmaths() {
    for &(a, b, x, i, ic, units) in PAIRS {
        let tol = units * EPS;
        let (p, q) = beta_inc_pair(a, b, x);
        let xy = beta_inc_xy(a, b, x, 1.0 - x);
        near(p, i, tol, (a, b, x));
        near(q, ic, tol, (a, b, x));
        near(xy, i, tol, (a, b, x));
        assert_eq!(betainc(a, b, x), p);
        assert_eq!(beta_inc_c(a, b, x), q);
        assert_eq!(BetaPair::new(a, b).pair(x), (p, q));
    }
    assert_eq!(betainc(5.0, 5.0, 1e-70), 0.0);
    // A tiny `b`: just past the switch the fraction on `x`'s own side is
    // still the accurate one, to 10⁻¹⁴ where the other is 7·10⁻¹⁰ off.
    let x = 0.990_425_861_169_914_7;
    near(
        beta_inc_xy(
            206.491_875_832_890_23,
            1.135_491_088_841_045_1e-4,
            x,
            1.0 - x,
        ),
        5.696_151_501_356_6e-6,
        1e-13,
        "tiny b",
    );
    // Shapes so small that `1 / B` is subnormal: the mass is all but whole at
    // one end, and the other side keeps its digits.
    near(
        betainc(3.0, 1e-310, 0.4),
        3.082_562_376_6e-312,
        1e-9,
        "b tiny",
    );
    near(
        beta_inc_c(1e-310, 3.0, 0.4),
        1.362_907_318_741_5e-311,
        1e-9,
        "a tiny",
    );
}

/// The log of `I_x(a, b)` where the fraction is read on its own side, down to
/// where `I` itself is below the doubles; NaN on the other side and outside
/// the domain.
#[test]
fn the_log_of_a_far_beta_tail_is_mpmaths() {
    for &(a, b, x, i, _, _) in PAIRS {
        let far = ln_beta_inc_far(a, b, libm::log(x), libm::log1p(-x));
        if x * (a + b + 2.0) >= a + 1.0 {
            assert!(far.is_nan(), "{a} {b} {x}: {far}");
        } else if i < 1.0 {
            let want = libm::log(i);
            assert!(
                (far - want).abs() <= 12.0 * EPS * want.abs().max(1.0),
                "{a} {b} {x}: {far:.17e} vs {want:.17e}"
            );
        }
    }
    // `x = e^-1000` underflows: `ln I = a ln x − ln a − ln B`, `ln 6 − 2000`.
    near(
        ln_beta_inc_far(2.0, 3.0, -1000.0, 0.0),
        -1_998.208_240_530_772,
        4.0 * EPS,
        "underflow",
    );
    let nan = f64::NAN;
    for (a, b) in [
        (0.0, 2.0),
        (2.0, 0.0),
        (nan, 2.0),
        (2.0, nan),
        (-1.0, 2.0),
        (2.0, -1.0),
    ] {
        assert!(ln_beta_inc_far(a, b, -5.0, -0.007).is_nan(), "{a} {b}");
    }
}

#[test]
fn the_ends_of_the_incomplete_beta_and_its_domain() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for (a, b, x) in [
        (nan, 1.0, 0.5),
        (1.0, nan, 0.5),
        (1.0, 1.0, nan),
        (-1.0, 1.0, 0.5),
        (1.0, -1.0, 0.5),
        (1.0, 1.0, -0.1),
        (1.0, 1.0, 1.1),
        (0.0, 0.0, 0.5),
        (inf, 1.0, 0.5),
        (1.0, inf, 0.5),
    ] {
        let (p, q) = beta_inc_pair(a, b, x);
        assert!(p.is_nan() && q.is_nan(), "{a} {b} {x}: {p} {q}");
        assert!(beta_inc_xy(a, b, x, 1.0 - x).is_nan(), "{a} {b} {x}");
    }
    assert!(beta_inc_xy(2.0, 2.0, 0.5, nan).is_nan());
    assert!(beta_inc_xy(2.0, 2.0, 0.5, -0.1).is_nan());
    assert!(beta_inc_xy(2.0, 2.0, 0.5, 1.1).is_nan());
    // A shape of 0 or an end of `x` settles the value at once: each invalid
    // argument beside one is still not a number.
    for (a, b, x, y) in [
        (0.0, nan, 0.5, 0.5),
        (nan, 0.0, 0.5, 0.5),
        (0.0, 2.0, nan, 0.5),
        (2.0, 0.0, nan, 0.5),
        (0.0, -1.0, 0.5, 0.5),
        (-1.0, 0.0, 0.5, 0.5),
        (0.0, 2.0, 1.5, 0.5),
        (0.0, 2.0, -0.5, 0.5),
        (inf, 0.0, 0.5, 0.5),
        (0.0, inf, 0.5, 0.5),
    ] {
        assert!(beta_inc_xy(a, b, x, y).is_nan(), "{a} {b} {x}");
        let (p, q) = beta_inc_pair(a, b, x);
        assert!(p.is_nan() && q.is_nan(), "{a} {b} {x}: {p} {q}");
    }
    assert!(beta_inc_xy(0.0, 2.0, 0.5, nan).is_nan());
    assert!(beta_inc_xy(0.0, 2.0, 0.5, 1.5).is_nan());
    for (a, b, x, i) in [
        // All the mass at 0, and all of it at 1.
        (0.0, 2.0, 0.0, 1.0),
        (0.0, 2.0, 0.5, 1.0),
        (2.0, 0.0, 0.5, 0.0),
        (2.0, 0.0, 1.0, 1.0),
        (2.0, 3.0, 0.0, 0.0),
        (2.0, 3.0, 1.0, 1.0),
    ] {
        assert_eq!(beta_inc_pair(a, b, x), (i, 1.0 - i), "{a} {b} {x}");
        assert_eq!(beta_inc_xy(a, b, x, 1.0 - x), i, "{a} {b} {x}");
    }
}

/// A pair forms `1 / B(a, b)` once however many `x` it reads, and reads with
/// the one a caller gives.
#[test]
fn a_pair_forms_one_over_beta_once() {
    let mut pair = BetaPair::new(2.0, 3.0);
    costs::take_from_gamma();
    pair.pair(0.3);
    pair.pair(0.6);
    near(pair.inv(), 12.0, 4.0 * EPS, "1/B(2, 3)");
    assert_eq!(costs::take_from_gamma(), 1);
    let mut doubled = BetaPair::with_inv(2.0, 3.0, 24.0);
    near(doubled.pair(0.3).0, 2.0 * 0.348_3, 4.0 * EPS, "given");
}

/// `(a, b, p, x, units, steps)`: the quantile to the given units, in no more
/// steps than its starting guess and the safeguarded Halley steps take today.
#[test]
fn the_beta_quantile_is_mpmaths_in_few_steps() {
    const ROWS: &[(f64, f64, f64, f64, f64, u32)] = &[
        (2.0, 3.0, 0.5, 0.385_727_568_132_389_56, 4.0, 4),
        (2.0, 3.0, 1e-10, 4.082_494_015_808_333e-6, 4.0, 6),
        (2.0, 3.0, 0.999_999, 0.993_690_426_329_794_5, 4.0, 5),
        (1.0, 1.0, 0.3, 0.3, 4.0, 2),
        (1.0, 7.0, 0.05, 0.007_300_831_979_014_702, 8.0, 5),
        (7.0, 1.0, 0.95, 0.992_699_168_020_985_3, 4.0, 5),
        (10.0, 10.0, 0.25, 0.424_086_532_279_680_2, 4.0, 3),
        (100.0, 3.0, 0.001, 0.894_768_023_835_099_7, 4.0, 4),
        (3.0, 100.0, 0.999, 0.105_231_976_164_900_28, 4.0, 4),
        (500.0, 500.0, 0.5, 0.5, 5.0, 5),
        (500.0, 500.0, 1e-8, 0.411_938_951_731_763_65, 4.0, 4),
        (1.5, 1.2, 0.7, 0.732_610_174_687_962_4, 4.0, 3),
        (0.5, 0.5, 0.1, 0.024_471_741_852_423_217, 10.0, 4),
        (0.5, 0.5, 0.9, 0.975_528_258_147_576_8, 4.0, 5),
        (0.1, 5.0, 0.3, 7.865_944_939_454_458e-7, 50.0, 5),
        (5.0, 0.1, 0.7, 0.999_999_213_405_506, 4.0, 4),
        (0.3, 0.7, 0.5, 0.158_774_686_978_501_64, 14.0, 8),
        (0.05, 0.05, 0.2, 1.018_358_505_221_707_4e-8, 40.0, 8),
        (4.0, 0.5, 0.02, 0.488_118_067_332_735_9, 4.0, 7),
        (0.5, 4.0, 0.98, 0.511_881_932_667_264, 4.0, 5),
        (30.0, 0.9, 0.6, 0.985_743_917_267_581_4, 4.0, 3),
        (2.0, 1e4, 0.3, 1.097_234_147_316_989_3e-4, 12.0, 3),
        (1e4, 2.0, 0.6, 0.999_862_374_218_602_2, 4.0, 3),
        (50.0, 60.0, 0.05, 0.377_233_432_786_016_45, 10.0, 3),
        (1.0, 1.0, 1e-200, 1e-200, 450.0, 64),
        (3.0, 3.0, 1e-100, 2.154_434_690_031_883_7e-34, 72.0, 8),
        (0.2, 3.0, 1e-30, 2.495_343_537_242_667e-151, 110.0, 6),
        (8.0, 2.0, 0.45, 0.804_529_055_714_647_1, 4.0, 3),
        (2.0, 8.0, 0.55, 0.195_470_944_285_352_94, 4.0, 4),
        (20.0, 20.0, 0.97, 0.646_327_425_687_765, 4.0, 3),
    ];
    for &(a, b, p, x, units, steps) in ROWS {
        costs::take_steps();
        let got = beta_inc_inv(a, b, p);
        let taken = costs::take_steps();
        near(got, x, units * EPS, (a, b, p));
        assert!(taken <= steps, "{a} {b} {p}: {taken} steps");
    }
    assert_eq!(beta_inc_inv(2.0, 3.0, 0.0), 0.0);
    assert_eq!(beta_inc_inv(2.0, 3.0, 1.0), 1.0);
}
