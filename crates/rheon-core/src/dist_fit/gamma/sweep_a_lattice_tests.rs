//! The gamma family on a lattice of step `h`, fitted in `(ln scale, ln a)`: the
//! bin's log probability and score, the expected information and the start's
//! guess. Reference values are mpmath's at 30 to 50 digits: `ln P` of the bin
//! from `gammainc`, the scores `diff` of it in `ln scale` and `ln a`, and the
//! information the sum of `P · g gᵀ` over every bin until `1e-14` of the mass is
//! left.

use super::*;
use crate::dist_fit::fit2::Family2;
use crate::dist_fit::start::Start;

fn family(floc: f64, h: f64) -> GammaLattice {
    GammaLattice { floc, h }
}

fn theta(scale: f64, a: f64) -> Theta2 {
    [libm::log(scale), libm::log(a)]
}

/// `(a, scale, h, y, ln P, d/d ln scale, d/d ln a)`: the bin at `floc`, which
/// takes the series up to `a + 1` and the quadrature past it, down to a
/// probability of `1e-575`, and interior bins.
const BINS: [(f64, f64, f64, f64, f64, f64, f64); 8] = [
    (
        3.0,
        1.0,
        1.0,
        0.0,
        -4.241_383_135_455_768,
        -2.634_766_104_653_17,
        -5.946_804_469_276_12,
    ),
    (
        3.0,
        1.0,
        10.0,
        0.0,
        -0.133_133_779_663_697,
        -0.481_090_602_612_868_2,
        -0.389_649_058_037_399_9,
    ),
    (
        0.3,
        2.0,
        0.5,
        0.0,
        -0.543_909_020_528_926_1,
        -0.272_335_249_476_629_74,
        -0.595_015_874_993_973_1,
    ),
    (
        3.0,
        1.0,
        0.5,
        2.0,
        -2.005_221_821_949_41,
        -0.999_934_848_671_165_9,
        -0.696_629_824_335_431_7,
    ),
    (0.05, 1.0, 1000.0, 0.0, 0.0, 0.0, 0.0),
    (
        200.0,
        1.0,
        0.2,
        0.0,
        -1_323.848_508_156_203,
        -199.900_497_757_625_35,
        -1_520.680_570_522_796_2,
    ),
    (
        40.0,
        0.25,
        1.0,
        10.0,
        -1.394_928_413_287_078_5,
        -0.032_257_756_869_657_75,
        0.453_341_178_598_783,
    ),
    (
        2.0,
        3.0,
        1.0,
        9.0,
        -2.998_460_123_943_847_8,
        0.993_836_675_588_760_1,
        1.346_513_456_574_769_6,
    ),
];

#[test]
fn a_bin_has_the_log_probability_and_score_of_its_mass() {
    for &(a, scale, h, y, ln_p, g_lns, g_lna) in &BINS {
        let (ll, g) = family(0.0, h).eval(y, &theta(scale, a)).expect("eval");
        for (what, got, want) in [
            ("ln P", ll, ln_p),
            ("g_lns", g[0], g_lns),
            ("g_lna", g[1], g_lna),
        ] {
            assert!(
                (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                "{what}, a={a} scale={scale} h={h} y={y}: {got:?}, not {want:?}"
            );
        }
    }
}

/// A scale or a shape that is 0, infinite or NaN has no density, so no
/// probability and no information.
#[test]
fn a_parameter_off_its_range_has_no_bin_and_no_information() {
    for th in [
        [-800.0, 0.0],
        [800.0, 0.0],
        [0.0, -800.0],
        [0.0, 800.0],
        [f64::NAN, 0.0],
        [0.0, f64::NAN],
    ] {
        for y in [0.0, 3.0] {
            assert_eq!(family(0.0, 1.0).eval(y, &th), None, "{th:?} y={y}");
        }
        assert_eq!(family(0.0, 1.0).info(&th), None, "{th:?}");
    }
}

/// The shape's box is `[0.02, 1e6]` and the scale's is open; a state outside
/// them is not restored.
#[test]
fn the_shape_is_held_to_its_box() {
    let fam = family(0.0, 1.0);
    let (lo, hi) = fam.param_box(None);
    assert_eq!(lo[0], f64::NEG_INFINITY);
    assert_eq!(hi[0], f64::INFINITY);
    for (got, want) in [(lo[1], 0.02_f64.ln()), (hi[1], 1e6_f64.ln())] {
        assert!((got - want).abs() <= 1e-15 * want.abs(), "{got} {want}");
    }
    for (a, inside) in [
        (0.0201, true),
        (9.9e5, true),
        (0.0199, false),
        (1.1e6, false),
    ] {
        assert_eq!(fam.theta_in_bounds(&theta(1.0, a), None), inside, "a={a}");
    }
}

fn assert_info(got: Packed2, want: [f64; 3], tol: f64, what: &str) {
    for k in 0..3 {
        assert!(
            (got[k] - want[k]).abs() <= tol * want[k].abs(),
            "{what}, entry {k}: {got:?}, not {want:?}"
        );
    }
}

/// Where the step is fine against the distribution and the bin at `floc` holds
/// under `1e-4` of its mass, the information is the continuous one,
/// `[a, a, a² ψ′(a)]`.
#[test]
fn a_fine_lattice_far_from_floc_has_the_continuous_information() {
    // a² ψ′(a) at a = 4: 4.541167291793845. The standard deviation is
    // `scale · 2`, so h = 0.1 is under 0.15 of it at scale 1 and h = 1 at
    // scale 4; the bins at floc hold P(4, 0.05) = 2.5e-7 and
    // P(4, 0.125) = 8.9e-6 of the mass, under 1e-4.
    for (scale, h) in [(1.0, 0.1), (4.0, 1.0)] {
        let got = family(0.0, h).info(&theta(scale, 4.0)).expect("info");
        assert_info(got, [4.0, 4.0, 4.541_167_291_793_845], 1e-14, "fine");
    }
}

/// Past the fine step, or where the bin at `floc` holds more of the mass, the
/// information is the lattice's sum over every bin.
#[test]
fn a_coarse_lattice_has_the_information_of_its_bins() {
    for (a, scale, h, want, tol) in [
        (
            4.0,
            1.0,
            0.35,
            [
                3.989_841_018_762_911_4,
                3.986_560_555_339_648_4,
                4.515_276_210_951_886,
            ],
            5e-6,
        ),
        // Near `floc` and with a long tail past the 40th bin, taken as six
        // wider bins.
        (
            0.5,
            1.0,
            0.1,
            [
                0.499_319_645_375_66,
                0.495_942_630_932_034_06,
                0.978_609_834_497_919_3,
            ],
            5e-2,
        ),
    ] {
        let got = family(0.0, h).info(&theta(scale, a)).expect("info");
        assert_info(got, want, tol, &format!("a={a} scale={scale} h={h}"));
    }
}

/// Moving `floc` and the data together moves nothing: the lattice is anchored
/// at `floc`.
#[test]
fn the_information_does_not_depend_on_floc() {
    for (a, scale, h) in [(4.0, 1.0, 0.5), (0.5, 2.0, 0.25)] {
        let th = theta(scale, a);
        let at0 = family(0.0, h).info(&th).expect("info");
        for floc in [-8.0, 8.0] {
            let got = family(floc, h).info(&th).expect("info");
            assert_info(got, at0, 1e-12, &format!("floc={floc} a={a}"));
        }
    }
}

/// The start buffer's rows `(y, weight)` and their total weight.
fn start_of(rows: &[(f64, f64)]) -> (Start, f64) {
    let mut start = Start::default();
    let mut total = 0.0;
    for &(y, w) in rows {
        start.push(y, w, rows.len());
        total += w;
    }
    (start, total)
}

/// The method of moments on `x = max(y − floc, 0)` under the rows' weights,
/// less Sheppard's `h²/12`, but never below a tenth of the variance:
/// `a₀ = mean² / v` and `scale₀ = mean / a₀`.
#[test]
fn the_start_guess_is_the_method_of_moments_less_sheppards_term() {
    // floc 2: x = 1, 2, 5 with weights 1, 2, 1, so mean 2.5 and variance 2.25.
    let (start, w) = start_of(&[(3.0, 1.0), (4.0, 2.0), (7.0, 1.0)]);
    for (h, v) in [(0.5_f64, 2.25 - 0.25 / 12.0), (6.0, 0.225)] {
        let got = family(2.0, h)
            .initial_guess(&start, w, 0.5, None)
            .expect("guess");
        let a0 = 6.25 / v;
        for (got, want) in got.iter().zip(theta(2.5 / a0, a0)) {
            assert!((got - want).abs() <= 1e-13, "h={h}: {got} {want}");
        }
    }
}

#[test]
fn data_with_no_spread_above_floc_gives_no_guess() {
    for rows in [[(3.0, 1.0), (3.0, 1.0)], [(1.0, 1.0), (2.0, 1.0)]] {
        let (start, w) = start_of(&rows);
        assert_eq!(
            family(2.0, 1.0).initial_guess(&start, w, 1.0, None),
            None,
            "{rows:?}"
        );
    }
}

/// At `a = 0.5` and `h = 0.01` the 40 bins past `floc` end at 0.4, and two
/// thirds of the information is in the tail past them, which is taken as six
/// geometrically wider bins with the score at their middle. That is a coarse
/// rule: it is held here to 35% of the sum over every bin (scipy's `gammainc`,
/// 6,010 of them: `[0.499992, 0.499855, 1.152155]`), where without the tail the
/// first entry is 0.10.
#[test]
fn the_tail_past_the_fortieth_bin_is_counted() {
    let got = family(0.0, 0.01).info(&theta(1.0, 0.5)).expect("info");
    assert_info(
        got,
        [
            0.499_992_151_254_86,
            0.499_854_972_804_94,
            1.152_155_307_138_81,
        ],
        0.35,
        "a = 0.5, h = 0.01",
    );
}
