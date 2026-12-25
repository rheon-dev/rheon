//! The special functions of the gamma family: Stirling's tail, `ln a − ψ(a)`
//! and its derivative, and the shape solve with its evaluation count.
//! Reference values are mpmath's at 50 digits, rounded to the nearest double.

use super::*;

/// `(a, tail)`: `loggamma(a) - ((a - 1/2) log a - a + log(2 pi) / 2)`.
const TAILS: [(f64, f64); 5] = [
    (20.0, 0.004_166_319_691_996_922),
    (25.0, 0.003_333_155_636_728_093),
    (37.5, 0.002_222_169_558_021_602),
    (100.0, 0.000_833_330_555_634_914_7),
    (10_000.0, 8.333_333_330_555_555e-6),
];

/// Every term of the series counts at `a = 20`: the last one is `3.9e-13` of the
/// tail there, and the truncation error `2.3e-15`.
#[test]
fn stirlings_tail_is_log_gammas_to_the_rounding() {
    for &(a, want) in &TAILS {
        let got = stirling_tail(a);
        assert!(
            (got - want).abs() <= 2.5e-15 * want,
            "a={a}: {got:e}, rel {:e}",
            (got - want).abs() / want
        );
    }
}

/// `(a, g, g')` with `g = log a - digamma(a)` and `g' = 1/a - polygamma(1, a)`:
/// below the shift's limit of 16 (down to the branch for tiny `a`), at it, and
/// past it.
#[allow(clippy::approx_constant)]
const G: [(f64, f64, f64); 10] = [
    (1e-7, 9_999_984.459_119_85, -99_999_990_000_001.66),
    (0.3, 2.298_551_417_874_197_3, -8.912_031_212_774_398),
    (1.0, 0.577_215_664_901_532_9, -0.644_934_066_848_226_4),
    (3.5, 0.149_606_327_850_124_82, -0.044_643_470_385_949_15),
    (8.0, 0.063_800_063_724_225_93, -0.008_137_014_694_031_426),
    (15.999, 0.031_577_387_821_612_12, -0.001_994_035_187_205_332),
    (16.0, 0.031_575_393_912_320_87, -0.001_993_783_403_239_362),
    (17.0, 0.029_700_015_728_755_712, -0.001_764_003_991_474_656),
    (
        100.0,
        0.005_008_333_250_003_967,
        -5.016_666_333_357_139_4e-5,
    ),
    (1000.0, 0.000_500_083_333_325, -5.001_666_666_333_334e-7),
];

/// The derivative carries the same accuracy as the value: it sets the Newton
/// step, so every term of its series and of its shift recurrence counts.
#[test]
fn ln_minus_digamma_and_its_derivative_are_exact_to_the_rounding() {
    for &(a, g, gp) in &G {
        let (got_g, got_gp) = ln_minus_digamma(a);
        for (what, got, want) in [("g", got_g, g), ("g'", got_gp, gp)] {
            assert!(
                (got - want).abs() <= 1.5e-15 * want.abs(),
                "{what}({a}): {got:e}, rel {:e}",
                (got - want).abs() / want.abs()
            );
        }
    }
}

/// `solve_shape(s)` and the evaluations of `g` it made.
fn solved(s: f64) -> (Option<f64>, u32) {
    SHAPE_EVALS.with(|c| c.set(0));
    let a = solve_shape(s);
    (a, SHAPE_EVALS.with(std::cell::Cell::get))
}

/// Minka's start is within 1.5% of the root, and Newton in `1/a` is nearly
/// linear, so a solve takes at most 6 evaluations at any `s` (measured over
/// 3.7 million values of `s` from `1e-300` to `1e300`), and lands on the root.
#[test]
fn the_shape_solve_lands_on_the_root_in_six_evaluations_or_fewer() {
    let mut grid: Vec<f64> = (-300..=300)
        .map(|e| libm::pow(10.0, f64::from(e)))
        .collect();
    grid.extend((1..=3000).map(|i| f64::from(i) * 0.01));
    grid.extend([
        1.0 / 3.0,
        2.0,
        2.000_000_000_000_000_4,
        1.938_652_635_952_182e154,
    ]);
    for s in grid {
        let (a, evals) = solved(s);
        let a = a.unwrap_or_else(|| panic!("s={s:e}: no shape"));
        let (g, _) = ln_minus_digamma(a);
        assert!((g - s).abs() <= 1e-13 * s, "s={s:e}: a={a:e}, g={g:e}");
        assert!(evals <= 6, "s={s:e}: {evals} evaluations");
    }
}

/// The start and the safeguard, each `s` with the evaluations it takes
/// (the `libm` crate's functions make the counts the same on every platform).
/// The last three land where the Newton step rounds to nothing, so the
/// safeguard bisects, and the loop ends on the step's size.
const COUNTS: [(f64, u32); 11] = [
    (29.521_430_398_705_3, 3),
    (0.059_470_282_291_726_12, 3),
    (5.229_979_661_821_557, 4),
    (29.512_092_266_663_856, 3),
    (3.408_003_248_003_649_5, 4),
    (0.040_691_153_380_919_64, 4),
    (0.054_362_572_516_840_596, 4),
    (0.041_328_533_969_398_284, 4),
    (0.364_299_509_728_931_44, 5),
    (0.155_775_803_483_160_22, 3),
    (1.090_184_492_385_127_6, 4),
];

#[test]
fn the_shape_solve_takes_the_steps_its_start_and_safeguard_give() {
    for &(s, most) in &COUNTS {
        let (a, evals) = solved(s);
        let a = a.unwrap_or_else(|| panic!("s={s:e}: no shape"));
        let (g, _) = ln_minus_digamma(a);
        assert!((g - s).abs() <= 1e-13 * s, "s={s:e}: a={a:e}, g={g:e}");
        assert!(evals <= most, "s={s:e}: {evals} evaluations, not {most}");
    }
}

/// The root of `s = f64::MAX` is below the smallest normal double: a shape, if
/// one is returned, is positive and finite, never 0.
#[test]
fn a_shape_returned_is_above_zero() {
    for s in [f64::MAX, 1e308, 1e-310, 5e-309] {
        assert!(
            solve_shape(s).is_none_or(|a| a > 0.0 && a.is_finite()),
            "s={s:e}: {:?}",
            solve_shape(s)
        );
    }
}
