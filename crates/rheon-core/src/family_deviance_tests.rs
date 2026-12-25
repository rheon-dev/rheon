//! The unit deviance where the plain sum of the Tweedie's terms is past the
//! doubles (the survivors of a mutation sweep, batch DP). The values are
//! `2 [y^(2−p)/((1−p)(2−p)) − y μ^(1−p)/(1−p) + μ^(2−p)/(2−p)]` computed by
//! mpmath at 2000 digits. Left out: rows with `p > 2`, `y < μ` and `(2−p) ln(y/μ)`
//! past `ln f64::MAX` whose deviance is still inside the doubles, where the crate returns
//! `+∞` (a fault reported with this batch).

use super::*;

/// `(p, y, μ, d)`, every row one whose plain sum is not finite.
#[rustfmt::skip]
const ROWS: &[(f64, f64, f64, f64)] = &[
    (1.001, 1.69999983e+308, 1.7e+308, 8.360235031529812e+293),
    (1.001, 1.7000001700000001e+308, 1.7e+308, 8.360234493253706e+293),
    (1.001, 1.0199999999999999e+308, 1.7e+308, 1.5636957902525952e+307),
    (1.001, 8.329999999999999e+307, 1.7e+308, 2.683540834140189e+307),
    (1.001, 1.7000000000000001e+307, 1.7e+308, 1.1205161417792e+308),
    (1.001, 7.199999999999999e+307, 1.2e+308, 1.1041697864661361e+307),
    (1.001, 1.6799999999999999e+308, 1.2e+308, 8.389076122363178e+306),
    (1.001, 1.20000012e+308, 1.2e+308, 5.90339781630831e+293),
    (1.001, 1.19999988e+308, 1.2e+308, 5.903398210261737e+293),
    (1.001, 1.7e+308, 1e+300, f64::INFINITY),
    (1.001, 1.7e+308, 1e+200, f64::INFINITY),
    (1.001, 1.7e+308, 1e-250, f64::INFINITY),
    (1.001, 1.7e+308, 1.7e+308, -0.0),
    (1.01, 1.7e+308, 0.2, f64::INFINITY),
    (1.01, 1.7e+308, 1e-300, f64::INFINITY),
    (1.01, 1.7e+308, 1e-200, f64::INFINITY),
    (1.5, 1e+300, 1e-31, f64::INFINITY),
    (1.5, 1.7e+308, 0.49, f64::INFINITY),
    (1.5, 1.7e+308, 1e-300, f64::INFINITY),
    (1.99, 1e-15, 5e-324, 2.3908261136993863e+305),
    (1.99, 1.2e-15, 5e-324, 2.8689913364392634e+305),
    (1.99, 3e-16, 5e-324, 7.172478341098159e+304),
    (1.99, 1.7e+308, 0.2, f64::INFINITY),
    (1.99, 1e+300, 1e-250, f64::INFINITY),
    (1.99, 1.7e+308, 1.0, f64::INFINITY),
    (2.01, 1.7e+308, 1e-250, f64::INFINITY),
    (2.01, 1.7e+308, 0.2, f64::INFINITY),
    (2.01, 1e+300, 1e-300, f64::INFINITY),
    (2.5, 1e-300, 1e-250, 2.6666666666666665e+150),
    (2.5, 1e-250, 1e-300, 1.3333333333333333e+200),
    (2.5, 1e-200, 1e-300, 1.3333333333333333e+250),
    (2.5, 1e-200, 1e-250, 1.3333333333333331e+175),
    (2.5, 9.999999000000001e-301, 1e-300, 1.0000000816554913e+136),
    (2.5, 1.0000001000000001e-300, 1e-300, 9.99999918304443e+135),
    (2.5, 6e-301, 1e-300, 2.426518632954817e+149),
    (2.5, 1.4e-300, 1e-300, 1.2041134594271083e+149),
    (2.5, 4.9e-301, 1e-300, 4.628571428571429e+149),
    (2.5, 1.51e-300, 1e-300, 1.834358900564252e+149),
    (2.5, 1e-301, 1e-300, 4.566073760449011e+150),
    (2.5, 1e-299, 1e-300, 1.01766073760449e+151),
    (2.5, 0.49, 1e-300, f64::INFINITY),
    (2.5, 1.7e+308, 1e-300, f64::INFINITY),
    (2.5, 1.0, 1e-300, f64::INFINITY),
    (2.5, 1e-250, 1e-250, 0.0),
    (2.5, 1e-300, 1e-300, 0.0),
    (3.0, 1e-300, 1e-250, 9.999999999999999e+299),
    (3.0, 1e-300, 1e-200, 9.999999999999999e+299),
    (3.0, 1e-250, 1e-200, 1e+250),
    (3.0, 1e-200, 1e-250, 9.999999999999999e+299),
    (3.0, 9.999999e-201, 1e-200, 1.0000001003256335e+186),
    (3.0, 1.0000001e-200, 1e-200, 9.999999003256333e+185),
    (3.0, 5.999999999999999e-201, 1e-200, 2.6666666666666676e+199),
    (3.0, 1.3999999999999997e-200, 1e-200, 1.1428571428571417e+199),
    (3.0, 4.9e-201, 1e-200, 5.308163265306123e+199),
    (3.0, 1.5099999999999999e-200, 1e-200, 1.7225165562913902e+199),
    (3.0, 1.0000000000000001e-201, 1e-200, 8.099999999999999e+200),
    (3.0, 1e-199, 1e-200, 8.1e+200),
    (3.0, 9.999999000000001e-301, 1e-300, 1.0000000983221606e+286),
    (3.0, 1.0000001000000001e-300, 1e-300, 9.999999016377791e+285),
    (3.0, 6e-301, 1e-300, 2.6666666666666668e+299),
    (3.0, 1.4e-300, 1e-300, 1.1428571428571425e+299),
    (3.0, 4.9e-301, 1e-300, 5.3081632653061225e+299),
    (3.0, 1.51e-300, 1e-300, 1.7225165562913907e+299),
    (3.0, 1e-301, 1e-300, 8.1e+300),
    (3.0, 1e-299, 1e-300, 8.1e+300),
    (3.0, 1.7e+308, 1e-300, f64::INFINITY),
    (3.0, 1e-200, 1e-300, f64::INFINITY),
    (3.0, 1.4e-31, 1e-300, f64::INFINITY),
    (3.0, 1e-200, 1e-200, 0.0),
    (3.0, 1e-250, 1e-250, 0.0),
    (12.0, 1e-31, 1.4e-31, 1.5757315449591128e+308),
    (12.0, 1.4e-31, 1e-06, 6.285747824292325e+306),
    (12.0, 1.4e-31, 0.2, 6.285747824292325e+306),
    (12.0, 1.4e-31, 0.49, 6.285747824292325e+306),
    (12.0, 9.999999000000002e-32, 1e-31, 1.0000003970840813e+296),
    (12.0, 1.0000001000000002e-31, 1e-31, 9.9999960146314e+295),
    (12.0, 1e-31, 1e+200, f64::INFINITY),
    (12.0, 0.2, 1e-200, f64::INFINITY),
    (12.0, 1.7e+308, 1.4e-31, f64::INFINITY),
    (12.0, 1e-31, 1e-31, 0.0),
    (12.0, 1.4e-31, 1.4e-31, 0.0),
    (30.0, 1e+300, 0.49, 6.651899467293962e+307),
    (30.0, 1.3999999986e-31, 1.4e-31, f64::INFINITY),
    (30.0, 1.4000000014e-31, 1.4e-31, f64::INFINITY),
    (30.0, 1.4e-31, 0.49, f64::INFINITY),
    (30.0, 1e-199, 1e-200, f64::INFINITY),
    (30.0, 9.999999000000002e-32, 1e-31, f64::INFINITY),
    (30.0, 1e-31, 1e-31, 0.0),
    (30.0, 1e-200, 1e-200, 0.0),
    (60.0, 1e-06, 1.4e-31, f64::INFINITY),
    (60.0, 1e-250, 1.0, f64::INFINITY),
    (60.0, 1e-301, 1e-300, f64::INFINITY),
    (60.0, 1.4e-31, 1.4e-31, 0.0),
    (60.0, 1e-200, 1e-200, 0.0),
    (1000.0, 1.0, 0.49, 3.182236363619263e+306),
    (1000.0, 3.0, 0.49, 1.5673620229150636e+307),
    (1000.0, 0.48999995100000004, 0.49, 1.5287152824156813e+295),
    (1000.0, 0.490000049, 0.49, 1.5286133749241126e+295),
    (1000.0, 0.6859999999999999, 0.49, 1.2210890967308366e+306),
    (1000.0, 0.7399, 0.49, 1.5577318919069075e+306),
    (1000.0, 4.9, 0.49, 2.754043490140544e+307),
    (1000.0, 0.48999999951, 0.49, 1.528664745164588e+291),
    (1000.0, 0.49000000049000003, 0.49, 1.528664072413808e+291),
    (1000.0, 1e-31, 1e-250, f64::INFINITY),
    (1000.0, 1e-200, 0.49, f64::INFINITY),
    (1000.0, 1e-250, 0.2, f64::INFINITY),
    (1000.0, 1e-31, 1e-31, 0.0),
    (1000.0, 1e-06, 1e-06, 0.0),
    (1.999, 3e-16, 5e-324, 5.774240784885901e+307),
    (1.999, 1e-15, 5e-324, f64::INFINITY),
    (1.999, 1.2e-15, 5e-324, f64::INFINITY),
    (1.999, 1.7e+308, 1.4e-31, f64::INFINITY),
    (1.999, 1e+300, 1e-200, f64::INFINITY),
    (1.999, 1.7e+308, 1e-300, f64::INFINITY),
    // a power so large that the bend is 0 at the mean, and `ln μ` times
    // `2 − p` is `+∞`
    (1e308, 1e-5, 1e-5, 0.0),
];

/// Where the plain sum overflows, the deviance is still its definition: 0 at
/// the mean, `+∞` past the largest double, and its value inside the doubles.
#[test]
fn the_tweedie_deviance_past_its_terms_range_is_its_definition() {
    for &(p, y, mu, want) in ROWS {
        let f = Family {
            family: GlmFamily::Tweedie,
            link: GlmLink::Log,
            power: p,
        };
        for got in [
            f.unit_deviance(y, mu),
            f.unit_deviance_with::<LibmMath>(y, mu),
        ] {
            // beside the mean the bracket is a difference of near-equal
            // terms, and keeps fewer digits, the fewest at a power by 1
            let near = if (y / mu - 1.0).abs() >= 1e-3 {
                1e-9
            } else if p < 1.01 {
                1e-4
            } else {
                1e-5
            };
            let ok = if want.is_finite() && want != 0.0 {
                (got / want - 1.0).abs() < near
            } else {
                got == want
            };
            assert!(ok, "{p} {y:e} {mu:e}: {got:e} for {want:e}");
        }
    }
}

/// Beside the mean at `p = 1000`, where `y^(2−p)` is past the doubles and the
/// log form runs: within `10⁻¹⁰`, which an `ln(y/μ)` taken without its
/// accurate form beside 1 misses by ten times.
#[test]
fn the_deviance_beside_the_mean_at_a_large_power_keeps_ten_digits() {
    for (y, mu, want) in [
        (0.48999995100000004, 0.49, 1.5287152824156813e295),
        (0.490000049, 0.49, 1.5286133749241126e295),
    ] {
        let f = tweedie(1000.0);
        for got in [
            f.unit_deviance(y, mu),
            f.unit_deviance_with::<LibmMath>(y, mu),
        ] {
            assert!((got / want - 1.0).abs() < 1e-10, "{y} {mu}: {got:e}");
        }
    }
}

/// A Tweedie deviance with the log link, power `p`.
fn tweedie(p: f64) -> Family {
    Family {
        family: GlmFamily::Tweedie,
        link: GlmLink::Log,
        power: p,
    }
}

/// A deviance is never below 0, at a count of 0 and a mean whose powers
/// pass the doubles too.
#[test]
fn a_deviance_at_zero_and_a_subnormal_mean_is_not_below_zero() {
    for mu in [5e-324, 1e-320] {
        let d = tweedie(1.99).unit_deviance(0.0, mu);
        assert!(d >= 0.0, "{mu:e}: {d}");
    }
}

/// An amount above 0 at a mean of 0, which a log link reaches by underflow,
/// is as far from it as a deviance goes: `+∞`, the limit as `μ → 0`.
#[test]
fn the_deviance_of_an_amount_at_a_mean_of_zero_is_infinite() {
    for p in [1.001, 1.5, 1.99, 3.0, 5.0] {
        for y in [1e-3, 1.0, 3.0] {
            let d = tweedie(p).unit_deviance(y, 0.0);
            assert_eq!(d, f64::INFINITY, "{p} {y}");
        }
    }
}

/// A missing amount or mean, and a mean below 0, where the deviance is not
/// defined, give NaN, never a number that reads as a fit.
#[test]
fn a_deviance_without_its_arguments_is_not_a_number() {
    for p in [1.001, 1.5, 1.99] {
        for (y, mu) in [(f64::NAN, 1.0), (1.0, f64::NAN), (1.0, -1.0)] {
            let d = tweedie(p).unit_deviance(y, mu);
            assert!(d.is_nan(), "{p} {y} {mu}: {d}");
        }
    }
}
