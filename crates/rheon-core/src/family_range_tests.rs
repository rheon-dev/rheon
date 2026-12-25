//! The Tweedie deviance over the range of the doubles (PLAN 1097): its value
//! wherever that is a double, though a term of its plain sum is not. The true
//! values were computed outside the crate by mpmath at 1,100 digits, from the
//! three terms at the exact values of the doubles `p`, `y` and `μ`.

use super::*;

fn tweedie(power: f64) -> Family {
    Family {
        family: GlmFamily::Tweedie,
        link: GlmLink::Log,
        power,
    }
}

fn both(p: f64, y: f64, mu: f64) -> [f64; 2] {
    [
        tweedie(p).unit_deviance(y, mu),
        tweedie(p).unit_deviance_with::<LibmMath>(y, mu),
    ]
}

/// The plain sum as it is written in the module docs.
fn plain(p: f64, y: f64, mu: f64) -> f64 {
    let a = y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p));
    2.0 * (a - y * mu.powf(1.0 - p) / (1.0 - p) + mu.powf(2.0 - p) / (2.0 - p))
}

/// `(p, y, μ, d)`, each with a term of the plain sum outside the doubles.
#[rustfmt::skip]
pub(crate) const TRUE: &[(f64, f64, f64, f64)] = &[
    (1.0000000000000002, 1e+300, 1e-300, 2.761102111592855e+303),
    (1.99, 1e-310, 5e-324, 23908261136.95026),
    (1.99, 2.2250738585072014e-308, 5e-324, 5319764685828.818),
    (2.01, 5e-324, 1e-310, 86880.27585685623),
    (2.01, 5e-324, 2.2250738585072014e-308, 100127.91970694778),
    (2.5, 1.2e-15, 1e+308, 76980035.8919501),
    (3.0, 2.2250738585072014e-308, 1e-160, 4.49423283715579e+307),
    (3.0, 2.2250738585072014e-308, 1e+160, 4.49423283715579e+307),
    (3.0, 2.2250738585072014e-308, 1e+308, 4.49423283715579e+307),
    (3.0, 1.4e-31, 1e-160, 1.4e+289),
    (3.0, 1e+308, 1e+160, 1e-12),
    (4.0, 1e+308, 1e+150, 6.666666666666667e-143),
    (5.0, 1e+308, 1e+120, 5e-173),
    (12.0, 1.4e-31, 1e-05, 6.285747824292325e+306),
    (12.0, 1.4e-31, 0.9, 6.285747824292325e+306),
    (12.0, 1.4e-31, 1.0, 6.285747824292325e+306),
    (12.0, 1.4e-31, 1.0001, 6.285747824292325e+306),
    (12.0, 1.4e-31, 2.5, 6.285747824292325e+306),
    (12.0, 1.4e-31, 1e+20, 6.285747824292325e+306),
    (12.0, 1.4e-31, 1e+160, 6.285747824292325e+306),
    (12.0, 1.4e-31, 1e+308, 6.285747824292325e+306),
    (12.0, 1e-05, 1e+160, 1.8181818181818166e+48),
    (12.0, 1e-05, 1e+308, 1.8181818181818166e+48),
    (12.0, 1e+308, 0.9, 5.793882809681698e+307),
    (1000.0, 0.9, 2.5, 9.296287485413218e+39),
    (1000.0, 0.9, 1e+20, 9.296287485413218e+39),
    (1000.0, 1e+160, 2.5, 5.74639987624752e-241),
    (1000.0, 1e+308, 2.5, 5.74639987624752e-93),
    (1e+154, 1.0, 1.0001, 2e-308),
    (1e+154, 1.0, 2.5, 2e-308),
];

/// Each true value, to a part in 10¹²: past the largest double before, or 0,
/// or a term short.
#[test]
fn a_tweedie_deviance_that_is_a_double_is_that_double() {
    let mut off = Vec::new();
    for &(p, y, mu, want) in TRUE {
        for got in both(p, y, mu) {
            let part = (got / want - 1.0).abs();
            if part.is_nan() || part >= 1e-12 {
                off.push(format!("{p} {y:e} {mu:e}: {got:e} for {want:e}"));
            }
        }
    }
    assert!(off.is_empty(), "{off:#?}");
}

/// At `y = 0` the deviance is `2 μ^(2−p)/(2−p)`, though `μ^(1−p)` is past
/// the largest double, and 0 at a mean of 0.
#[test]
fn a_tweedie_deviance_at_zero_is_its_last_term() {
    for (mu, want) in [
        (1e-320, 0.126_191_454_847_294_47),
        (5e-324, 0.116_941_279_747_941_36),
    ] {
        for got in both(1.99, 0.0, mu) {
            assert!((got / want - 1.0).abs() < 1e-14, "{mu:e}: {got:e}");
        }
    }
    assert_eq!(both(1.99, 0.0, 0.0), [0.0; 2]);
}

/// Past the largest double it is `+∞`, below the least 0, at powers whose
/// product `(1 − p)(2 − p)` is itself past the largest double too; and 0 at
/// the mean. A mean of 0 or of `+∞` gives the limit.
#[test]
fn a_tweedie_deviance_past_the_doubles_is_infinite_and_never_nan() {
    for (p, y, mu, want) in [
        (12.0, 1e-31, 1.0, f64::INFINITY),
        (12.0, 1e308, 0.8, f64::INFINITY),
        (1e200, 0.5, 2.0, f64::INFINITY),
        (1e308, 5e-324, 1.0, f64::INFINITY),
        (1e200, 2.0, 3.0, 0.0),
        (1e200, 0.5, 0.5, 0.0),
        (1.5, 1.0, 0.0, f64::INFINITY),
        (3.0, 1.0, 0.0, f64::INFINITY),
        (1.5, 1.0, f64::INFINITY, f64::INFINITY),
        (3.0, 2.0, f64::INFINITY, 0.5),
    ] {
        assert_eq!(both(p, y, mu), [want; 2], "{p} {y:e} {mu:e}");
    }
}

/// Every other deviance keeps the plain sum's bits.
#[test]
fn a_tweedie_deviance_inside_the_doubles_is_the_plain_sum() {
    for p in [1.001, 1.5, 1.99, 2.01, 3.0, 12.0] {
        for y in [1e-20, 0.3, 1.0, 7.0, 1e15] {
            for mu in [1e-15, 0.4, 1.0, 1.1, 1e10] {
                let (got, want) = (tweedie(p).unit_deviance(y, mu), plain(p, y, mu));
                assert_eq!(got.to_bits(), want.to_bits(), "{p} {y:e} {mu:e}");
            }
        }
    }
}

/// The plain sum is left just where `μ^(1−p)` leaves the normal doubles: at
/// `p = 3` and `μ = 2^511` it is the least of them, `2^−1022`, exactly.
#[test]
fn the_plain_sum_is_left_below_the_normal_doubles() {
    let (p, at) = (3.0, 2f64.powi(511));
    assert_eq!(at.powf(1.0 - p), f64::MIN_POSITIVE);
    let by_logs = |y, mu| tweedie_deviance_by_logs::<StdMath>(p, y, mu);
    let past = at.next_up();
    let mut told = [0; 2];
    for y in [1e153, 1e155, 1e160, 1e200, 1e250, 1e300, 1e308] {
        let got = tweedie(p).unit_deviance(y, at);
        assert_eq!(got.to_bits(), plain(p, y, at).to_bits(), "{y:e}");
        told[0] += usize::from(got != by_logs(y, at));
        let got = tweedie(p).unit_deviance(y, past);
        assert_eq!(got.to_bits(), by_logs(y, past).to_bits(), "{y:e}");
        told[1] += usize::from(got != plain(p, y, past));
    }
    assert!(told[0] > 0 && told[1] > 0, "{told:?}");
}
