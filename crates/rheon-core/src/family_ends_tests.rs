//! The deviance where a power of the mean passes the largest double. The
//! values were computed outside the crate at 60 digits.

use super::*;

fn tweedie(power: f64) -> Family {
    Family {
        family: GlmFamily::Tweedie,
        link: GlmLink::Log,
        power,
    }
}

/// Both of the deviance's ends are past the largest double at a mean of
/// `e^-30` and a power of 30: `inf − inf`, where the deviance is 0 at the
/// mean itself and past the largest double beside it.
#[test]
fn a_tweedie_deviance_is_a_number_wherever_its_powers_end() {
    let f = tweedie(30.0);
    let mu = (-30.0f64).exp();
    assert_eq!(f.unit_deviance(mu, mu), 0.0);
    assert_eq!(f.unit_deviance_with::<LibmMath>(mu, mu), 0.0);
    for q in [0.5, 0.99, 1.0 - 1e-9, 1.0 + 1e-9, 2.0] {
        assert_eq!(f.unit_deviance(q * mu, mu), f64::INFINITY, "{q}");
    }
    for (p, y, mu) in [
        (1_000.0, 0.2, 0.3),
        (60.0, 0.5e-6, 1e-6),
        (30.0, 1e-20, 1e-20 * (1.0 + 1e-6)),
    ] {
        assert_eq!(tweedie(p).unit_deviance(y, mu), f64::INFINITY, "{p}");
    }
}

/// `(p, y, μ, d)`: `y` a part in 10⁷ and one in 10⁹ off the mean.
const BESIDE: [(f64, f64, f64, f64); 2] = [
    (12.0, 1.39999986e-31, 1.4e-31, 3.457_162_682_632_695_8e294),
    (1_000.0, 0.48999999951, 0.49, 1.528_664_745_164_587_8e291),
];

/// The end of the powers' range the deviance itself is inside: `y^(2−p)`
/// overflows, and what the difference leaves does not.
#[test]
fn a_tweedie_deviance_beside_the_mean_is_its_size_there() {
    for (p, y, mu, want) in BESIDE {
        let got = tweedie(p).unit_deviance(y, mu);
        assert!(
            (got / want - 1.0).abs() < 1e-6,
            "{p} {y:e} {mu:e}: {got:e} for {want:e}"
        );
    }
    // Inside the range the terms are summed as they always were.
    for (p, y, mu, want) in [
        (3.0, 1e-200, 1e-199, 8.1e199),
        (1.5, 1e-300, 1e300, 4e150),
        (2.5, 1e-250, 1.0, 2.666_666_666_666_666_6e125),
    ] {
        let got = tweedie(p).unit_deviance(y, mu);
        assert!(
            (got / want - 1.0).abs() < 1e-12,
            "{p} {y:e} {mu:e}: {got:e}"
        );
    }
}
