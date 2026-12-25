//! What each family and link pair reads, held to its definition.
//!
//! The Fisher weight is `W = (dμ/dη)² / V(μ)`, the working response
//! `z = η + (y − μ) g'(μ)`, and the links a family takes are its own, with the
//! identity link added for the inverse Gaussian (the Tweedie family at
//! `var_power = 3`) and for no other pair. Where a pair has a closed form, it
//! is the form a general evaluation would lose digits against, so the tests
//! stand where the two differ.

use super::*;

fn fam(family: GlmFamily, link: GlmLink, power: f64) -> Family {
    Family::new("glm", family, link, power).unwrap()
}

/// Every pair `check` accepts, at a power that is neither 1 nor 0.
fn accepted() -> Vec<Family> {
    use GlmFamily::*;
    use GlmLink::*;
    [
        (Poisson, Log, 0.0),
        (Poisson, Identity, 0.0),
        (Poisson, Sqrt, 0.0),
        (Gamma, Log, 0.0),
        (Gamma, Inverse, 0.0),
        (Gamma, Identity, 0.0),
        (Binomial, Logit, 0.0),
        (Binomial, Probit, 0.0),
        (Binomial, CLogLog, 0.0),
        (Binomial, Identity, 0.0),
        (Tweedie, Log, 1.5),
        (Tweedie, Power, 1.5),
        (Tweedie, Identity, 3.0),
        (NegativeBinomial, Log, 0.7),
        (NegativeBinomial, Identity, 0.7),
    ]
    .into_iter()
    .map(|(f, l, p)| fam(f, l, p))
    .collect()
}

/// Many linear predictors inside `f`'s domain, away from every clip.
fn etas(f: &Family) -> Vec<f64> {
    (1..400)
        .map(|k| {
            let u = f64::from(k) / 400.0;
            match f.link {
                GlmLink::Log | GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog => 4.0 * u - 2.0,
                GlmLink::Identity if f.family == GlmFamily::Binomial => u,
                _ => 0.05 + 3.0 * u,
            }
        })
        .collect()
}

/// `μ`, `dμ/dη` and `V(μ)` at `η`, written from the definitions of each link
/// and variance (the table in the module docs), sharing no code with them.
fn by_definition(f: &Family, eta: f64) -> (f64, f64, f64) {
    let (mu, dmu) = match f.link {
        GlmLink::Log => (eta.exp(), eta.exp()),
        GlmLink::Logit => {
            let mu = 1.0 / (1.0 + (-eta).exp());
            (mu, mu * (1.0 - mu))
        }
        GlmLink::Probit => (
            0.5 * libm::erfc(-eta / 2f64.sqrt()),
            (-0.5 * eta * eta).exp() / (2.0 * std::f64::consts::PI).sqrt(),
        ),
        GlmLink::CLogLog => (1.0 - (-eta.exp()).exp(), eta.exp() * (-eta.exp()).exp()),
        GlmLink::Inverse => (eta.powi(-1), -eta.powi(-2)),
        GlmLink::Power => {
            // `η = μ^(1−p)`, so `μ = η^(1/(1−p))`.
            let k = 1.0 / (1.0 - f.power);
            (eta.powf(k), k * eta.powf(k - 1.0))
        }
        GlmLink::Identity => (eta, 1.0),
        GlmLink::Sqrt => (eta.powi(2), 2.0 * eta),
    };
    let v = match f.family {
        GlmFamily::Poisson => mu,
        GlmFamily::Gamma => mu.powi(2),
        GlmFamily::Binomial => mu * (1.0 - mu),
        GlmFamily::Tweedie => mu.powf(f.power),
        GlmFamily::NegativeBinomial => mu + f.power * mu.powi(2),
    };
    (mu, dmu, v)
}

/// The identity link joins a family's own links for the inverse Gaussian
/// alone: the Tweedie family at exactly `var_power = 3`. Another power, or
/// another family whose `power` slot happens to hold 3 (the negative
/// binomial's `α = 3`), leaves the family's list as it is.
#[test]
fn the_identity_link_is_added_for_the_inverse_gaussian_alone() {
    let with_identity: &[GlmLink] = &[GlmLink::Log, GlmLink::Power, GlmLink::Identity];
    for family in [
        GlmFamily::Poisson,
        GlmFamily::Gamma,
        GlmFamily::Binomial,
        GlmFamily::Tweedie,
        GlmFamily::NegativeBinomial,
    ] {
        for power in [1.5, 2.5, 3.0, 0.0] {
            // `allowed_links` reads the family as built, checked or not.
            let f = Family {
                family,
                link: family.default_link(),
                power,
            };
            let want = if family == GlmFamily::Tweedie && power == 3.0 {
                with_identity
            } else {
                family.links()
            };
            assert_eq!(f.allowed_links(), want, "{family:?} at {power}");
        }
    }
    assert_eq!(
        GlmFamily::Tweedie.links(),
        &[GlmLink::Log, GlmLink::Power],
        "the premise: identity is not among the Tweedie family's own"
    );
}

/// `W = (dμ/dη)² / V(μ)` for every pair `check` accepts. Both sides round a
/// few times over `exp`, `powf` and the divisions, and the binomial's `1 − μ`
/// at `|η| ≤ 2` costs under a digit, so 1e-12 relative covers it.
#[test]
fn the_fisher_weight_is_the_definitions_for_every_pair() {
    for f in accepted() {
        for eta in etas(&f) {
            let (_, dmu, v) = by_definition(&f, eta);
            let want = dmu * dmu / v;
            let got = f.fisher_weight(eta).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "{f:?} at {eta}: {got} vs {want}"
            );
        }
    }
}

/// `fisher_weight` is documented to be `working`'s weight to the bit, so a
/// model that reads one without a target and one with it sees one number.
/// The closed forms round differently from the general `1/(g'² V)`, so the
/// contract holds only while both read the same form.
#[test]
fn the_fisher_weight_is_the_working_weight_to_the_bit() {
    for f in accepted() {
        for eta in etas(&f) {
            let w = f.fisher_weight(eta).unwrap();
            let wk = f.working(eta, 0.4).unwrap();
            assert_eq!(
                w.to_bits(),
                wk.w.to_bits(),
                "{f:?} at {eta}: {w} vs {}",
                wk.w
            );
        }
    }
}

/// The square-root link's Poisson weight is `1/(g'² V) = 1/((1/(4μ)) μ) = 4`
/// at every `η` that gives a mean, a subnormal one included (`η = 1e-160`,
/// `μ = 1e-320`), where `g'²` alone is past the largest double.
#[test]
fn the_square_root_poisson_weight_is_four_wherever_there_is_a_mean() {
    let f = fam(GlmFamily::Poisson, GlmLink::Sqrt, 0.0);
    for eta in [1e-160, 1e-3, 0.3, 1.0, 7.0, 1e150] {
        assert!(f.mean(eta).is_some(), "the premise: a mean at {eta}");
        assert_eq!(f.fisher_weight(eta), Some(4.0), "at {eta}");
        assert_eq!(f.working(eta, 2.0).map(|w| w.w), Some(4.0), "at {eta}");
    }
}

/// Under the identity link `g' = 1` and `η = μ`, so `z = η + (y − μ) = y`:
/// the response is the target itself, to the bit. Summing it as `η + (y − μ)`
/// loses `y` where `μ` dwarfs it (`μ = 1e16`, `y = 1`), or, for a proportion,
/// where `y` is below `μ`'s last bit (`μ = 1/2`, `y = 1e-20`).
#[test]
fn the_identity_links_working_response_is_the_target() {
    for f in [
        fam(GlmFamily::Poisson, GlmLink::Identity, 0.0),
        fam(GlmFamily::Gamma, GlmLink::Identity, 0.0),
        fam(GlmFamily::NegativeBinomial, GlmLink::Identity, 0.7),
        fam(GlmFamily::Tweedie, GlmLink::Identity, 3.0),
        fam(GlmFamily::Binomial, GlmLink::Identity, 0.0),
    ] {
        let (eta, y): (f64, f64) = if f.family == GlmFamily::Binomial {
            (0.5, 1e-20)
        } else {
            (1e16, 1.0)
        };
        assert_ne!(
            (eta + (y - eta)).to_bits(),
            y.to_bits(),
            "the premise: summing through η loses y"
        );
        let wk = f.working(eta, y).unwrap();
        assert_eq!(wk.z.to_bits(), y.to_bits(), "{f:?}: z {}", wk.z);
    }
}

/// The inverse Gaussian's closed forms under the identity link are for
/// `var_power = 3` alone. A Tweedie pair at another power with that link,
/// which `check` refuses, gets the general form at its own power: at `p =
/// 1.5` and `μ = 4`, `V = 4^1.5 = 8`, `W = 1/8` and the score `(y − μ)/8`.
#[test]
fn an_identity_pair_below_power_three_is_not_read_as_the_inverse_gaussian() {
    let f = Family {
        family: GlmFamily::Tweedie,
        link: GlmLink::Identity,
        power: 1.5,
    };
    assert!(f.check("glm").is_err(), "the premise: refused by check");
    assert_eq!(f.fisher_weight(4.0), Some(0.125));
    let wk = f.working(4.0, 6.0).unwrap();
    assert_eq!((wk.w, wk.z, wk.score), (0.125, 6.0, 0.25));
}
