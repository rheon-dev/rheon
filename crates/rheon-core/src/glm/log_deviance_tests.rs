//! The Tweedie deviance read from its Fisher weight under the log link
//! (PLAN 1118), over the range of the doubles: [`Family::unit_deviance`]'s
//! values, and the true ones, wherever the weight is one a row is given.

use super::*;
use crate::Family;
use crate::family::range_tests::TRUE;

fn tweedie(power: f64) -> Family {
    Family {
        family: GlmFamily::Tweedie,
        link: GlmLink::Log,
        power,
    }
}

/// The weight `μ^(2−p)`, `None` where [`Family::fisher_weight`] gives none.
fn weight(p: f64, mu: f64) -> Option<f64> {
    let w = mu.powf(2.0 - p);
    (w > 0.0 && w.is_finite()).then_some(w)
}

fn plain(p: f64, y: f64, mu: f64, w: f64) -> f64 {
    let a = y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p));
    2.0 * (a - y * (w / mu) / (1.0 - p) + w / (2.0 - p))
}

/// `(p, y, μ, d)` beside [`TRUE`], from mpmath at 1,100 digits: means whose
/// weight or `μ^(1−p)` is below the normal doubles or past them, and
/// targets of 0.
#[rustfmt::skip]
const MORE: &[(f64, f64, f64, f64)] = &[
    (1.001, 0.9, 5e-324, 1_987.480_506_384_028),
    (1.001, 1e20, 5e-324, 2.298_627_549_725_668_8e23),
    (1.001, 1e308, 1.0, f64::INFINITY),
    (1.99, 0.0, 5e-324, 0.116_941_279_747_941_37),
    (25.0, 1e-5, 1e-13, 8.333_333_246_376_806e305),
    (25.0, 1e308, 0.9, 1.044_716_676_823_903_2e308),
    (1e308, 0.9, 1.0, f64::INFINITY),
];

#[test]
fn the_deviance_from_the_weight_is_the_true_one() {
    let (mut off, mut read) = (Vec::new(), 0);
    for &(p, y, mu, want) in TRUE.iter().chain(MORE) {
        let Some(w) = weight(p, mu) else { continue };
        read += 1;
        let got = log_link_unit_deviance(&tweedie(p), y, mu, w);
        if got != want && ((got / want - 1.0).abs() >= 1e-12 || !got.is_finite()) {
            off.push(format!("{p} {y:e} {mu:e}: {got:e} for {want:e}"));
        }
    }
    assert!(read > MORE.len() + 10, "{read}");
    assert!(off.is_empty(), "{off:#?}");
}

/// It is [`Family::unit_deviance`]'s over the whole grid, to the plain sum's
/// own rounding: a part in 10¹² of its largest term.
#[test]
fn the_deviance_from_the_weight_is_the_familys() {
    let at = [
        5e-324,
        1e-310,
        f64::MIN_POSITIVE,
        1e-160,
        1.4e-31,
        1e-13,
        1e-5,
        0.9,
        1.0,
        1.0001,
        2.5,
        1e13,
        1e20,
        1e160,
        1e308,
    ];
    for p in [1.001, 1.5, 1.99, 2.01, 3.0, 12.0, 1e3, 1e154, 1e308] {
        for y in at.into_iter().chain((p < 2.0).then_some(0.0)) {
            for mu in at {
                let Some(w) = weight(p, mu) else { continue };
                let fam = tweedie(p);
                let got = log_link_unit_deviance(&fam, y, mu, w);
                let want = fam.unit_deviance(y, mu);
                let top = w / (2.0 - p).abs() + y * (w / mu) / (p - 1.0);
                assert!(
                    got == want || (got - want).abs() <= 1e-12 * (want.abs() + top),
                    "{p} {y:e} {mu:e}: {got:e} for {want:e}"
                );
            }
        }
    }
}

/// The plain sum's bits where its terms are ordinary, down to a `μ^(1−p)`
/// of the least normal double (`p = 3`, `μ = 2^511`), and the family's one
/// double further.
#[test]
fn the_deviance_from_the_weight_keeps_its_bits_inside_the_doubles() {
    for p in [1.001, 1.5, 1.99, 2.01, 3.0, 12.0] {
        for y in [1e-20, 0.3, 1.0, 7.0, 1e15] {
            for mu in [1e-13, 0.4, 1.0, 1.1, 1e10] {
                let w = weight(p, mu).unwrap();
                let got = log_link_unit_deviance(&tweedie(p), y, mu, w);
                let want = plain(p, y, mu, w);
                assert_eq!(got.to_bits(), want.to_bits(), "{p} {y:e} {mu:e}");
            }
        }
    }
    let (p, at) = (3.0, 2f64.powi(511));
    let read = |y, mu| log_link_unit_deviance(&tweedie(p), y, mu, weight(p, mu).unwrap());
    let mut told = 0;
    for y in [1e153, 1e155, 1e160, 1e200, 1e250, 1e300, 1e308] {
        assert_eq!(
            read(y, at),
            plain(p, y, at, weight(p, at).unwrap()),
            "{y:e}"
        );
        let past = at.next_up();
        assert_eq!(read(y, past), tweedie(p).unit_deviance(y, past), "{y:e}");
        told += usize::from(read(y, past) != plain(p, y, past, weight(p, past).unwrap()));
    }
    assert!(told > 0);
}
