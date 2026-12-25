//! The gate's sum at the stream's shares where a cumulative share rounds to
//! 1, or is as near 0: a class that no row has taken, at either end.

use super::*;
use crate::class_risk::ClassSeGate;

/// The factor at a tail of `t`: `(t, probit, cloglog with t above, cloglog
/// with t below)`, computed outside the crate at 60 digits.
const TAILS: [(f64, f64, f64, f64); 6] = [
    (
        1e-3,
        3.370_460_537_601_592,
        6.914_669_948_931_068,
        1.000_500_333_583_533_5,
    ),
    (
        1e-12,
        7.171_402_473_721_528,
        27.631_021_115_956_18,
        1.000_000_000_000_5,
    ),
    (1e-17, 8.608_468_092_607_857, 39.143_946_580_898_78, 1.0),
    (1e-40, 13.385_222_613_851_773, 92.103_403_719_761_83, 1.0),
    (1e-300, 37.074_049_776_735_23, 690.775_527_898_213_7, 1.0),
    (
        f64::MIN_POSITIVE,
        37.545_994_506_669_41,
        708.396_418_532_264_1,
        1.0,
    ),
];

#[test]
fn the_links_factor_keeps_its_digits_at_either_end() {
    let near = |got: f64, want: f64, what: &str| {
        assert!((got / want - 1.0).abs() < 1e-10, "{what}: {got} for {want}");
    };
    for (t, probit, above, below) in TAILS {
        let rest = 1.0 - t;
        for (f, s) in [(t, rest), (rest, t)] {
            near(
                pairs::link_factor(OrdinalLink::Probit, f, s),
                probit,
                &format!("probit {f:e}"),
            );
            assert_eq!(pairs::link_factor(OrdinalLink::Logit, f, s), 1.0);
        }
        near(
            pairs::link_factor(OrdinalLink::Cloglog, rest, t),
            above,
            &format!("cloglog S {t:e}"),
        );
        near(
            pairs::link_factor(OrdinalLink::Cloglog, t, rest),
            below,
            &format!("cloglog F {t:e}"),
        );
    }
    // A share under the least normal double, 0 with it, reads as that one.
    for t in [0.0, 5e-324, 1e-310] {
        for link in [OrdinalLink::Probit, OrdinalLink::Cloglog] {
            for (at, least) in [
                ((t, 1.0), (f64::MIN_POSITIVE, 1.0)),
                ((1.0, t), (1.0, f64::MIN_POSITIVE)),
            ] {
                let got = pairs::link_factor(link, at.0, at.1);
                assert_eq!(
                    got,
                    pairs::link_factor(link, least.0, least.1),
                    "{link:?} {at:?}"
                );
                assert!(got.is_finite());
            }
        }
    }
}

/// The two forms meet where the shares are even, and the ratios take the
/// share above each cut from the classes above it.
#[test]
fn each_cut_reads_the_shares_on_its_two_sides() {
    let shares = [0.3, 0.7 - 1e-20 - 1e-30, 1e-20, 1e-30];
    for link in [OrdinalLink::Probit, OrdinalLink::Cloglog] {
        let mut cats = Cats::default();
        cats.eval(link, &[-0.4, 0.8, 1.5], 0.1);
        let mut got = pairs::ShareRatios::default();
        got.read(link, &cats, &shares);
        for (j, (f, s)) in [(0.3, 0.7), (1.0, 1e-20 + 1e-30), (1.0, 1e-30)]
            .into_iter()
            .enumerate()
        {
            let k = pairs::link_factor(link, f, s);
            let fs = cats.lf[j] + cats.ls[j];
            for (got, p) in [(got.hi[j], cats.logp[j]), (got.lo[j + 1], cats.logp[j + 1])] {
                let want = k * (fs - p).exp();
                assert!(
                    (got / want - 1.0).abs() < 1e-14,
                    "{link:?} {j}: {got} for {want}"
                );
            }
        }
        assert_eq!((got.lo[0], got.hi[3]), (0.0, 0.0));
        let at = |e: f64| pairs::link_factor(link, 0.5 - e, 0.5 + e);
        assert!((at(1e-12) - at(-1e-12)).abs() < 1e-11, "{link:?}");
    }
}

/// 400 rows of three classes, `skip` (the lowest or the highest) never taken,
/// then the probabilities at `at`.
fn served(link: OrdinalLink, gate: ClassSeGate, ridge: f64, skip: usize, at: f64) -> Vec<f64> {
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 1,
        n_classes: 3,
        link,
        ridge,
        se_gate: gate,
        decay: Decay::Halflife(f64::INFINITY),
        ..OrdinalCfg::default()
    })
    .unwrap();
    for i in 0..400usize {
        let x = ((7 * i) % 11) as f64 / 5.0 - 1.0;
        let y = usize::from(i.is_multiple_of(3) != (x > 0.0)) + usize::from(skip == 0);
        m.step(&[x], &[Some(y as f64)], f64::from(u8::from(i > 0)), 1.0);
    }
    m.predict(&[at], 1.0).pred
}

/// A class that no row has taken leaves the others' probabilities served
/// where the gate that reads the row alone serves them, as under the logit:
/// at ridges of 1e-13 and 1e-14 the top class's share is about the rounding
/// of the rest's or under it. (Under the cloglog the row's own risk beside
/// such a class withholds the rows nearer the cuts, in either gate.)
#[test]
fn a_class_never_taken_does_not_withhold_the_others() {
    let small = [1e-6, 1e-10, 1e-13, 1e-14];
    for (link, skip, at, ridges) in [
        (OrdinalLink::Logit, 2, 0.4, &small[..]),
        (OrdinalLink::Probit, 2, 0.4, &small[..]),
        (OrdinalLink::Cloglog, 2, 1.0, &small[..]),
        (OrdinalLink::Logit, 0, 0.4, &[1e-6, 1e-8]),
        (OrdinalLink::Probit, 0, 0.4, &[1e-6, 1e-8]),
        (OrdinalLink::Cloglog, 0, 0.4, &[1e-6, 1e-8]),
    ] {
        for &ridge in ridges {
            let want = served(link, ClassSeGate::Probability, ridge, skip, at);
            let got = served(link, ClassSeGate::LogOdds, ridge, skip, at);
            assert!(
                want.iter().all(|p| p.is_finite()),
                "{link:?} {skip} {ridge:e}: {want:?}"
            );
            assert_eq!(got, want, "{link:?} {skip} {ridge:e}");
        }
    }
}
