//! A row's categories and the prior that reads them.

use super::*;

/// A middle class whose two thresholds sit in one tail takes its probability
/// from that tail's two values, wherever `η` is, so that it keeps its digits.
/// `P = F(u_b) − F(u_a)` with `u = θ − η`: at `u = (−44, −39)` it is
/// `e^−39 (1 − e^−5)` to the doubles (`F(u) = e^u` less `e^2u`, a `1e-17`
/// part), and `(39, 44)` is its mirror image. `1 − F(u_a) − S(u_b)` there
/// is no digit of it.
#[test]
fn a_class_between_two_thresholds_in_one_tail_keeps_its_digits() {
    let want = -39.0 + (-(-5.0_f64).exp()).ln_1p();
    for (theta, eta) in [([-45.0, -40.0], -1.0), ([40.0, 45.0], 1.0)] {
        let mut cats = Cats::default();
        cats.eval(OrdinalLink::Logit, &theta, eta);
        assert!(
            (cats.logp[1] - want).abs() < 1e-13,
            "{theta:?} {eta}: {} {want}",
            cats.logp[1]
        );
    }
}

/// A prior that holds no class (no top-up) is its ridge alone: it reads no
/// categories at the mean row.
#[test]
fn a_prior_holding_no_class_reads_no_categories() {
    let prior = Prior {
        kappa: &[0.0, 0.0, 0.0],
        rows: 5.0,
        mean: &[1.0],
        offset: 0.0,
        ridge: &[3.0],
        age: 0.5,
    };
    let mut cats = Cats::default();
    let got = prior.log(OrdinalLink::Logit, &[-1.0, 1.0], &[2.0], &mut cats);
    assert_eq!(got, -3.0);
    assert!(cats.logp.is_empty() && cats.p.is_empty(), "{cats:?}");
}
