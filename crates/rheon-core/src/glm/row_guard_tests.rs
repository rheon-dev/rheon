//! Which proximal guard a learned row takes, when it replaces the Fisher step,
//! and when a target's history is shorter than one row.

use super::*;

fn fam(family: GlmFamily, link: GlmLink) -> Family {
    Family {
        family,
        link,
        power: 0.5,
    }
}

fn guard(family: GlmFamily, link: GlmLink) -> Option<RowGuard> {
    let fam = fam(family, link);
    let eta = 0.4;
    let wk = fam.working(eta, 1.0).expect("a mean in range");
    RowGuard::for_row(&fam, &wk, 1.0, 1.0, 1.0)
}

/// The log link takes the power-variance guard but for the negative binomial,
/// whose guard is its own and only under the log link; the binomial takes its
/// guard under its three sigmoid links; every other combination has none.
#[test]
fn each_family_and_link_has_its_own_guard() {
    use GlmFamily as F;
    use GlmLink as L;
    for f in [F::Poisson, F::Gamma, F::Tweedie] {
        assert!(
            matches!(guard(f, L::Log), Some(RowGuard::LogPower(_))),
            "{f:?}"
        );
    }
    assert!(matches!(
        guard(F::NegativeBinomial, L::Log),
        Some(RowGuard::NegativeBinomial { .. })
    ));
    for l in [L::Logit, L::Probit, L::CLogLog] {
        assert!(
            matches!(guard(F::Binomial, l), Some(RowGuard::Binomial { .. })),
            "{l:?}"
        );
    }
    for (f, l) in [
        (F::NegativeBinomial, L::Identity),
        (F::Binomial, L::Identity),
        (F::Poisson, L::Identity),
        (F::Gamma, L::Inverse),
    ] {
        assert!(guard(f, l).is_none(), "{f:?} {l:?}");
    }
}

/// The negative binomial's guard replaces the step only on an upward row that
/// moves up: a row at or below the mean, or a step that does not move up, is
/// left to the Fisher step.
#[test]
fn the_negative_binomial_guard_replaces_only_an_upward_step() {
    let mu = 2.0;
    let row = |y: f64| RowGuard::NegativeBinomial {
        eta: f64::ln(mu),
        mu,
        y,
        w: 1.0,
        alpha: 0.5,
    };
    let (qp, c) = (0.2, 0.3);
    assert!(row(50.0).scale(1.0, false, 1.0, qp, c).is_some());
    for (y, moved) in [(50.0, 0.0), (50.0, -1.0), (mu, 1.0), (1.0, 1.0)] {
        assert!(
            row(y).scale(moved, false, 1.0, qp, c).is_none(),
            "y {y} moved {moved}"
        );
    }
}

/// A history is shorter than one row when its aged weight is under the row's
/// weight and under one of the target's own rows, and the features have some
/// spread.
#[test]
fn a_history_is_short_under_the_row_and_under_one_of_its_rows_with_some_spread() {
    let mut m = Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 1,
        ..super::tests::cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    // The targets' rows weigh 2 on average.
    m.own_size = vec![2.0];
    m.x_square = vec![0.0, 3.0];
    let mut short = |held: f64, lam: f64, weight: f64| {
        m.x_weight = vec![held];
        m.short_history(0, lam, weight)
    };
    // Aged to 1: under the row's 3 and under the mean row's 2.
    assert!(short(2.0, 0.5, 3.0));
    // Aged to the row's own weight: not under it.
    assert!(!short(2.0, 0.5, 1.0));
    // Aged past the row.
    assert!(!short(2.0, 0.5, 0.5));
    // Aged to the mean row's weight: not under it.
    assert!(!short(4.0, 0.5, 3.0));
    // Aged past the mean row's weight, under the row's.
    assert!(!short(6.0, 0.5, 4.0));
    m.x_square = vec![0.0, 0.0];
    m.x_weight = vec![2.0];
    assert!(!m.short_history(0, 0.5, 3.0));
}

/// A late row's age is held for the next step, with its clock.
#[test]
fn a_late_rows_age_is_held_for_the_next_step() {
    let mut m = Glm::new(super::tests::cfg_of(GlmFamily::Poisson, 2, 0)).unwrap();
    OnlineModel::hold_row_age(&mut m, 0.5, 2.0);
    assert_eq!(m.row_age.take_both(), Some((0.5, 2.0)));
}
