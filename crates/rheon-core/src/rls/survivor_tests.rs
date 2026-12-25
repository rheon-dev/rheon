//! What `cargo mutants` found untested in `rls.rs`: the rounding in the
//! floor on one step's decay, its cheap test, and the `min_weight` floor read at
//! Kish's size.

use super::*;
use crate::OnlineModel;

/// A difference under `2⁻⁴⁰` of the rows held is rounding, and the step
/// keeps its own decay; a larger one is floored. Four rows held, a floor of
/// one row, and decays that leave `1 − 2⁻³⁹` and `1 − 2⁻³⁷` rows.
#[test]
fn a_difference_under_the_rounding_of_the_rows_held_is_not_floored() {
    let p = |e: f64| e.exp2();
    let lam = 0.25 - p(-41.0);
    assert_eq!(floored_decay(lam, 4.0, 1.0, 3.0), lam);
    assert_eq!(floored_decay(0.25 - p(-39.0), 4.0, 1.0, 3.0), 0.25);
}

/// Where the floor reads Kish's size, a row of weight 10 counts as one row:
/// three rows of equal weight meet a floor of 2.5 and two do not, though the
/// weight after one row is already past it.
#[test]
fn a_floor_read_at_kishs_size_counts_rows_not_weight() {
    let mut m = Rls::new(RlsCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        delta: 1.0,
        coef_prior: None,
        min_weight: 2.5,
        constraints: None,
    })
    .unwrap();
    m.set_min_weight_kish(true);
    let mut served = Vec::new();
    for i in 0..5 {
        let x = f64::from(i);
        let pred = m.step(&[x], &[Some(1.0 + 2.0 * x)], 1.0, 10.0).pred[0];
        served.push(!pred.is_nan());
    }
    assert_eq!(served, [false, false, false, true, true]);
    let mut kish = Vec::new();
    assert!(m.target_kish_into(&mut kish));
    assert_eq!(kish, [5.0]);
}

/// A step that leaves the fit a quarter row a free coefficient is decided by
/// two products and a compare: the floor's arithmetic, the Kish size among
/// it, is read only by a step that may cross it. No step of an undecayed fit
/// reads it, nor any step of a fit past its first rows; a long gap does.
#[test]
fn a_step_that_keeps_its_rows_does_not_read_the_floor() {
    let read = || FLOORS_READ.with(std::cell::Cell::get);
    for halflife in [f64::INFINITY, 50.0] {
        let mut m = Rls::new(RlsCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(halflife),
            delta: 1.0,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        })
        .unwrap();
        let row = |i: i32| [f64::from(i % 7), f64::from(i % 5)];
        let before = read();
        for i in 0..20 {
            m.step(&row(i), &[Some(f64::from(i))], 1.0, 1.0);
        }
        if halflife == f64::INFINITY {
            assert_eq!(read(), before, "an undecayed fit");
        }
        let before = read();
        for i in 20..60 {
            m.step(&row(i), &[Some(f64::from(i))], 1.0, 1.0);
        }
        assert_eq!(read(), before, "half-life {halflife}");
        m.step(&row(60), &[Some(1.0)], 1e4, 1.0);
        assert_eq!(read() - before, usize::from(halflife.is_finite()));
    }
}
