//! What `validate` refuses, and a step that is not finite.

use super::tests::rows;
use super::*;
use crate::OnlineModel;

fn cfg(k: usize, c: usize) -> MultinomialCfg {
    MultinomialCfg {
        n_features: k,
        n_classes: c,
        ..MultinomialCfg::default()
    }
}

/// `max_se` is above 0 or `inf`: 0, a negative and NaN are refused.
#[test]
fn max_se_is_above_zero() {
    for (max_se, ok) in [
        (f64::NAN, false),
        (-1.0, false),
        (0.0, false),
        (f64::MIN_POSITIVE, true),
        (f64::INFINITY, true),
    ] {
        let c = MultinomialCfg {
            max_se,
            ..cfg(2, 3)
        };
        assert_eq!(c.validate().is_ok(), ok, "{max_se}");
    }
}

/// The information alone may take up to the cap: a cap of its bytes is
/// taken, one byte under refused.
#[test]
fn the_information_fits_the_cap_at_its_bytes() {
    // Many classes of one feature: the information is past the start's need.
    let c = cfg(1, 40);
    let fixed = c.fixed_bytes();
    let at = |cap: u64| MultinomialCfg {
        max_state_bytes: Some(cap),
        ..c.clone()
    };
    at(fixed).validate().unwrap();
    let e = at(fixed - 1).validate().unwrap_err();
    assert!(e.contains("its information takes"), "{e}");
}

/// The start's buffer needs room for its first try's rows, 8 bytes a number:
/// the bytes for exactly that many are taken, one under refused, naming them.
#[test]
fn the_start_needs_room_for_its_first_try() {
    let c = cfg(20, 2);
    let first = u64::from(crate::refit_rule::first_check(c.n_frame(), u32::MAX));
    // 20 features, the class, the weight and the decay product a row.
    let need = 8 * 23 * first;
    assert!(c.fixed_bytes() < need);
    let at = |cap: u64| MultinomialCfg {
        max_state_bytes: Some(cap),
        ..c.clone()
    };
    at(need).validate().unwrap();
    let e = at(need - 1).validate().unwrap_err();
    assert!(e.contains(&format!("room for {first} rows")), "{e}");
    assert!(e.contains(&format!("{need} bytes")), "{e}");
}

/// A step that is not finite is undone, the coefficients left as they stood
/// before the row, and counted as a failed solve. The last step's prior gradient is
/// poisoned, which the row's gradient takes off.
#[test]
fn a_step_that_is_not_finite_is_undone_and_counted() {
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    let data = rows(
        5,
        3000,
        &[
            vec![0.5, 1.0, -0.5],
            vec![-0.3, -1.0, 0.8],
            vec![-0.2, 0.0, -0.3],
        ],
    );
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.started());
    let before = m.params.clone();
    let failures = m.solve_failures();
    for (n, (x, y)) in data.iter().enumerate().skip(1).take(2) {
        m.work.old = vec![f64::INFINITY; before.len()];
        m.step_fit(x, &[], *y, 1.0, 1.0, 0.0);
        assert_eq!(m.params, before, "step {n}");
        assert_eq!(m.solve_failures(), failures + n as u64, "step {n}");
    }
}
