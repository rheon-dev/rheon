//! `restart.rs`'s two tests of a history: the line itself and a model that
//! has none.

use super::*;

/// The line is strict: a history of exactly one row, or of exactly the
/// row's own weight, is not forgotten.
#[test]
fn a_history_on_the_line_is_kept() {
    assert!(forgotten(0.5, 1.0, 1.0));
    assert!(!forgotten(1.0, 1.0, 5.0));
    assert!(!forgotten(1.0, 5.0, 1.0));
    assert!(!forgotten(f64::NAN, 1.0, 1.0));
}

fn model() -> Multinomial {
    Multinomial::new(MultinomialCfg {
        n_features: 2,
        n_classes: 3,
        decay: Decay::Halflife(20.0),
        ..MultinomialCfg::default()
    })
    .unwrap()
}

/// A model as new has no history to forget, whatever its tries: a row on it
/// restarts nothing.
#[test]
fn a_model_as_new_does_not_restart() {
    let mut m = model();
    m.start.tried = 1;
    assert!(!m.forgets(1.0, 1.0));
    m.step(&[0.3, -1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.restarts(), 0);
}

/// Coefficients outlive their weight: where a gap under null labels has
/// taken the weight and the information to 0, the next row still restarts
/// the fit they make.
#[test]
fn a_fit_whose_weight_is_gone_restarts() {
    let mut m = model();
    let row = |i: u32| {
        let a = (f64::from(i) * 0.618_034).fract() - 0.5;
        let b = (f64::from(i) * 0.414_214).fract() - 0.5;
        let class = (i * 7 + i / 3) % 3;
        ([a, b], f64::from(class))
    };
    for i in 0..600 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started());
    m.step(&[0.0, 0.0], &[None], 1e7, 1.0);
    assert_eq!(m.w_label, 0.0);
    assert!(m.params.iter().any(|&b| b != 0.0));
    let (x, y) = row(600);
    m.step(&x, &[Some(y)], 1.0, 1.0);
    assert_eq!(m.restarts(), 1);
}
