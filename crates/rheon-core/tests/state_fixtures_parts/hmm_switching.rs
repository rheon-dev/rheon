//! `hmm`'s Markov-switching regression forms (PLAN 806): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap for a source file.

use super::*;

/// The regression's state, written non-empty in each form it takes: with
/// the online EM's statistics (of the emissions, `rho_e`, and of the
/// transitions, `rho_t`), the lag ring and the target's shift where learned,
/// and the coefficients, variances and lags alone where they are given.
#[test]
fn the_switching_regression_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let filled = |v: Option<&rmpv::Value>| match v {
        Some(rmpv::Value::Array(a)) => !a.is_empty() && a.iter().all(|x| !x.is_nil()),
        Some(rmpv::Value::Nil) | None => false,
        Some(_) => true,
    };
    let learned = decoded("hmm_switching");
    let sw = at(&learned, &["model", "Hmm", "extras", "switching"]).expect("switching");
    for key in [
        "coef", "var", "centre", "psi", "rho_e", "folds", "origin", "rho_t", "lags", "y0",
        "own_size",
    ] {
        assert!(filled(at(sw, &[key])), "hmm_switching: {key}");
    }
    let given = decoded("hmm_switching_given");
    let sw = at(&given, &["model", "Hmm", "extras", "switching"]).expect("switching");
    for key in ["coef", "var", "lags"] {
        assert!(filled(at(sw, &[key])), "hmm_switching_given: {key}");
    }
    for key in ["rho_e", "folds", "origin", "rho_t", "own_size"] {
        assert!(
            !filled(at(sw, &[key])),
            "hmm_switching_given: {key} kept unlearned"
        );
    }
}
