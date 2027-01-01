//! `bank_tube`: the models that draw a tube, `pa` and `sgd` under
//! `epsilon_insensitive`, alone and as a wrapper's members, as 2.4.0 or a
//! release before it saved them. Those held no far target in the spread
//! `eps` is a multiple of, and judged by `outlier_threshold` the features of
//! such an `sgd` alone, whose intercept they started at the mean of its first
//! rows. The pins `eps_outlier_threshold`, `outlier_parts` and
//! `start_outlier_threshold` keep all three (PLAN 985). Schema 77's file is 2.4.0's own, written by its
//! released wheel; the current file is what this build saves of it. Two
//! groups are saved past their first rows, and a third is met after the save:
//! each then has a far target, after which the truth turns, and the third one
//! a far value of its other target among its first rows, which the mean takes.

use super::*;

const NAME: &str = "bank_tube";

/// The specs as their caller gives them, as in the released file.
fn specs() -> Vec<Spec> {
    specs_with("", "")
}

/// [`specs`] with `tube` in each table of a model that draws one, and `start`
/// in each `sgd`'s.
fn specs_with(tube: &str, start: &str) -> Vec<Spec> {
    let common = r#""targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 20.0, "group": "g", "weight": "w""#;
    let eps = format!(
        r#"{{"type": "sgd", "loss": "epsilon_insensitive", "eps": 0.1, "learning_rate": 0.05, "schedule": "constant"{tube}{start}}}"#
    );
    let pa = format!(r#"{{"type": "pa", "eps": 0.1{tube}}}"#);
    let bag = |base: &str| {
        format!(
            r#"{{"type": "online_bagging_regressor", "n_models": 2, "seed": 3, "base": {base}}}"#
        )
    };
    let judged = r#", "outlier_threshold": 5.0"#;
    [
        ("pa", pa.clone(), ""),
        ("eps", eps.clone(), ""),
        ("judged", eps.clone(), judged),
        ("bag", bag(&pa), ""),
        ("bag_eps", bag(&eps), judged),
    ]
    .iter()
    .map(|(name, model, more)| {
        let text = format!(r#"{{"name": "{name}", "model": {model}, {common}{more}}}"#);
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
    })
    .collect()
}

/// 2.4.0's file.
fn released() -> &'static Fixture {
    previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 77)
        .and_then(|(_, set)| set.iter().find(|f| f.name == NAME).copied())
        .expect("2.4.0's file")
}

/// What this build saves of 2.4.0's file, and that file's rows.
pub(super) fn first() -> (Vec<u8>, DataFrame) {
    let bank = Bank::load_bytes(&unhex(released().state), Some(&specs())).unwrap();
    (bank.save_bytes().unwrap(), from_ipc(released().input))
}

pub(super) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}

/// Each leaf of a saved bank whose path ends in `.key`, or is under it.
fn under(bytes: &[u8], key: &str) -> Vec<(String, rmpv::Value)> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let (ends, holds) = (format!(".{key}"), format!(".{key}."));
    all.into_iter()
        .filter(|(p, _)| p.ends_with(&ends) || p.contains(&holds))
        .collect()
}

/// 2.4.0 wrote no word of these rules. The load pins them, under the caller's
/// specs and under none, and says so; the bytes saved are the current file's.
/// The bank then gives 2.4.0's own rows, the group it first met after the
/// load among them, and no model of it holds a first row or a repeat. Where
/// the caller gives the file's two `inf`s itself, the rows are the same.
#[test]
fn a_released_banks_tubes_go_on_with_no_far_target_held() {
    if regenerating() {
        return;
    }
    let bytes = unhex(released().state);
    for key in [
        "eps_outlier_threshold",
        "start_outlier_threshold",
        "outlier_parts",
    ] {
        assert!(under(&bytes, key).is_empty(), "{key}");
    }
    let current = frozen::ALL.iter().find(|c| c.name == NAME).unwrap();
    let want = from_ipc(released().output[0].1);
    let told = specs_with(
        r#", "eps_outlier_threshold": "inf""#,
        r#", "start_outlier_threshold": "inf""#,
    );
    for (i, given) in [Some(specs()), None, Some(told)].into_iter().enumerate() {
        let mut bank = Bank::load_bytes(&bytes, given.as_deref()).unwrap();
        let said = bank.take_notices();
        let of = |word: &str| said.iter().filter(|n| n.contains(word)).count();
        let pinned = if i < 2 { 5 } else { 0 };
        let goes_on = of(r#"eps_outlier_threshold goes on at "inf""#);
        assert_eq!(goes_on, pinned, "{said:#?}");
        let pinned = if i < 2 { 3 } else { 0 };
        let goes_on = of(r#"start_outlier_threshold goes on at "inf""#);
        assert_eq!(goes_on, pinned, "{said:#?}");
        assert_eq!(of("judging the features alone"), 2, "{said:#?}");
        if i < 2 {
            assert!(bank.save_bytes().unwrap() == unhex(current.state), "{i}");
        }
        let input = from_ipc(released().input);
        let cols = bank.fit_predict(&input).unwrap();
        let got = DataFrame::new(input.height(), cols).unwrap();
        if released().writer == writer() {
            assert!(got.equals_missing(&want), "{i}");
        }
        let after = bank.save_bytes().unwrap();
        for key in ["young_spread", "repeats", "start"] {
            assert!(under(&after, key).is_empty(), "{i}: {key}");
        }
    }
}

/// A new bank of the specs takes the present rules: it pins the default, and
/// nothing of `outlier_threshold`; its models say nothing of the setting and
/// hold what they need to hold a far target.
#[test]
fn a_new_banks_tubes_hold_a_far_target() {
    let mut new = Bank::new(specs()).unwrap();
    new.fit_predict(&from_ipc(released().input)).unwrap();
    let bytes = new.save_bytes().unwrap();
    let says = under(&bytes, "eps_outlier_threshold");
    assert_eq!(says.len(), 5, "{says:?}");
    for (path, v) in says {
        assert!(path.contains(".pinned."), "{path}");
        let usual = rheon_polars::rheon_core::EPS_OUTLIER_THRESHOLD;
        assert_eq!(v.as_f64(), Some(usual), "{path}");
    }
    let says = under(&bytes, "start_outlier_threshold");
    assert_eq!(says.len(), 3, "{says:?}");
    for (path, v) in says {
        assert!(path.contains(".pinned."), "{path}");
        let usual = rheon_polars::rheon_core::SGD_START_OUTLIER_THRESHOLD;
        assert_eq!(v.as_f64(), Some(usual), "{path}");
    }
    assert!(under(&bytes, "outlier_parts").is_empty());
    assert!(!under(&bytes, "repeats").is_empty());
}
