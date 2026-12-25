//! The forms of `fm`'s layout (PLAN 813), each frozen non-empty by some
//! fixture: the latents of the plain machine and of the field-aware one
//! (`fields`), the features' moments with the centres and without, the
//! targets' spreads and their absence under the logistic loss, the Kish sums
//! the default floor keeps, each target's own size of the weights, and the
//! coefficients in each of their two units, a feature's own once its scale is
//! known and its standard deviations until then. Kept apart from
//! `state_fixtures.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

/// The cases' features.
const K: usize = 2;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

#[test]
fn the_fm_forms_are_written() {
    if regenerating() {
        return;
    }
    let part = |name: &str, path: &[&str]| {
        let v = decoded(name);
        let mut full = vec!["model", "Fm"];
        full.extend_from_slice(path);
        at(&v, &full).map_or(0, held)
    };
    for name in [
        "fm",
        "fm_start",
        "fm_ffm",
        "fm_kish",
        "fm_logistic",
        "fm_run",
    ] {
        assert!(part(name, &["latent"]) > 0, "{name}: its latents");
        assert!(part(name, &["beta"]) > 0, "{name}: its weights");
        assert!(
            part(name, &["own_size"]) > 0,
            "{name}: each target's own size"
        );
    }
    // The scales known and not, and `σ_0` set and not.
    let targets = |name: &str, key: &str| {
        let v = decoded(name);
        let of = at(&v, &["model", "Fm", "target"]).unwrap_or_else(|| panic!("{name}: no target"));
        let each = of.as_array().unwrap().iter();
        each.map(|t| at(t, &[key]).map_or(0, held)).sum::<usize>()
    };
    for (name, known, set) in [
        ("fm", K, Some(2)),
        ("fm_ffm", K, Some(2)),
        ("fm_logistic", K, None),
        ("fm_kish", 0, Some(2)),
        ("fm_start", 0, Some(0)),
        ("fm_run", K, Some(2)),
    ] {
        assert_eq!(part(name, &["scaler", "known"]), known, "{name}: known");
        for of in ["var", "mad"] {
            assert_eq!(part(name, &["scaler", of]), K, "{name}: {of}");
        }
        if let Some(set) = set {
            assert_eq!(targets(name, "pair"), set, "{name}: the pairs' scale");
            for of in ["mad", "crowd"] {
                assert_eq!(targets(name, of), 2, "{name}: the targets' {of}");
            }
        }
    }
    for of in ["center", "offset"] {
        assert!(part("fm", &["scaler", of]) > 0, "fm: its {of}");
        assert_eq!(part("fm_ffm", &["scaler", of]), 0, "fm_ffm: no {of}");
    }
    assert!(part("fm", &["target"]) > 0, "fm: its targets' spreads");
    assert_eq!(part("fm_logistic", &["target"]), 0, "fm_logistic: none");
    assert!(part("fm_ffm", &["cfg", "fields"]) > 0, "fm_ffm: its fields");
    assert_eq!(part("fm", &["cfg", "fields"]), 0, "fm: no fields");
    assert!(part("fm_kish", &["kish"]) > 0, "fm_kish: the Kish sums");
    assert_eq!(part("fm_run", &["scaler", "run"]), 1, "fm_run: its bar");
    assert_eq!(
        part("fm_run", &["scaler", "passed"]),
        1,
        "fm_run: its count"
    );
    assert_eq!(part("fm", &["scaler", "run"]), 0, "fm: in no run");
    assert_eq!(targets("fm_run", "run"), 2, "fm_run: each target's bar");
    assert_eq!(targets("fm", "run"), 0, "fm: no target in a run");
    assert_eq!(
        part("fm", &["kish"]),
        0,
        "fm: no Kish sums off the default floor"
    );
}
