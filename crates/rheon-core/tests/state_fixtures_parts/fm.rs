//! The forms of `fm`'s layout (PLAN 813), each frozen non-empty by some
//! fixture: the latents of the plain machine and of the field-aware one
//! (`fields`), the features' moments with the centres and without, the
//! targets' spreads and their absence under the logistic loss, the Kish sums
//! the default floor keeps, and each target's own size of the weights. Kept apart from
//! `state_fixtures.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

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
    for name in ["fm", "fm_ffm", "fm_kish", "fm_logistic"] {
        assert!(part(name, &["latent"]) > 0, "{name}: its latents");
        assert!(part(name, &["beta"]) > 0, "{name}: its weights");
        assert!(
            part(name, &["own_size"]) > 0,
            "{name}: each target's own size"
        );
    }
    for name in ["fm", "fm_ffm", "fm_kish", "fm_logistic"] {
        for part_of in ["var", "mad", "known"] {
            assert!(part(name, &["scaler", part_of]) > 0, "{name}: {part_of}");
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
    assert_eq!(
        part("fm", &["kish"]),
        0,
        "fm: no Kish sums off the default floor"
    );
}
