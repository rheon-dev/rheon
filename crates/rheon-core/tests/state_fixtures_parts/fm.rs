//! The forms of `fm`'s layout (PLAN 813), each frozen non-empty by some
//! fixture: the latents of the plain machine and of the field-aware one
//! (`fields`), AdaGrad's sums and their absence, the Kish sums the default
//! floor keeps, and each target's own size of the weights. Kept apart from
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
    for name in ["fm", "fm_ffm_adagrad", "fm_kish", "fm_logistic"] {
        assert!(part(name, &["latent"]) > 0, "{name}: its latents");
        assert!(part(name, &["beta"]) > 0, "{name}: its weights");
        assert!(
            part(name, &["own_size"]) > 0,
            "{name}: each target's own size"
        );
    }
    assert!(
        part("fm_ffm_adagrad", &["g2"]) > 0,
        "fm_ffm_adagrad: AdaGrad's sums"
    );
    assert!(
        part("fm_ffm_adagrad", &["cfg", "fields"]) > 0,
        "fm_ffm_adagrad: its fields"
    );
    assert_eq!(part("fm", &["g2"]), 0, "fm: no sums under a constant rate");
    assert_eq!(part("fm", &["cfg", "fields"]), 0, "fm: no fields");
    assert!(part("fm_kish", &["kish"]) > 0, "fm_kish: the Kish sums");
    assert_eq!(
        part("fm", &["kish"]),
        0,
        "fm: no Kish sums off the default floor"
    );
}
