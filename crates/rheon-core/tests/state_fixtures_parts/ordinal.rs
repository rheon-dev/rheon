//! The forms of `ordinal`'s layout (PLAN 809), each frozen non-empty by some
//! fixture: the start's buffer with a try's fit installed, its levels
//! identified, and not yet committed, a start committed at its room and one committed on its rules
//! (its buffer freed), the offset's mean, the Kish sums the default floor
//! keeps, and the weights' own size. Kept apart from `state_fixtures.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

#[test]
fn the_ordinal_forms_are_written() {
    if regenerating() {
        return;
    }
    fn path<'a>(p: &[&'a str]) -> Vec<&'a str> {
        let mut full = vec!["model", "Ordinal"];
        full.extend_from_slice(p);
        full
    }
    let part = |name: &str, p: &[&str]| at(&decoded(name), &path(p)).map_or(0, held);
    let flag = |name: &str, p: &[&str]| {
        at(&decoded(name), &path(p)).and_then(rmpv::Value::as_bool) == Some(true)
    };
    let names = [
        "ordinal",
        "ordinal_at_room",
        "ordinal_ruled",
        "ordinal_probit_offset_kish",
    ];
    for name in names {
        assert!(part(name, &["params"]) > 0, "{name}: its fit");
        assert!(part(name, &["gram"]) > 0, "{name}: its information");
        assert!(part(name, &["spread"]) > 0, "{name}: the features' spreads");
        assert!(
            part(name, &["own_size"]) > 0,
            "{name}: the weights' own size"
        );
    }
    // Installed, not committed: the buffer and the try's place in it, and
    // its rows placing every level, so the fit is reported.
    assert!(flag("ordinal", &["start", "installed"]));
    assert!(flag("ordinal", &["start", "identified"]));
    assert!(!flag("ordinal", &["start", "done"]));
    assert!(
        part("ordinal", &["start", "rows"]) > 0,
        "ordinal: its buffer"
    );
    assert!(
        part("ordinal", &["start", "tried"]) > 0,
        "ordinal: its last try"
    );
    // Committed at the room, and on the rules: the buffer freed.
    for name in ["ordinal_at_room", "ordinal_ruled"] {
        assert!(flag(name, &["start", "done"]), "{name}: committed");
        assert_eq!(
            part(name, &["start", "rows"]),
            0,
            "{name}: its buffer freed"
        );
    }
    assert!(flag("ordinal_at_room", &["start", "at_room"]));
    assert!(!flag("ordinal_ruled", &["start", "at_room"]));
    // The offset's mean, and the Kish sums.
    assert!(flag("ordinal_probit_offset_kish", &["cfg", "offset"]));
    assert!(
        part("ordinal_probit_offset_kish", &["mean", "2"]) > 0,
        "the offset's mean"
    );
    assert!(
        part("ordinal_probit_offset_kish", &["kish"]) > 0,
        "the Kish sums"
    );
    assert_eq!(
        part("ordinal", &["kish"]),
        0,
        "ordinal: no Kish sums off the default floor"
    );
}
