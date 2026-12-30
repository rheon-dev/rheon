//! The forms of `ordinal`'s layout (PLAN 809), each frozen non-empty by some
//! fixture: the start's buffer with a try's fit installed, and not yet
//! committed; a buffer sliding at its room, its frozen sums written;
//! a start committed after it slid and one committed on its rules (the
//! buffer freed); the class weights and their decayed sums the gate reads, the offset's
//! mean, the Kish sums the default floor keeps, the weights' own size, the
//! ridge's age, and the references of far features (PLAN 1173), with a fit of
//! its own and beside frozen sums. Kept apart from `state_fixtures.rs` to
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
    let num = |name: &str, p: &[&str]| at(&decoded(name), &path(p)).and_then(rmpv::Value::as_f64);
    let names = [
        "ordinal",
        "ordinal_sliding",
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
        assert!(part(name, &["class_w"]) > 0, "{name}: the class weights");
        assert!(part(name, &["class_w2"]) > 0, "{name}: their squares");
        assert!(part(name, &["w_d2"]) > 0, "{name}: their decay squared");
        assert!(
            part(name, &["step_at"]) > 0,
            "{name}: the fit the gate reads its information at"
        );
    }
    // The ridge's age: aged past 1 once a start has committed under a
    // decay, whole (1) before.
    let age = |name: &str| at(&decoded(name), &path(&["ridge_age"])).and_then(rmpv::Value::as_f64);
    assert_eq!(
        age("ordinal"),
        Some(1.0),
        "the ridge whole during the start"
    );
    assert!(
        names
            .iter()
            .any(|n| age(n).is_some_and(|a| a > 0.0 && a < 1.0)),
        "a committed fixture under a decay holds the ridge's age"
    );
    // Installed, not committed: the buffer and the try's place in it.
    assert!(flag("ordinal", &["start", "installed"]));
    assert!(!flag("ordinal", &["start", "done"]));
    assert!(part("ordinal", &["start", "learned"]) > 0);
    assert!(part("ordinal", &["start", "decay_mid"]) > 0);
    // Sliding: the frozen rows and their sums, the room's latch, and no
    // commit.
    assert!(!flag("ordinal_sliding", &["start", "done"]));
    assert!(flag("ordinal_sliding", &["start", "at_room"]));
    for p in ["frozen", "frozen_gram", "frozen_score", "rows"] {
        assert!(
            part("ordinal_sliding", &["start", p]) > 0,
            "ordinal_sliding: {p}"
        );
    }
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
    // Far from 0: a level for the far feature, held beside a committed fit
    // and beside frozen rows, whose buffer keeps the rows as they came.
    for name in ["ordinal_far", "ordinal_far_sliding"] {
        let level = num(name, &["about", "x", "0"]);
        assert!(
            level.is_some_and(|l| (l - 65_536.0).abs() < 10.0),
            "{name}: {level:?}"
        );
        assert_eq!(num(name, &["about", "x", "1"]), Some(0.0), "{name}");
    }
    assert!(flag("ordinal_far", &["start", "done"]));
    assert!(!flag("ordinal_far_sliding", &["start", "done"]));
    assert!(part("ordinal_far_sliding", &["start", "frozen_gram"]) > 0);
    assert!(part("ordinal_far_sliding", &["start", "frozen_score"]) > 0);
    let row = num("ordinal_far_sliding", &["start", "rows", "0"]);
    assert!(row.is_some_and(|x| x > 65_000.0), "{row:?}");
    assert!(
        at(&decoded("ordinal"), &path(&["about"])).is_none(),
        "near 0 none is written"
    );
}
