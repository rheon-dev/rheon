//! The forms of `multinomial`'s layout (PLAN 807), each frozen non-empty by
//! some fixture: the start's buffer before any try, the buffer with a try's
//! fit installed and not yet committed, a start committed at its room, one
//! sliding (the frozen rows' sums), one committed on its rules and one at
//! the decay's plateau with its ridge aged (each buffer freed), the class
//! weights, the fit the gate reads its prior at, the fit without an
//! intercept, the Kish sums the default floor keeps, the offsets' means,
//! the weights' own size, and the references of far features (PLAN 1173), with
//! a fit of its own and beside frozen sums. Kept apart from
//! `state_fixtures.rs` to hold that file under the repository's source-size
//! cap.

use super::*;

fn decoded(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
}

#[test]
fn the_multinomial_forms_are_written() {
    if regenerating() {
        return;
    }
    fn path<'a>(p: &[&'a str]) -> Vec<&'a str> {
        let mut full = vec!["model", "Multinomial"];
        full.extend_from_slice(p);
        full
    }
    let part = |name: &str, p: &[&str]| at(&decoded(name), &path(p)).map_or(0, held);
    let flag = |name: &str, p: &[&str]| {
        at(&decoded(name), &path(p)).and_then(rmpv::Value::as_bool) == Some(true)
    };
    let num = |name: &str, p: &[&str]| at(&decoded(name), &path(p)).and_then(rmpv::Value::as_f64);
    let fitted = [
        "multinomial",
        "multinomial_at_room",
        "multinomial_sliding",
        "multinomial_ruled",
        "multinomial_aged",
        "multinomial_no_intercept_kish",
        "multinomial_offset",
    ];
    for name in fitted {
        assert!(part(name, &["params"]) > 0, "{name}: its fit");
        assert!(part(name, &["info"]) > 0, "{name}: its information");
        assert!(part(name, &["spread"]) > 0, "{name}: the features' spreads");
        assert!(part(name, &["class_w"]) > 0, "{name}: the class weights");
        assert!(part(name, &["step_at"]) > 0, "{name}: the gate's prior fit");
        assert!(num(name, &["class_w2"]).is_some_and(|v| v > 0.0), "{name}");
        assert!(num(name, &["w_d2"]).is_some_and(|v| v > 0.0), "{name}");
        assert!(
            part(name, &["own_size"]) > 0,
            "{name}: the weights' own size"
        );
    }
    // Before any try: the buffer alone, no fit installed.
    assert!(part("multinomial_waiting", &["start", "rows"]) > 0);
    assert!(!flag("multinomial_waiting", &["start", "installed"]));
    assert_eq!(
        part("multinomial_waiting", &["info"]),
        0,
        "no information yet"
    );
    assert_eq!(part("multinomial_waiting", &["step_at"]), 0);
    // Installed, not committed: the buffer and the try's place in it.
    assert!(flag("multinomial", &["start", "installed"]));
    assert!(!flag("multinomial", &["start", "done"]));
    assert!(part("multinomial", &["start", "rows"]) > 0, "its buffer");
    assert!(part("multinomial", &["start", "tried"]) > 0, "its last try");
    // Sliding: the frozen rows' sums beside the buffer, not committed.
    assert!(!flag("multinomial_sliding", &["start", "done"]));
    assert!(flag("multinomial_sliding", &["start", "at_room"]));
    assert!(part("multinomial_sliding", &["start", "frozen"]) > 0);
    assert!(part("multinomial_sliding", &["start", "frozen_info"]) > 0);
    assert!(part("multinomial_sliding", &["start", "frozen_score"]) > 0);
    // Committed at the room, on the rules and at the plateau: the buffer
    // freed.
    for name in [
        "multinomial_at_room",
        "multinomial_ruled",
        "multinomial_aged",
    ] {
        assert!(flag(name, &["start", "done"]), "{name}: committed");
        assert_eq!(
            part(name, &["start", "rows"]),
            0,
            "{name}: its buffer freed"
        );
        assert_eq!(part(name, &["start", "frozen_info"]), 0, "{name}");
    }
    assert!(flag("multinomial_at_room", &["start", "at_room"]));
    assert!(!flag("multinomial_ruled", &["start", "at_room"]));
    assert_eq!(num("multinomial_ruled", &["ridge_age"]), Some(1.0));
    assert!(num("multinomial_aged", &["ridge_age"]).is_some_and(|a| a > 0.0 && a < 1.0));
    // The offsets: their means after the feature's.
    assert_eq!(part("multinomial_offset", &["mean"]), 4);
    assert!(
        at(&decoded("multinomial_offset"), &path(&["cfg", "offset"]))
            .and_then(rmpv::Value::as_bool)
            == Some(true)
    );
    // No intercept, and the Kish sums.
    assert_eq!(
        at(
            &decoded("multinomial_no_intercept_kish"),
            &path(&["cfg", "fit_intercept"])
        )
        .and_then(rmpv::Value::as_bool),
        Some(false)
    );
    assert!(
        part("multinomial_no_intercept_kish", &["kish"]) > 0,
        "the Kish sums"
    );
    assert_eq!(
        part("multinomial", &["kish"]),
        0,
        "no Kish sums off the default floor"
    );
    // Far from 0: a level for the far feature, held beside a committed fit
    // and beside frozen rows, whose buffer keeps the rows as they came.
    for name in ["multinomial_far", "multinomial_far_sliding"] {
        let level = num(name, &["about", "x", "0"]);
        assert!(
            level.is_some_and(|l| (l - 65_536.0).abs() < 10.0),
            "{name}: {level:?}"
        );
        assert_eq!(num(name, &["about", "x", "1"]), Some(0.0), "{name}");
    }
    assert!(flag("multinomial_far", &["start", "done"]));
    assert!(!flag("multinomial_far_sliding", &["start", "done"]));
    assert!(part("multinomial_far_sliding", &["start", "frozen_info"]) > 0);
    assert!(part("multinomial_far_sliding", &["start", "frozen_score"]) > 0);
    let row = num("multinomial_far_sliding", &["start", "rows", "0"]);
    assert!(row.is_some_and(|x| x > 65_000.0), "{row:?}");
    assert!(
        at(&decoded("multinomial"), &path(&["about"])).is_none(),
        "near 0 none is written"
    );
}
