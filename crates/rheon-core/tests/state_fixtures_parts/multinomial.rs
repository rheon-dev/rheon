//! The forms of `multinomial`'s layout (PLAN 807), each frozen non-empty by
//! some fixture: the start's buffer before any try, the buffer with a try's
//! fit installed, its levels identified, and not yet committed, a start
//! committed at its room and one committed on its rules (its buffer freed),
//! the fit without an intercept, the Kish sums the default floor keeps, and
//! the weights' own size. Kept apart from `state_fixtures.rs` to hold that
//! file under the repository's source-size cap.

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
    let fitted = [
        "multinomial",
        "multinomial_at_room",
        "multinomial_ruled",
        "multinomial_no_intercept_kish",
    ];
    for name in fitted {
        assert!(part(name, &["params"]) > 0, "{name}: its fit");
        assert!(part(name, &["info"]) > 0, "{name}: its information");
        assert!(part(name, &["spread"]) > 0, "{name}: the features' spreads");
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
    // Installed, not committed: the buffer and the try's place in it, and
    // its rows placing every level, so the fit is reported.
    assert!(flag("multinomial", &["start", "installed"]));
    assert!(flag("multinomial", &["start", "identified"]));
    assert!(!flag("multinomial", &["start", "done"]));
    assert!(part("multinomial", &["start", "rows"]) > 0, "its buffer");
    assert!(part("multinomial", &["start", "tried"]) > 0, "its last try");
    // Committed at the room, and on the rules: the buffer freed.
    for name in ["multinomial_at_room", "multinomial_ruled"] {
        assert!(flag(name, &["start", "done"]), "{name}: committed");
        assert_eq!(
            part(name, &["start", "rows"]),
            0,
            "{name}: its buffer freed"
        );
    }
    assert!(flag("multinomial_at_room", &["start", "at_room"]));
    assert!(!flag("multinomial_ruled", &["start", "at_room"]));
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
}
