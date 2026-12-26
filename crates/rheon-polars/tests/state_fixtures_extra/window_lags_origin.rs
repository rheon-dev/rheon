//! A windowed `marginal` with `lags` that 2.2.0 or a release before it saved
//! under a `max_state_bytes`: the pin that keeps the origin of its lagged
//! moments out of the count (PLAN 1062, 1135), beside rows held for
//! their labels, whose share of the cap it decides. Schema 75's file is 2.2.0's
//! own, written by its released wheel from this spec and [`super::frame`]'s
//! rows; the current file is what this build saves of it.

use super::*;

/// The spec as its caller gives it: a new bank of it pins nothing.
fn spec() -> Spec {
    serde_json::from_str(
        r#"{"name": "lagged", "model": {"type": "marginal", "lags": [1, 3], "window_size": 60.0, "window_lags": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": "inf", "embargo": 5.0, "max_state_bytes": 65536}"#,
    )
    .unwrap()
}

const NAME: &str = "bank_window_lags_origin";

/// 2.2.0's file.
fn released() -> &'static Fixture {
    previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 75)
        .and_then(|(_, set)| set.iter().find(|f| f.name == NAME).copied())
        .expect("2.2.0's file")
}

/// What this build saves of 2.2.0's file.
pub(super) fn first() -> (Vec<u8>, DataFrame) {
    let bank = Bank::load_bytes(&unhex(released().state), Some(&[spec()])).unwrap();
    (
        bank.save_bytes().unwrap(),
        frame().slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&[spec()], bytes, input)
}

/// The spec a state file holds, by its keys.
fn saved_spec(bytes: &[u8]) -> rmpv::Value {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let of = |v: &rmpv::Value, key: &str| {
        let m = v.as_map().unwrap();
        let at = m.iter().find(|(k, _)| k.as_str() == Some(key));
        at.map(|(_, v)| v.clone())
    };
    of(&v, "specs").unwrap().as_array().unwrap()[0].clone()
}

fn origin_pin(bytes: &[u8]) -> Option<String> {
    let spec = saved_spec(bytes);
    let pinned = spec.as_map().unwrap().iter();
    let pinned = pinned
        .filter(|(k, _)| k.as_str() == Some("pinned"))
        .flat_map(|(_, v)| v.as_map().unwrap().iter());
    pinned
        .filter(|(k, _)| k.as_str() == Some("window_lags_origin"))
        .map(|(_, v)| v.as_str().unwrap().to_owned())
        .next()
}

/// 2.2.0 wrote no word of the origin; the load pins that it is not counted,
/// under the caller's specs and under none, and says so. The bytes saved are
/// the current file's. A new bank of the spec, fed the same rows, pins
/// nothing: the load alone writes the key.
#[test]
fn the_load_of_a_released_file_pins_the_origin_uncounted() {
    let bytes = unhex(released().state);
    assert_eq!(origin_pin(&bytes), None);
    let current = frozen::ALL.iter().find(|c| c.name == NAME).unwrap();
    for given in [Some(vec![spec()]), None] {
        let mut bank = Bank::load_bytes(&bytes, given.as_deref()).unwrap();
        let said = bank.take_notices();
        assert!(
            said.iter().any(|n| n.contains("bytes that lags keep")),
            "{said:?}"
        );
        let again = bank.save_bytes().unwrap();
        assert_eq!(origin_pin(&again).as_deref(), Some("uncounted"));
        assert!(again == unhex(current.state));
    }
    let mut new = Bank::new(vec![spec()]).unwrap();
    new.fit_predict(&frame().slice(0, SPLIT)).unwrap();
    assert_eq!(origin_pin(&new.save_bytes().unwrap()), None);
}
