//! The smoother on the clock's forms (`smooth_span`): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap for a source file.

use super::*;

/// The smoother on the clock's forms (PLAN 538): a ring of open
/// observations with their stamps, the place that stamps them, and the
/// values closed and not yet taken, each written non-empty.
#[test]
fn the_smooth_span_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let non_empty = |v: Option<&rmpv::Value>| match v {
        Some(rmpv::Value::Array(a)) => !a.is_empty(),
        Some(rmpv::Value::Map(m)) => !m.is_empty(),
        Some(_) => true,
        None => false,
    };
    let k = decoded("kalman_smooth_span");
    let span = at(&k, &["model", "Kalman", "smoother", "span"]).expect("kalman: span");
    for key in ["span", "place", "stamps", "closed"] {
        assert!(non_empty(at(span, &[key])), "kalman: {key}");
    }
    let stamps = at(span, &["stamps"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    assert!(
        stamps.iter().any(|r| non_empty(Some(r))),
        "kalman: an open observation"
    );
    let h = decoded("hmm_smooth_span");
    let sm = at(&h, &["model", "Hmm", "extras", "smoother", "span"]).expect("hmm: span");
    for key in ["span", "stamps", "last_pi", "closed"] {
        assert!(non_empty(at(sm, &[key])), "hmm: {key}");
    }
}
