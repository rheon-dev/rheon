//! The forms of the k-nearest-neighbour layouts (PLAN 810): each optional
//! part frozen non-empty by some fixture of its variant. Kept apart from
//! `state_fixtures.rs` to hold that file under the repository's source-size
//! cap.

use super::*;

fn win(name: &str) -> rmpv::Value {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let model = at(&v, &["model"]).and_then(rmpv::Value::as_map).unwrap();
    at(&model[0].1, &["win"]).unwrap().clone()
}

fn len(v: &rmpv::Value, path: &[&str]) -> usize {
    at(v, path)
        .and_then(rmpv::Value::as_array)
        .map_or(0, Vec::len)
}

fn float(v: &rmpv::Value, path: &[&str]) -> f64 {
    at(v, path).and_then(rmpv::Value::as_f64).unwrap()
}

/// A stamp's number on the number clock: `{"Raw": [v, removed]}`.
fn raw(s: &rmpv::Value) -> f64 {
    at(s, &["Raw", "0"]).and_then(rmpv::Value::as_f64).unwrap()
}

/// A row window writes no stamps and no last place; a clock window writes
/// a stamp a row and, handed stamps, its last; a decay past its origin's
/// move writes the moved origin; a target absent on some rows writes them
/// as NaN; a row learned after younger ones stands among them by its
/// stamp; a window stopped at its cap writes the bytes the refused row
/// would have taken, and its warning.
#[test]
fn the_knn_forms_are_written() {
    if regenerating() {
        return;
    }
    for name in ["knn_regressor", "knn_classifier", "knn_regressor_decayed"] {
        let w = win(name);
        assert!(len(&w, &["ring", "w"]) > 0, "{name}: rows");
        assert_eq!(len(&w, &["ring", "stamp"]), 0, "{name}: no stamps");
        assert!(at(&w, &["clock", "place", "last"]).is_none(), "{name}");
        assert!(at(&w, &["over"]).is_none_or(rmpv::Value::is_nil), "{name}");
    }
    let w = win("knn_regressor_decayed");
    assert!(float(&w, &["clock", "origin"]) > 0.0, "the origin moved");
    for name in [
        "knn_regressor_rbf_clock",
        "knn_regressor_late_labels",
        "knn_classifier_capped",
    ] {
        let w = win(name);
        assert_eq!(
            len(&w, &["ring", "stamp"]),
            len(&w, &["ring", "w"]),
            "{name}: a stamp a row"
        );
    }
    let w = win("knn_regressor_rbf_clock");
    let ys = at(&w, &["ring", "y"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    assert!(
        ys.iter()
            .any(|y| !matches!(y.as_f64(), Some(v) if v.is_finite())),
        "an absent target"
    );
    let w = win("knn_regressor_late_labels");
    assert!(
        at(&w, &["clock", "place", "last"]).is_some(),
        "the last stamp"
    );
    let stamps: Vec<f64> = at(&w, &["ring", "stamp"])
        .and_then(rmpv::Value::as_array)
        .unwrap()
        .iter()
        .map(raw)
        .collect();
    assert!(stamps.is_sorted(), "kept by stamp: {stamps:?}");
    let late = stamps[..stamps.len() - 1].iter().any(|s| s.fract() != 0.0);
    assert!(late, "a late row among younger ones: {stamps:?}");
    let w = win("knn_classifier_capped");
    assert!(
        at(&w, &["over"]).and_then(rmpv::Value::as_u64).is_some(),
        "over the cap"
    );
    assert_eq!(
        at(&w, &["warned"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
}
