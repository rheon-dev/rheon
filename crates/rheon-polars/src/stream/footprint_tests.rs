//! What a group's stream holds at rest (PLAN 665): its size, and the parts
//! it no longer keeps for every group -- a list of empty spread rings, the
//! row scratch, its own copy of the spec's configuration.

use super::*;
use std::mem::size_of;

fn spec(extra: serde_json::Value) -> Spec {
    let mut v = serde_json::json!({
        "name": "m",
        "model": {"type": "ewridge"},
        "targets": ["y"],
        "features": ["x0", "x1"],
        "half_life": 50.0,
        "group": "g",
    });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    let mut s: Spec = serde_json::from_value(v).unwrap();
    s.check().unwrap();
    s
}

/// The stream's own size: 3,008 bytes before PLAN 665, its cold clocks
/// (`restart_fold`, `label_learned`) boxed and the spec's configuration
/// shared since. A group's stream sits in the bank's map, which holds room
/// for about one more in seven, so every byte here is paid about 1.15 times
/// a group. 2,376 since its clock keeps the last row's clock where a
/// `drain_to` moved the clock past it, boxed (8 bytes; 16 inline). 2,352
/// since the served stamp of an inherited label window is boxed, which more
/// than pays for the pointer to the ranges `outlier_threshold` keeps.
#[test]
fn a_stream_keeps_its_cold_parts_out_of_line() {
    assert!(
        size_of::<Stream>() <= 2352,
        "Stream: {} B",
        size_of::<Stream>()
    );
    assert!(
        size_of::<Persisted>() <= 2128,
        "Persisted: {} B",
        size_of::<Persisted>()
    );
}

/// A spec without a spread ring keeps no list of `None`s, where every group
/// held one with room for four rings, 2,112 bytes; one with a ring keeps
/// one an instance where its spread is read, and the runs read the rings
/// where they are.
#[test]
fn only_a_spec_with_a_spread_ring_keeps_a_list_of_them() {
    let plain = Stream::new(&spec(serde_json::json!({}))).unwrap();
    assert!(plain.persisted.resid_win.is_empty());
    assert_eq!(plain.persisted.resid_win.capacity(), 0);
    let ringed = spec(serde_json::json!({
        "model": {"type": "ewridge", "window_size": 30.0},
        "half_life": [20.0, 50.0],
        "emit_sigma": true,
    }));
    let s = Stream::new(&ringed).unwrap();
    assert_eq!(s.persisted.resid_win.len(), 2);
    assert!(s.persisted.resid_win.iter().all(Option::is_some));
}
