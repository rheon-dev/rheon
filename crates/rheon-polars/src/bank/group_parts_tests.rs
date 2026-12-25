//! What a new bank is refused for the bytes its settings size. The parts are
//! held to `max_state_bytes` together (review 584, X3-2): refused when their
//! sum passes it, and only when there is more than one part, a single one
//! being refused by its own check. A ring of lags whose bytes pass 64 bits is
//! refused as one no cap holds.

use crate::{Bank, Spec};

/// Two features and a target at lags 1, 2 and 4 with no window, with `extra`
/// on the spec.
fn spec(extra: &str, cap: u64) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "marginal", "lags": [1, 2, 4]}},
            "targets": ["y"], "features": ["a", "b"], "clock": "t", "gap_cap": 100,
            "half_life": "inf", "max_state_bytes": {cap}{extra}}}"#
    ))
    .unwrap()
}

/// Rows held for their labels: a second part beside the lags.
const HELD: &str = r#", "embargo": 5, "max_held_rows": 3"#;

/// The refusal of a new bank, on one line.
fn refusal(s: Spec) -> String {
    let e = Bank::new(vec![s]).map(|_| ()).expect_err("refused");
    e.split_whitespace().collect::<Vec<_>>().join(" ")
}

const TOGETHER: &str = "the parts its settings size hold";

/// Two parts that each fit the cap are refused when their sum passes it, by
/// one byte or by many, the message naming each; at exactly their sum they are
/// taken.
#[test]
fn two_parts_are_refused_past_the_cap_in_all() {
    let parts = spec(HELD, 1 << 20).settings_parts();
    assert_eq!(parts.len(), 2, "{parts:?}");
    let total: u64 = parts.iter().map(|p| p.1).sum();
    let largest = parts.iter().map(|p| p.1).max().unwrap();
    assert!(largest < total - 1, "{parts:?}");
    for cap in [total - 1, largest] {
        let e = refusal(spec(HELD, cap));
        let held = format!(
            "{TOGETHER} {total} bytes in each group ({} {}, {} {}), past max_state_bytes of {cap}, \
             which is the group's in all.",
            parts[0].0, parts[0].1, parts[1].0, parts[1].1
        );
        assert!(e.contains(&held), "{e}");
    }
    Bank::new(vec![spec(HELD, total)]).expect("the cap holds them");
}

/// A single part past the cap is refused by its own check alone.
#[test]
fn one_part_is_not_refused_as_parts_in_all() {
    let parts = spec("", 1 << 20).settings_parts();
    assert_eq!(parts.len(), 1, "{parts:?}");
    let e = refusal(spec("", parts[0].1 - 1));
    assert!(e.contains("lags"), "{e}");
    assert!(!e.contains(TOGETHER), "{e}");
}

/// A lag of `2^60` sizes a ring of more bytes than 64 bits count (72 a row),
/// though its least need, 8 bytes a row, still is a count: the refusal says
/// no count of bytes holds it, and asks for no number of them.
#[test]
fn a_ring_past_64_bits_of_bytes_is_held_by_no_cap() {
    let deep: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "marginal", "lags": [1152921504606846976]},
            "targets": ["y"], "features": ["a", "b"], "clock": "t", "gap_cap": 100,
            "half_life": "inf"}"#,
    )
    .unwrap();
    let e = refusal(deep);
    assert!(
        e.contains("no count of bytes holds a ring that deep"),
        "{e}"
    );
    assert!(!e.contains("18446744073709551615"), "{e}");
}
