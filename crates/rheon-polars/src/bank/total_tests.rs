//! The bank's total: the bytes a fresh group is counted at, and the cap's
//! accessor.
use super::*;

fn spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "t", "model": {{"type": "ewridge", "ridge": 0.5}},
            "targets": ["y"], "features": ["x0", "x1"],
            "half_life": 4.0, "group": "g", "embargo": 3.0{extra}}}"#
    ))
    .unwrap()
}

/// A fresh group is counted at its stream's bytes and the parts its settings
/// size, but not the rows `max_held_rows` holds, which are counted as they
/// are held: two specs apart only in that setting are counted alike, and a
/// setting that sizes a part adds to it.
#[test]
fn a_fresh_group_is_counted_without_the_held_rows_part() {
    let few = fresh_group_bytes(&spec(r#", "max_held_rows": 6"#));
    let many = fresh_group_bytes(&spec(r#", "max_held_rows": 600"#));
    assert_eq!(few, many);
    let parts = spec(r#", "max_held_rows": 6, "emit_robust_se": true"#).settings_parts();
    let held = parts.iter().find(|p| p.0 == "max_held_rows").unwrap().1;
    let other: u64 = parts
        .iter()
        .filter(|p| p.0 != "max_held_rows")
        .map(|p| p.1)
        .sum();
    assert!(held > 0 && other > 0, "{parts:?}");
    let with = fresh_group_bytes(&spec(r#", "max_held_rows": 6, "emit_robust_se": true"#));
    assert!(with >= few + other, "{with} {few} {other}");
    assert!(with < few + other + held, "{with} {few} {other} {held}");
}

/// The cap as the caller set it: none by default, then the number given.
#[test]
fn the_total_cap_reads_back_as_set() {
    let mut bank = Bank::new(vec![spec("")]).unwrap();
    assert_eq!(bank.max_total_bytes(), None);
    bank.set_max_total_bytes(Some(123_456.0)).unwrap();
    assert_eq!(bank.max_total_bytes(), Some(123_456.0));
    bank.set_max_total_bytes(None).unwrap();
    assert_eq!(bank.max_total_bytes(), None);
}
