//! Rule 5's fifty-first exception: the bank files of schema 72 that keep
//! what 2.1.0 stored, apart from `state_fixtures.rs` to keep that file under
//! the repository's size cap.

/// The bank files of schema 72 that keep what 2.1.0 stored (PLAN 638;
/// review 2026-12-05, THY-07 (2); rule 5's fifty-first exception, the
/// user's, 2026-12-06): from 638 a group's `last_learned` keeps the newer of
/// its clock and a late label's row's, where 2.1.0 stored the older clock of
/// a label that overtook a newer row, and emitted it in `learned_clock`
/// until the next learned row. A kept file keeps the clock it stored, so its
/// groups' `last_learned`, and the checksum over them, are not the current
/// fixture's; every other field converts. It loads, saves bytes that load
/// back the same, and goes on to its frozen continuation to the bit; it is
/// not held to the current fixture's bytes ([`rest`]).
pub(super) const CASES: &[(&str, &[&str])] = &[
    // `faded`: review 1211, LIN-02 (`hac_review.rs`).
    ("bank_label_clock", &["last_learned", "checksum", "faded"]),
    ("bank_conformal_auto", &["last_learned", "checksum"]),
];

/// `ours` with each map entry under one of `keys`, at any depth, taken
/// from `theirs` where the two are maps or lists of one shape: the rest of
/// a kept state against the current fixture's, apart from the fields a
/// [`CASES`] case keeps as it stored them.
pub(super) fn rest(ours: &rmpv::Value, theirs: &rmpv::Value, keys: &[&str]) -> rmpv::Value {
    use rmpv::Value;
    match (ours, theirs) {
        (Value::Map(a), Value::Map(b)) if a.len() == b.len() => Value::Map(
            a.iter()
                .zip(b)
                .map(|((ka, va), (kb, vb))| {
                    let moved = ka == kb && ka.as_str().is_some_and(|k| keys.contains(&k));
                    let v = if moved {
                        vb.clone()
                    } else {
                        rest(va, vb, keys)
                    };
                    (ka.clone(), v)
                })
                .collect(),
        ),
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            Value::Array(a.iter().zip(b).map(|(va, vb)| rest(va, vb, keys)).collect())
        }
        _ => ours.clone(),
    }
}
