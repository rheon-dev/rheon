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
/// fixture's; every other field converts, but for the interval's trackers'
/// since the ninety-ninth ([`conformal_own_step`], which holds these files).
pub(super) const CASES: &[(&str, &[&str])] = &[
    // `faded`: review 1211, LIN-02 (`hac_review.rs`).
    ("bank_label_clock", &["last_learned", "checksum", "faded"]),
    ("bank_conformal_auto", &["last_learned", "checksum"]),
];
