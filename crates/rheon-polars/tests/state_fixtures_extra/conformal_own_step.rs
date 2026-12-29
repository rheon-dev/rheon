//! Kept banks with a conformal interval on labels learned late (PLAN 885;
//! rule 5's ninety-ninth exception, the user's, 2026-12-23). A row learned
//! behind a newer one is the decay it has taken of a row in the band's mean
//! weight, its rows waiting and its count, and steps the multiplier by its
//! own weight, where it was a whole row in each and stepped by the weight its
//! age had left. A kept state goes on under the new reading (tier (c)) from
//! the multiplier and the means it saved, so it does not convert to the
//! current fixture's bytes, whose tracker read its rows so from the first.
//!
//! What is held: the state saves bytes that load back the same (tier (a));
//! it differs from the current fixture's only in the trackers' own fields,
//! the bounds shown to its last row and to the rows that wait, and what the
//! fifty-first exception keeps ([`may_differ`]); and its continuation is its
//! frozen one to the bit but for the bounds ([`within`]).

use super::*;

/// The kept banks with a band on labels learned late.
const KEPT: &[&str] = &["bank_label_clock", "bank_conformal_auto"];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    (72..76).contains(&schema) && KEPT.contains(&name)
}

/// Whether a leaf of the kept state may differ from the current fixture's:
/// a tracker's multiplier, means, count and coverage; the bounds the last
/// row keeps; the radius each waiting row was shown, the second entry of its
/// score record; the checksum; or, in a state of schema 72, a field
/// `kept_as_stored::CASES` names.
fn may_differ(schema: u32, name: &str, path: &str) -> bool {
    let last = path.rsplit('.').next().unwrap_or("");
    let tracker = path.contains(".conformal.")
        && matches!(
            last,
            "m" | "w_mean" | "w_rows" | "held_mean" | "cov" | "cov_w"
        );
    let shown = path.contains(".last_row.conformal.")
        || path
            .split_once(".score_pred.")
            .is_some_and(|(_, at)| at.split('.').nth(2) == Some("1"));
    let stored = schema == 72
        && kept_as_stored::CASES
            .iter()
            .any(|(n, keys)| *n == name && path.split('.').any(|k| keys.contains(&k)));
    tracker || shown || stored || path == ".checksum"
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let decoded = |b: &[u8]| {
        let mut out = Vec::new();
        leaves(
            &rmpv::decode::read_value(&mut &b[..]).unwrap(),
            "",
            &mut out,
        );
        out
    };
    let bits = |v: &rmpv::Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    let (ours, theirs) = (decoded(again), decoded(&unhex(current.state)));
    let paths = |v: &[(String, rmpv::Value)]| v.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>();
    assert_eq!(paths(&ours), paths(&theirs), "{what}: another layout");
    let differ: Vec<&str> = ours
        .iter()
        .zip(&theirs)
        .filter(|((_, a), (_, b))| bits(a) != bits(b))
        .map(|((p, _), _)| p.as_str())
        .collect();
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: leaves that differ from the current fixture's: {differ:?}");
    }
    let wrong: Vec<&&str> = differ
        .iter()
        .filter(|p| !may_differ(f.schema, f.name, p))
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: leaves outside the interval's trackers differ from the current fixture's: \
         {wrong:?}"
    );
}

/// The bounds a kept bank goes on to, by spec, with the largest move from
/// the frozen continuation, against `1 + |frozen|`, just above the measured
/// one (macOS arm64, 2026-12-23, the same from `v72/` and `v75/`): 2.02e-4
/// in `auto`, 7.41e-5 in `waiting` and 7.17e-5 in `labelled`. The coverage
/// is not among them: it counts each hit by the weight it did, and no hit
/// of these rows turns on so small a move.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    let bounds: &'static [&'static str] = &["lo_", "hi_"];
    match name {
        "bank_label_clock" => vec![("labelled", bounds, 1e-4)],
        _ => vec![("auto", bounds, 2.5e-4), ("waiting", bounds, 1e-4)],
    }
}

/// Under `RHEON_PRINT_MOVES`, each field of a [`kept`] bank's continued
/// frame that parts from its frozen one, with its largest move and its
/// count of other cells.
pub(crate) fn print_moves(schema: u32, name: &str, got: &DataFrame, want: &DataFrame, what: &str) {
    if !kept(schema, name) || std::env::var_os("RHEON_PRINT_MOVES").is_none() {
        return;
    }
    let fields = |c: &Column| match c.as_materialized_series().struct_() {
        Ok(s) => s.fields_as_series(),
        Err(_) => vec![c.as_materialized_series().clone()],
    };
    for (g, w) in got.columns().iter().zip(want.columns()) {
        for (a, b) in fields(g).iter().zip(fields(w)) {
            let (m, o) = parted_by(a, &b);
            if m > 0.0 || o > 0 {
                let (spec, field) = (w.name(), b.name());
                eprintln!("{what}.{spec}.{field}: {m:.3e} of 1 + |frozen|, {o} other cells");
            }
        }
    }
}
