//! Kept bank fixtures with a `pa`, `ftrl` or `sgd` spec (PLAN 788), pending
//! the user's decision. Their steps now read a row's weight over the
//! weights' own size `u = Σλ^a w² / Σλ^a w`, where they read the weight
//! itself. A kept state holds no `u`; it loads with `u` at 1 for its history
//! and goes on under the new reading (tier (c)), so it does not convert to
//! the current fixture's bytes, which carry the `u` of their history. Tier
//! (a) is held here; the relaxation of the conversion check (or keeping the
//! old reading for saved states) is the user's, and until it is given this
//! fails, naming the leaves that differ. `RHEON_PRINT_MOVES=1` prints them
//! and passes, to measure.

use super::*;

/// The kept bank fixtures whose specs step by a row's weight.
const KEPT: &[&str] = &["bank_regression_variants"];

pub(crate) fn kept(_schema: u32, name: &str) -> bool {
    KEPT.contains(&name)
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    if again == unhex(current.state) {
        return;
    }
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    leaves(&decode(again), "", &mut a);
    leaves(&decode(&unhex(current.state)), "", &mut b);
    let bits = |v: &rmpv::Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    let theirs: std::collections::HashMap<_, _> = b.iter().map(|(p, v)| (p, bits(v))).collect();
    let ours: std::collections::HashSet<_> = a.iter().map(|(p, _)| p).collect();
    let mut moved: Vec<&str> = a
        .iter()
        .filter(|(p, v)| theirs.get(p) != Some(&bits(v)))
        .map(|(p, _)| p.as_str())
        .chain(
            b.iter()
                .filter(|(p, _)| !ours.contains(p))
                .map(|(p, _)| p.as_str()),
        )
        .collect();
    moved.sort_unstable();
    let report = format!(
        "{what}: {} leaves differ from the current fixture's state, e.g. {:?}",
        moved.len(),
        &moved[..moved.len().min(6)]
    );
    if std::env::var("RHEON_PRINT_MOVES").is_ok_and(|v| v == "1") {
        println!("{report}");
        return;
    }
    panic!(
        "{report}. PLAN 788 moves kept states of the weights' own size; the relaxation (or \
         keeping the old reading for them) is the user's"
    );
}

/// The continued outputs of a [`kept`] bank's stepping specs, held within
/// `RHEON_MOVE_TOL` of `1 + |frozen|` to measure their move; strict, and
/// failing pending the user's decision, without it.
pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    let tol = std::env::var("RHEON_MOVE_TOL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok());
    match tol {
        Some(t) if kept(schema, name) => vec![("pa_avg", &[], t), ("sgd_var", &[], t)],
        _ => Vec::new(),
    }
}
