//! Kept bank fixtures whose `huber` or `quantile` specs left the refit of
//! the first rows to its default (PLAN 751; rule 5's seventy-sixth
//! exception). A state saved before schema 75 refit at a fixed count, and a
//! bank keeps the defaults it resolved: its existing groups' models hold
//! that count, and its specs load pinned to it (`refit_rule = "fixed"`), so
//! a group met after the load takes it too. The current fixture of the same
//! case was built under the adaptive rule (`"adaptive"`), so the kept state
//! cannot save its bytes: each loads, saves bytes that load back the same
//! (tier (a)), holds `"fixed"` in every pin of the refit, and continues its
//! frames as before.

use super::*;

/// The fixtures, each of every kept schema before 75 that holds it.
pub(crate) const KEPT: &[&str] = &[
    "bank_breaks_factor",
    "bank_calibration_clock_embargo",
    "bank_diagnosed",
    "bank_robust_se_types",
    "bank_robust_se_warming",
];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema < 75 && KEPT.contains(&name)
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly: take it out of KEPT"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let v = rmpv::decode::read_value(&mut &again[..]).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let rules: Vec<&str> = all
        .iter()
        .filter(|(p, _)| p.ends_with(".pinned.refit_rule"))
        .filter_map(|(_, v)| v.as_str())
        .collect();
    assert!(!rules.is_empty(), "{what}: no spec pins its refit");
    assert!(
        rules.iter().all(|r| *r == "fixed"),
        "{what}: a refit pinned {rules:?}, not 2.2.0's fixed count"
    );
}

/// The kept cases' specs that leave the refit to its default.
const DEFAULTED: &[&str] = &[
    "quantiled",
    "robust_se_quantile",
    "qs_clock",
    "cov_num",
    "warm_quantile",
    "warm_huber",
];

/// The frame a [`kept`] state's fields moved since its schema are read
/// from: `now`, the current fixture's, but for the specs that keep their
/// fixed refit, whose fit is not the current fixture's, so that a field
/// another change moved is not held there (each of their other fields is
/// held to the kept frames, to the bit).
pub(crate) fn since(schema: u32, name: &str, now: DataFrame, got: &DataFrame) -> DataFrame {
    if !kept(schema, name) {
        return now;
    }
    let columns: Vec<Column> = now
        .columns()
        .iter()
        .map(|c| {
            if DEFAULTED.contains(&c.name().as_str())
                && let Ok(g) = got.column(c.name())
            {
                g.clone()
            } else {
                c.clone()
            }
        })
        .collect();
    DataFrame::new(now.height(), columns).unwrap()
}
