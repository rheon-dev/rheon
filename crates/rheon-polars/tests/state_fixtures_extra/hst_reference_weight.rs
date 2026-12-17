//! Kept bank fixtures with a `half_space_trees` spec (PLAN 780; rule 5's
//! eightieth exception, the user's, 2026-12-17). The detector's
//! `weight_sum`, and the `min_weight` floor it is held to, read the root
//! mass of the reference profile a row is scored against (hard rule 8), in
//! the first window the weight learned so far, where they read every
//! learned row's weight since the start. No field of the state changes,
//! so each kept bank converts to the current fixture's bytes as before and
//! continues every score to the bit; its `weight_sum` goes on under the
//! new definition (tier (c)), held to the current fixture's.

use super::*;

/// The specs of the kept cases that run the detector.
const SPECS: &[&str] = &["hst"];

/// The fixtures, each of every kept schema before 75 that holds it.
const KEPT: &[&str] = &["bank_bandit_anomaly", "bank_pinned"];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema < 75 && KEPT.contains(&name)
}

/// `want`, a kept frame (its moved fields already taken), with each
/// detector spec's `weight_sum` taken from `now`, the current fixture's
/// frame of the same name, for a [`kept`] case; `want` itself otherwise.
pub(crate) fn since(schema: u32, name: &str, want: DataFrame, now: &DataFrame) -> DataFrame {
    if !kept(schema, name) {
        return want;
    }
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|k| {
            let ks = k.as_materialized_series();
            let (true, DataType::Struct(_), Some(ns)) = (
                SPECS.contains(&k.name().as_str()),
                ks.dtype(),
                now.column(k.name())
                    .ok()
                    .map(|c| c.as_materialized_series()),
            ) else {
                return k.clone();
            };
            let (kst, nst) = (ks.struct_().unwrap(), ns.struct_().unwrap());
            let fields: Vec<Series> = kst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    if f.name() == "weight_sum" {
                        nst.field_by_name(f.name()).unwrap_or(f)
                    } else {
                        f
                    }
                })
                .collect();
            StructChunked::from_series(ks.name().clone(), ks.len(), fields.iter())
                .unwrap()
                .with_outer_validity(kst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}

/// The leaves at which `again`, the state this build saves on loading a
/// [`kept`] bank and going on, differs from the current fixture's state
/// bytes, by path. Where the kept state keeps fewer `kish` sums than the
/// current fixture, they are left out of both: the seventy-sixth exception
/// starts them from the weights ([`kish_floor`]), and holds them there.
fn differing(again: &[u8], current: &Fixture, f: &Fixture) -> Vec<String> {
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(again), decode(&unhex(current.state)));
    let started = kish_floor::sums(&decode(&unhex(f.state))) < kish_floor::sums(&theirs);
    let (ours, theirs) = if started {
        (kish_floor::without(&ours), kish_floor::without(&theirs))
    } else {
        (ours, theirs)
    };
    let (mut a, mut b) = (Vec::new(), Vec::new());
    leaves(&ours, "", &mut a);
    leaves(&theirs, "", &mut b);
    let (ours, theirs) = (a, b);
    assert_eq!(
        ours.iter().map(|(p, _)| p).collect::<Vec<_>>(),
        theirs.iter().map(|(p, _)| p).collect::<Vec<_>>(),
        "the same layout"
    );
    let bits = |v: &rmpv::Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    ours.iter()
        .zip(&theirs)
        .filter(|((_, a), (_, b))| bits(a) != bits(b))
        .map(|((p, _), _)| p.clone())
        .collect()
}

/// Tier (a) for a [`kept`] bank: it saves bytes that load back the same,
/// and they are the current fixture's but for the `weight_sum` a group's
/// last row reported under the old definition (`last_row.n_eff`, kept for
/// a group no row after the load reached) and the checksum over it (and,
/// in a bank of 74, the `kish` sums the seventy-sixth exception starts
/// from the weights).
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let v = rmpv::decode::read_value(&mut &again[..]).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    // The `states` of the detector's specs, by their place in `specs`.
    let places: Vec<String> = all
        .iter()
        .filter(|(p, v)| {
            p.starts_with(".specs.")
                && p.ends_with(".name")
                && v.as_str().is_some_and(|n| SPECS.contains(&n))
        })
        .map(|(p, _)| format!(".states.{}.", &p[".specs.".len()..p.len() - ".name".len()]))
        .collect();
    assert!(!places.is_empty(), "{what}: no detector spec");
    let moved = differing(again, current, f);
    assert!(
        moved.iter().any(|p| p.contains(".last_row.n_eff.")),
        "{what}: now converts exactly: take it out of KEPT"
    );
    for p in &moved {
        assert!(
            p == ".checksum"
                || (places.iter().any(|s| p.starts_with(s.as_str()))
                    && p.contains(".persisted.last_row.n_eff.")),
            "{what}: {p} differs from the current fixture's state, where only a detector's \
             last reported weight may"
        );
    }
}
