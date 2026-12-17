//! The default `min_weight` floor on Kish's size (PLAN 753, schema 75; rule
//! 5's seventy-sixth exception): the floor a bank gives a model when its
//! spec gives none, a count of rows, reads Kish's size `W² / Σw²` of the
//! rows the fit is read from. `pa`, `ftrl`, `sgd`, `glm`, `expectile`
//! without a window, `kalman`, `kmeans` and `micro` keep `Σw²` beside each
//! weight the floor reads (`kish`). A kept state of schema 74 or earlier
//! has none, and its rows are gone: each sum starts from its weight, read
//! as a count of rows (exact at unit weights without decay), and every
//! other sum goes on. Under decay or uneven weights that is not the current
//! fixture's sum, so the state it saves is not the current fixture's bytes
//! there; it differs from them in `kish` alone, and saves bytes that load
//! back the same.
use super::*;

/// How many `kish` sums `v` keeps.
pub(crate) fn sums(v: &rmpv::Value) -> usize {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .map(|(k, x)| usize::from(k.as_str() == Some("kish")) + sums(x))
            .sum(),
        rmpv::Value::Array(a) => a.iter().map(sums).sum(),
        _ => 0,
    }
}

/// `v` without its `kish` sums, and without the file's checksum, which
/// covers them.
pub(crate) fn without(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| !matches!(k.as_str(), Some("kish" | "checksum")))
                .map(|(k, x)| (k.clone(), without(x)))
                .collect(),
        ),
        rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without).collect()),
        x => x.clone(),
    }
}

fn decode(b: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &b[..]).unwrap()
}

/// Whether `again`, the state this build saves on loading a kept state of
/// schema 74 or earlier and going on, is the current fixture's but for the
/// `kish` sums it started from the weights: as many sums as the current
/// fixture keeps, fewer in the kept state (`ew_cov`'s shrinkage keeps a
/// `kish` of its own, which goes on), every other byte the same.
pub(crate) fn only_the_sums(schema: u32, again: &[u8], current: &Fixture, f: &Fixture) -> bool {
    if schema > 74 {
        return false;
    }
    let (ours, theirs) = (decode(again), decode(&unhex(current.state)));
    let n = sums(&theirs);
    n > 0
        && sums(&ours) == n
        && sums(&decode(&unhex(f.state))) < n
        && bytes(&without(&ours)) == bytes(&without(&theirs))
}

/// `v`'s bytes: compared as bytes, since a `NaN` a state holds is not
/// equal to itself as a value.
fn bytes(v: &rmpv::Value) -> Vec<u8> {
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, v).unwrap();
    out
}

/// Tier (a) for a state [`only_the_sums`] holds: it saves bytes that load
/// back the same.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}
