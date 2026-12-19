//! Kept bank fixtures with a `hoeffding_tree_regressor` spec that leaves
//! `leaf_prediction` to the default (schema 76; the user's "Adaptive
//! everywhere", 2026-12-19; rule 5's ninetieth exception). Before schema 76
//! a spec without the key read mean leaves, which a saved tree writes as no
//! key at all; from 76 a spec without it reads adaptive leaves, as the
//! Python builder always wrote. A kept bank keeps the default it resolved:
//! each such spec loads pinned to `leaf_prediction = "mean"`, so its
//! existing groups and any group met after the load go on as they did, to
//! the bit. The current fixture of the same case was built with adaptive
//! leaves, so the kept state cannot save its bytes: each loads, saves bytes
//! that load back the same (tier (a)), holds `"mean"` in each such spec's
//! pins, and continues its frames to the bit, each such spec's fields held
//! to the kept frames rather than the current fixture's.

use super::*;

/// The names of the kept state's tree specs that leave `leaf_prediction`
/// to the default: none from schema 76.
pub(crate) fn specs(schema: u32, f: &Fixture) -> Vec<String> {
    let mut out = Vec::new();
    if schema < 76 {
        collect(
            &rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap(),
            &mut out,
        );
    }
    out
}

pub(crate) fn kept(schema: u32, f: &Fixture) -> bool {
    !specs(schema, f).is_empty()
}

fn get<'a>(m: &'a [(rmpv::Value, rmpv::Value)], key: &str) -> Option<&'a rmpv::Value> {
    m.iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|e| &e.1)
}

/// A spec's map: `name`, and `model` with its `type` and given fields.
fn collect(v: &rmpv::Value, out: &mut Vec<String>) {
    match v {
        rmpv::Value::Map(m) => {
            if let (Some(name), Some(rmpv::Value::Map(model))) = (get(m, "name"), get(m, "model")) {
                let tree = get(model, "type").and_then(rmpv::Value::as_str)
                    == Some("hoeffding_tree_regressor");
                let given = get(model, "leaf_prediction").is_some_and(|v| !v.is_nil());
                if tree && !given {
                    out.push(name.as_str().unwrap().to_owned());
                }
            }
            for (_, x) in m {
                collect(x, out);
            }
        }
        rmpv::Value::Array(a) => {
            for x in a {
                collect(x, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let v = rmpv::decode::read_value(&mut &again[..]).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let means = all
        .iter()
        .filter(|(p, _)| p.ends_with(".pinned.leaf_prediction"))
        .filter(|(_, v)| v.as_str() == Some("mean"))
        .count();
    assert!(
        means >= specs(f.schema, f).len(),
        "{what}: {means} pinned mean for {:?}",
        specs(f.schema, f)
    );
}

/// The frame a kept state's fields moved since its schema are read from:
/// `now`, but for the specs [`specs`] names, whose leaves the current
/// fixture reads otherwise.
pub(crate) fn since(schema: u32, f: &Fixture, now: DataFrame, got: &DataFrame) -> DataFrame {
    let names = specs(schema, f);
    if names.is_empty() {
        return now;
    }
    let columns: Vec<Column> = now
        .columns()
        .iter()
        .map(|c| match got.column(c.name()) {
            Ok(g) if names.iter().any(|n| n == c.name().as_str()) => g.clone(),
            _ => c.clone(),
        })
        .collect();
    DataFrame::new(now.height(), columns).unwrap()
}
