//! Kept bank fixtures with an `rls` or a linear-Gaussian `kalman` spec that
//! leaves its noise gate's form to the default (PLAN 763, schema 76; rule
//! 5's eighty-second exception, granted 2026-12-18). Before schema 76
//! that gate was off by default (`max_error_inflation = inf`, pinned from
//! 74) and read the in-sample form (`rls`) or each row's own variance
//! (`kalman`), with the default `min_weight` floor of a row a coefficient.
//! A kept bank keeps the defaults it resolved: its specs load pinned to the
//! form they read (`error_inflation_form = "in_sample"` or `"per_row"`, and
//! before 74 2.1.0's `inf` with it), so its existing groups and any group
//! met after the load go on as they did, to the bit. The current fixture of
//! the same case was built with the start gate on the bound at `√2`,
//! so the kept state cannot save its bytes: each loads, saves bytes that
//! load back the same (tier (a)), holds the released form in each such
//! spec's pins, and continues its frames to the bit, each such spec's
//! fields held to the kept frames rather than the current fixture's.

use super::*;

/// The names of the kept state's specs that take the gate's form and leave
/// it to the default: none from schema 76.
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

/// A spec's map: `name`, `model` with its `type`, and the given fields.
fn collect(v: &rmpv::Value, out: &mut Vec<String>) {
    match v {
        rmpv::Value::Map(m) => {
            if let (Some(name), Some(rmpv::Value::Map(model))) = (get(m, "name"), get(m, "model")) {
                let word = |k: &str| get(model, k).and_then(rmpv::Value::as_str);
                let takes = match word("type") {
                    Some("rls") => true,
                    Some("kalman") => {
                        matches!(word("family"), None | Some("gaussian"))
                            && matches!(word("link"), None | Some("identity"))
                    }
                    _ => false,
                };
                let given = get(m, "error_inflation_form").is_some_and(|v| !v.is_nil());
                if takes && !given {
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
    let forms: Vec<&str> = all
        .iter()
        .filter(|(p, _)| p.ends_with(".pinned.error_inflation_form"))
        .filter_map(|(_, v)| v.as_str())
        .filter(|w| *w != "bound")
        .collect();
    assert!(
        forms.len() >= specs(f.schema, f).len(),
        "{what}: {forms:?} pinned for {:?}",
        specs(f.schema, f)
    );
    // An `rls` that leaves `delta` out keeps the prior of one row it was
    // fitted with (PLAN 906).
    let at = |path: String| all.iter().find(|(p, _)| *p == path).map(|(_, v)| v);
    for (path, _) in all.iter().filter(|(_, v)| v.as_str() == Some("rls")) {
        let Some(spec) = path.strip_suffix(".model.type") else {
            continue;
        };
        if at(format!("{spec}.model.delta")).is_none_or(rmpv::Value::is_nil) {
            let pin = at(format!("{spec}.pinned.rls_delta")).and_then(rmpv::Value::as_f64);
            assert_eq!(pin, Some(1.0), "{what}{spec}");
        }
    }
}

/// The frame a kept state's fields moved since its schema are read from:
/// `now`, but for the specs [`specs`] names, whose fit the current fixture
/// gates otherwise.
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
