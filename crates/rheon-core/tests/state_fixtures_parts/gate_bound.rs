//! The noise gate's bound forms (schema 76, PLAN 763, 901): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the
//! repository's size cap for a source file.

use super::*;
use rheon_core::OnlineModel;

/// The cases on the bound write their gate, and no other `rls` or `kalman`
/// case does, the form a state saved before schema 76 loads as: `rls` its
/// form, `"bound"`, and one start gate, `kalman` one a target (under
/// `share_p` too) and the rows' weight a covariance while one waits. A
/// `_start` case is saved with every gate closed at its two sums, both above
/// 0, `_late` with one open and one closed, the others with every gate open. Taken out, a closed `kalman`
/// reads the earlier form, and its gate field moves; an `rls` without its
/// gate, or its form, is refused.
#[test]
fn the_bounds_forms_are_written_and_act() {
    if regenerating() {
        return;
    }
    let decode = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        (f, rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap())
    };
    for f in frozen::ALL {
        let v = rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap();
        let want = f.name.starts_with("rls_bound") || f.name.starts_with("kalman_bound");
        let keys: &[&str] = match f.variant {
            "Rls" => &["inflation_form", "start"],
            "Kalman" => &["gate"],
            _ => continue,
        };
        for key in keys {
            let has = at(&v, &["model", f.variant, key]).is_some();
            assert_eq!(has, want, "{} {key}", f.name);
        }
    }
    let (_, v) = decode("rls_bound");
    assert_eq!(
        at(&v, &["model", "Rls", "inflation_form"]).and_then(rmpv::Value::as_str),
        Some("bound")
    );
    for (name, path, gates) in [
        ("rls_bound", &["model", "Rls", "start"][..], 1),
        ("rls_bound_start", &["model", "Rls", "start"], 1),
        ("kalman_bound", &["model", "Kalman", "gate", "start"], 2),
        (
            "kalman_bound_start",
            &["model", "Kalman", "gate", "start"],
            2,
        ),
        (
            "kalman_bound_root",
            &["model", "Kalman", "gate", "start"],
            2,
        ),
        (
            "kalman_bound_shared",
            &["model", "Kalman", "gate", "start"],
            2,
        ),
        (
            "kalman_bound_shared_start",
            &["model", "Kalman", "gate", "start"],
            2,
        ),
    ] {
        let (_, v) = decode(name);
        let rows = at(&v, path).and_then(rmpv::Value::as_array).unwrap();
        assert_eq!(rows.len(), gates, "{name}");
        for r in rows {
            if name.ends_with("_start") {
                let sums = r.as_array().unwrap_or_else(|| panic!("{name}: {rows:?}"));
                assert_eq!(sums.len(), 2, "{name}: {rows:?}");
                for x in sums {
                    assert!(x.as_f64().is_some_and(|x| x > 0.0), "{name}: {rows:?}");
                }
            } else {
                assert!(r.is_nil(), "{name}: {rows:?}");
            }
        }
    }
    // Each target's rows held stand beside its closed gate, and no other.
    for (name, closed) in [
        ("kalman_bound", [false, false]),
        ("kalman_bound_start", [true, true]),
        ("kalman_bound_shared_start", [true, true]),
        ("kalman_bound_shared_late", [false, true]),
    ] {
        let (_, v) = decode(name);
        for key in ["start", "held"] {
            let list = at(&v, &["model", "Kalman", "gate", key])
                .and_then(rmpv::Value::as_array)
                .unwrap();
            let is: Vec<bool> = list.iter().map(|r| !r.is_nil()).collect();
            assert_eq!(is, closed, "{name} {key}");
        }
    }
    let without = |name: &str, variant: &str, key: &str| {
        let (f, mut v) = decode(name);
        let Some(rmpv::Value::Map(m)) = at_mut(&mut v, &["model", variant]) else {
            panic!("{name}: no model map");
        };
        m.retain(|(k, _)| k.as_str() != Some(key));
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        (f, rmp_serde::from_slice::<State>(&bytes).unwrap())
    };
    for name in ["rls_bound", "rls_bound_start"] {
        for key in ["inflation_form", "start"] {
            let (_, s) = without(name, "Rls", key);
            assert!(rheon_core::Rls::restore(&s).is_err(), "{name} {key}");
        }
    }
    let ratio = |s: &State| {
        let mut out = Vec::new();
        rheon_core::Kalman::restore(s)
            .unwrap()
            .error_inflation_into(&mut out);
        out
    };
    for name in ["kalman_bound_start", "kalman_bound_shared_start"] {
        let (f, s) = without(name, "Kalman", "gate");
        let ours: State = rmp_serde::from_slice(&f.bytes()).unwrap();
        assert_ne!(ratio(&s), ratio(&ours), "{name}");
    }
}

fn at_mut<'a>(v: &'a mut rmpv::Value, path: &[&str]) -> Option<&'a mut rmpv::Value> {
    path.iter().try_fold(v, |v, key| match v {
        rmpv::Value::Map(m) => m
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v),
        _ => None,
    })
}
