//! The noise gate's bound forms (schema 76, PLAN 763): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the
//! repository's size cap for a source file.

use super::*;
use rheon_core::OnlineModel;

/// `rls_bound` writes its gate's form, `"bound"`, and every other `rls`
/// case none, the in-sample form a state saved before schema 76 loads as;
/// `kalman_bound`, `kalman_bound_root` and `kalman_bound_shared` write the
/// gate's sums, a pair a covariance (one under `share_p`), each `s₁` above
/// 0, and every
/// other `kalman` case none. Taken out, the same state reads the earlier
/// form, and its gate field moves: each form acts.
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
        if f.variant == "Rls" {
            let form = at(&v, &["model", "Rls", "inflation_form"]);
            assert_eq!(form.is_some(), f.name == "rls_bound", "{}", f.name);
        }
        if f.variant == "Kalman" {
            let gate = at(&v, &["model", "Kalman", "gate"]);
            let want = f.name.starts_with("kalman_bound");
            assert_eq!(gate.is_some(), want, "{}", f.name);
        }
    }
    let (_, v) = decode("rls_bound");
    assert_eq!(
        at(&v, &["model", "Rls", "inflation_form"]).and_then(rmpv::Value::as_str),
        Some("bound")
    );
    for (name, covariances) in [
        ("kalman_bound", 2),
        ("kalman_bound_root", 2),
        ("kalman_bound_shared", 1),
    ] {
        let (_, v) = decode(name);
        let s1 = at(&v, &["model", "Kalman", "gate", "s1"])
            .and_then(rmpv::Value::as_array)
            .unwrap();
        assert_eq!(s1.len(), covariances, "{name}");
        assert!(
            s1.iter().all(|x| x.as_f64().is_some_and(|x| x > 0.0)),
            "{name}: {s1:?}"
        );
    }
    for (name, variant, key) in [
        ("rls_bound", "Rls", "inflation_form"),
        ("kalman_bound", "Kalman", "gate"),
        ("kalman_bound_root", "Kalman", "gate"),
        ("kalman_bound_shared", "Kalman", "gate"),
    ] {
        let (f, mut v) = decode(name);
        let Some(rmpv::Value::Map(m)) = at_mut(&mut v, &["model", variant]) else {
            panic!("{name}: no model map");
        };
        m.retain(|(k, _)| k.as_str() != Some(key));
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        let gate = |bytes: &[u8]| -> Vec<f64> {
            let s: State = rmp_serde::from_slice(bytes).unwrap();
            let mut out = Vec::new();
            match variant {
                "Rls" => rheon_core::Rls::restore(&s)
                    .unwrap()
                    .error_inflation_into(&mut out),
                _ => rheon_core::Kalman::restore(&s)
                    .unwrap()
                    .error_inflation_into(&mut out),
            };
            out
        };
        let (old, ours) = (gate(&bytes), gate(&f.bytes()));
        let moved = old != ours;
        assert!(moved, "{name}: the form moves nothing");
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
