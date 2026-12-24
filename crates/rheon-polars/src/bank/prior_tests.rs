//! `write_ready_coefs` on the one fit no bank of this build can hold: a
//! bounded one under a parent's prior that 2.2.0 solved, with nothing for the
//! noise gate to read. `tests/prior_handover.rs` holds the rest.

use super::*;
use crate::stream::{AnyModel, write_ready_coefs};
use rheon_core::{EwRidge, OnlineModel, State};

/// `v`'s field `key`.
fn at<'a>(v: &'a mut rmpv::Value, key: &str) -> &'a mut rmpv::Value {
    let rmpv::Value::Map(m) = v else {
        panic!("no map around {key}")
    };
    let field = m.iter_mut().find(|(k, _)| k.as_str() == Some(key));
    &mut field.unwrap_or_else(|| panic!("no {key}")).1
}

/// The middle of a chain in a 2.2.0 state is served beside its parent's
/// prior until its next solve, and hands its coefficients down as long.
/// Without a parent (a `coef_prior` column's fit, which 2.2.0 withheld) it
/// hands down nothing.
#[test]
fn a_fit_with_no_readiness_is_handed_down_beside_its_parents_prior() {
    let spec = |text: &str| serde_json::from_str::<Spec>(text).unwrap();
    let mut bank = crate::Bank::new(vec![
        spec(
            r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
                "half_life": "inf"}"#,
        ),
        spec(
            r#"{"name": "c", "model": {"type": "ewridge", "prior_from": "p", "prior_weight": 1.0,
                "coef_min": -1.0, "coef_max": 1.0}, "targets": ["y"], "features": ["x"],
                "half_life": "inf"}"#,
        ),
    ])
    .unwrap();
    let x: Vec<f64> = (0..20).map(|i| (i % 5) as f64 - 2.0).collect();
    let y: Vec<f64> = (0..20)
        .map(|i| 0.3 * x[i as usize] + (i % 3) as f64)
        .collect();
    bank.fit_predict(&df!("x" => x, "y" => y).unwrap()).unwrap();
    let stream = bank.states[1].values().next().unwrap();
    let Some((_, AnyModel::EwRidge(new))) = stream.first_model() else {
        panic!("not an ewridge")
    };
    let bytes = rmp_serde::to_vec_named(&new.state()).unwrap();
    let mut file = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let ready = at(at(at(&mut file, "model"), "EwRidge"), "ready");
    let nan = || rmpv::Value::from(f64::NAN);
    *at(ready, "edf") = vec![nan()].into();
    *at(ready, "support") = vec![rmpv::Value::Array(vec![nan(), nan()])].into();
    *at(ready, "system_of") = vec![rmpv::Value::from(usize::MAX as u64)].into();
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &file).unwrap();
    let old = EwRidge::restore(&rmp_serde::from_slice::<State>(&bytes).unwrap()).unwrap();
    assert_eq!(old.unjudged_slots(), [0]);
    let beta = old.coefficients().unwrap()[0].clone();

    // What each fit hands down at `limit`, with its own parent's
    // coefficients or with none.
    let reads = |m: &EwRidge, limit: f64, up: Option<&[f64]>| {
        let mut dst = vec![0.0; 2];
        write_ready_coefs(
            &AnyModel::EwRidge(Box::new(m.clone())),
            1,
            2,
            &[0.0],
            0.0,
            1.0,
            limit,
            up,
            &mut Vec::new(),
            &mut dst,
        );
        dst.iter().all(|v| v.is_finite()).then_some(dst)
    };
    let up = [0.9, 0.3];
    let (handed, default) = (Some(beta), std::f64::consts::SQRT_2);
    assert_eq!(reads(&old, default, Some(&up)), handed);
    assert_eq!(reads(&old, default, None), None);
    assert_eq!(reads(&old, f64::INFINITY, None), handed);
    // This build's own fit of the same rows is judged, its ratio 1.047, and
    // at a limit the ratio equals it is withheld, as the parent's rows are.
    let mut ratio = Vec::new();
    assert!(new.inflation_with_prior_into(None, &mut ratio, f64::NEG_INFINITY));
    for up in [Some(&up[..]), None] {
        assert_eq!(reads(new, 1.05, up), handed);
        assert_eq!(reads(new, 1.04, up), None);
        assert_eq!(reads(new, ratio[0].next_up(), up), handed);
        assert_eq!(reads(new, ratio[0], up), None);
    }
}
