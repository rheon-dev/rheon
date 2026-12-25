//! A bounded `ewridge` fit 2.2.0 solved under a prior, with nothing for the
//! noise gate to read (no build of this one leaves such a fit): beside its
//! parent's prior it is served until a solve records what the gate reads,
//! and under a column `coef_prior` it is gated as any plain fit.

use super::*;
use crate::stream::AnyModel;
use rheon_core::{EwRidge, OnlineModel, State};

/// `v`'s field `key`.
fn at<'a>(v: &'a mut rmpv::Value, key: &str) -> &'a mut rmpv::Value {
    let rmpv::Value::Map(m) = v else {
        panic!("no map around {key}")
    };
    let field = m.iter_mut().find(|(k, _)| k.as_str() == Some(key));
    &mut field.unwrap_or_else(|| panic!("no {key}")).1
}

/// `model` as 2.2.0 would have saved it: its fit solved, its readiness gone.
fn as_2_2_0(model: &EwRidge) -> EwRidge {
    let bytes = rmp_serde::to_vec_named(&model.state()).unwrap();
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
    old
}

/// Twenty rows of one feature, a column prior beside them and a row a unit of
/// the clock.
fn rows() -> DataFrame {
    let x: Vec<f64> = (0..20).map(|i| (i % 5) as f64 - 2.0).collect();
    let y: Vec<f64> = (0..20)
        .map(|i| 0.3 * x[i as usize] + (i % 3) as f64)
        .collect();
    let pc: ListChunked = (0..20)
        .map(|_| Some(Series::new("".into(), &[1.0, 0.3])))
        .collect();
    let t: Vec<f64> = (0..20).map(f64::from).collect();
    let mut df = df!("t" => t, "x" => x, "y" => y).unwrap();
    df.with_column(pc.into_series().with_name("pc".into()).into())
        .unwrap();
    df
}

const PARENT: &str = r#"{"name": "p", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "half_life": "inf"}"#;

/// A child bounded to `[-1, 1]` whose gate (at most 1.001) its own fit of the
/// twenty rows fails, beside a prior or not; `prior` names where its prior
/// comes from.
fn child(prior: &str) -> String {
    format!(
        r#"{{"name": "c", "model": {{"type": "ewridge", {prior}, "prior_weight": 1.0,
            "coef_min": -1.0, "coef_max": 1.0, "solve_every": 0.0,
            "max_rows_between_solves": 1}}, "targets": ["y"], "features": ["x"],
            "half_life": "inf", "max_error_inflation": 1.001}}"#
    )
}

/// The prediction of one more row, at `t`, and its `withheld_reason`, the
/// child's fit then being what 2.2.0 left where `old`, else as this build
/// leaves it.
fn next_row(specs: &[&str], t: f64, old: bool) -> (Option<f64>, Option<String>) {
    let specs: Vec<Spec> = specs
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&rows()).unwrap();
    let child = specs.len() - 1;
    if old {
        let stream = bank.states[child].values_mut().next().unwrap();
        let AnyModel::EwRidge(new) = &stream.models[0].1 else {
            panic!("not an ewridge")
        };
        let as_old = as_2_2_0(new);
        stream.models[0].1 = AnyModel::EwRidge(Box::new(as_old));
    }
    let mut next = rows().slice(3, 1);
    next.with_column(Series::new("t".into(), &[t]).into())
        .unwrap();
    let out = bank.fit_predict(&next).unwrap();
    let fields = out[child].struct_().unwrap();
    let pred = fields.field_by_name("pred_y").unwrap();
    let reason = fields
        .field_by_name("withheld_reason")
        .unwrap()
        .cast(&DataType::String)
        .unwrap();
    (
        pred.f64().unwrap().get(0).filter(|p| p.is_finite()),
        reason.str().unwrap().get(0).map(str::to_string),
    )
}

/// What the child predicts of that row with no gate to withhold it: the
/// prediction of its own fit, which the 2.2.0 one serves as it is.
fn ungated(specs: &[&str], t: f64) -> f64 {
    let open: Vec<String> = specs
        .iter()
        .map(|s| {
            s.replace(
                r#""max_error_inflation": 1.001"#,
                r#""max_error_inflation": 1e300"#,
            )
        })
        .collect();
    let open: Vec<&str> = open.iter().map(String::as_str).collect();
    let (pred, reason) = next_row(&open, t, false);
    assert_eq!(reason, None, "no gate withholds");
    pred.expect("a prediction")
}

#[test]
fn a_fit_with_no_readiness_is_served_beside_its_parents_prior() {
    let child = child(r#""prior_from": "p""#);
    let specs = [PARENT, child.as_str()];
    let want = ungated(&specs, 20.0);
    assert_eq!(next_row(&specs, 20.0, true), (Some(want), None));
}

/// Under a window whose oldest rows have left it by the next row, that row's
/// read solves the fit again, and records what the gate reads: it is served
/// under its parent's prior all the same.
#[test]
fn a_fit_the_rows_own_read_solves_is_served_beside_its_parents_prior() {
    let clocked = r#""clock": "t", "gap_cap": 100.0, "half_life""#;
    let window = r#""type": "ewridge", "window_size": 20.0"#;
    let windowed = |spec: &str| {
        spec.replacen(r#""half_life""#, clocked, 1)
            .replacen(r#""type": "ewridge""#, window, 1)
    };
    let parent = windowed(PARENT);
    let child = windowed(&child(r#""prior_from": "p""#));
    let specs = [parent.as_str(), child.as_str()];
    let want = ungated(&specs, 25.0);
    assert_eq!(next_row(&specs, 25.0, true), (Some(want), None));
}

#[test]
fn a_fit_with_no_readiness_under_a_column_prior_is_gated() {
    let child = child(r#""coef_prior": "pc""#);
    assert_eq!(
        next_row(&[&child], 20.0, true),
        (None, Some("above_max_error_inflation".to_string()))
    );
}
