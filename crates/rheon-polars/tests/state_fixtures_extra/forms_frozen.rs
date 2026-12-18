//! Tests that a kept bank fixture freezes each new form it was written
//! for (hard rule 5: every form a layout can take held non-empty), moved
//! here from the root file to keep it under the repository's size cap for
//! a source file.

use super::*;

/// The `bank_robust_se_types` fixture freezes `robust_se_types`,
/// `max_state_bytes`, the `hc2` meat (`variants`), the cluster member's sums
/// and a quantile fit's density (`more`), and `LastRow`'s `se_coef_hc2` and
/// `se_coef_cluster` fields (hard rule 5: new forms held non-empty).
#[test]
fn the_robust_se_types_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_robust_se_types")
        .expect("the robust_se_types fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".robust_se_types.") && v.as_str() == Some("hc2")),
        "robust_se_types is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".max_state_bytes") && v.as_u64() == Some(131072)),
        "max_state_bytes is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".variants.") && v.as_f64().is_some_and(|x| x != 0.0)),
        "Sandwich variants are empty in the file"
    );
    // The cluster member's sums and a quantile fit's density (review 584,
    // M10-3).
    for part in [
        ".cluster.closed.",
        ".cluster.open.",
        ".density.kde",
        ".density.pos.",
    ] {
        assert!(
            all.iter()
                .any(|(p, v)| p.contains(part) && v.as_f64().is_some_and(|x| x != 0.0)),
            "{part} is empty in the file"
        );
    }
    for col in [
        ".last_row.se_coef_hc0.",
        ".last_row.se_coef_hc2.",
        ".last_row.se_coef_cluster.",
    ] {
        assert!(
            all.iter()
                .any(|(p, v)| p.contains(col) && v.as_f64().is_some_and(f64::is_finite)),
            "{col} is empty in the file"
        );
    }
}

/// The `bank_parent_prior` fixture freezes `prior_from`, `prior_weight`,
/// `prior_include_intercept = false`, column-mode `coef_prior`, and each
/// child's `dynamic_prior` non-empty.
#[test]
fn the_parent_prior_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_parent_prior")
        .expect("the bank_parent_prior fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.prior_from") && v.as_str() == Some("parent")),
        "model.prior_from is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.prior_weight") && v.as_f64() == Some(5.0)),
        "model.prior_weight is not in the file"
    );
    assert!(
        all.iter().any(|(p, v)| {
            p.ends_with(".model.prior_include_intercept") && v.as_bool() == Some(false)
        }),
        "model.prior_include_intercept=false is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.coef_prior") && v.as_str() == Some("p_col")),
        "model.coef_prior column is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".dynamic_prior.") && v.as_f64().is_some_and(f64::is_finite)),
        "dynamic_prior is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".fit_age") && v.as_str().is_some()),
        "fit_age is not in the file"
    );
    assert!(
        all.iter().any(|(p, v)| {
            p.contains(".prior_clock.solved_w.") && v.as_f64().is_some_and(|w| w > 0.0)
        }),
        "prior_clock.solved_w is not in the file"
    );
    assert!(
        all.iter().any(|(p, _)| p.contains(".prior_clock.newest.")),
        "prior_clock.newest is not in the file"
    );
}

/// The `bank_conformal_scores` fixture freezes every state form added for
/// streaming loss/interval scores, multi-level asymmetric conformal intervals,
/// and standalone conformal p-value rings (hard rule 5: non-empty forms).
#[test]
fn the_conformal_scores_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_conformal_scores")
        .expect("the bank_conformal_scores fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for (form, holds) in [
        (
            "multi-level asymmetric conformal trackers",
            (|p: &str, v: &rmpv::Value| {
                p.contains(".conformal_multi.")
                    && p.contains(".Asymmetric.")
                    && p.ends_with(".m_lo")
                    && v.as_f64().is_some_and(f64::is_finite)
            }) as fn(&str, &rmpv::Value) -> bool,
        ),
        ("streaming point scores (mae/pinball)", |p, v| {
            p.contains(".scores.") && p.ends_with(".mae") && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming pinball scores", |p, v| {
            p.contains(".scores.") && p.contains(".pinball.") && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming log_loss", |p, v| {
            p.contains(".scores.")
                && p.ends_with(".log_loss")
                && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming interval scores (width/winkler)", |p, v| {
            p.contains(".interval_scores.")
                && p.contains(".winkler.")
                && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("row-window conformal p-value ring", |p, v| {
            p.contains(".conformal_p.") && p.ends_with(".window.Rows") && v.as_u64() == Some(20)
        }),
        ("clock-window conformal p-value ring", |p, v| {
            p.contains(".conformal_p.")
                && p.contains(".entries.")
                && p.ends_with(".score")
                && v.as_f64().is_some_and(|x| x >= 0.0)
        }),
        ("top-level max_state_bytes", |p, v| {
            p.ends_with(".max_state_bytes") && v.as_u64() == Some(131_072)
        }),
    ] {
        assert!(all.iter().any(|(p, v)| holds(p, v)), "no leaf holds {form}");
    }
}
