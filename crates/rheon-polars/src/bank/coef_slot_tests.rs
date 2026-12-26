//! What each coefficient of a spec says it belongs to.

use super::*;
use crate::Spec;

type Slot<'a> = (
    Option<&'a str>,
    Option<usize>,
    Option<usize>,
    Option<&'a str>,
    Option<&'a str>,
);

/// `(target, cluster, state, class, arm)` of each slot of a spec, one for
/// each run of fields that share them.
fn slots(
    model: &str,
    targets: &str,
) -> Vec<(
    Option<String>,
    Option<usize>,
    Option<usize>,
    Option<String>,
    Option<String>,
)> {
    let spec: Spec = serde_json::from_str(&format!(
        r#"{{"name": "c", "model": {model}, "targets": {targets},
            "features": ["x0", "x1"], "half_life": 20.0}}"#
    ))
    .unwrap();
    let mut out: Vec<_> = coef_fields(&spec)
        .into_iter()
        .map(|f| (f.target, f.cluster, f.state, f.class, f.arm))
        .collect();
    out.dedup();
    out
}

fn want(
    of: &[Slot],
) -> Vec<(
    Option<String>,
    Option<usize>,
    Option<usize>,
    Option<String>,
    Option<String>,
)> {
    of.iter()
        .map(|&(t, c, s, k, a)| {
            (
                t.map(String::from),
                c,
                s,
                k.map(String::from),
                a.map(String::from),
            )
        })
        .collect()
}

/// `kmeans`' centres and `gmm`'s components sit in `cluster`, `hmm`'s state
/// means in `state`, with no target; `ew_class`'s classes and `bandit`'s
/// arms name the label column or the reward as their target; any other
/// model's slot names its target alone.
#[test]
fn each_slot_names_what_its_coefficients_belong_to() {
    assert_eq!(
        slots(r#"{"type": "kmeans", "n_clusters": 2}"#, r#"["x0"]"#),
        want(&[
            (None, Some(0), None, None, None),
            (None, Some(1), None, None, None)
        ])
    );
    assert_eq!(
        slots(r#"{"type": "gmm", "n_components": 2}"#, r#"["x0"]"#),
        want(&[
            (None, Some(0), None, None, None),
            (None, Some(1), None, None, None)
        ])
    );
    assert_eq!(
        slots(
            r#"{"type": "hmm", "n_components": 2, "precision_prior": 0.1}"#,
            r#"["x0"]"#
        ),
        want(&[
            (None, None, Some(0), None, None),
            (None, None, Some(1), None, None)
        ])
    );
    assert_eq!(
        slots(
            r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 0.1}"#,
            r#"["y"]"#
        ),
        want(&[
            (Some("y"), None, None, Some("a"), None),
            (Some("y"), None, None, Some("b"), None),
        ])
    );
    assert_eq!(
        slots(
            r#"{"type": "bandit", "arms": ["a", "b"], "policy": "linucb"}"#,
            r#"["y", "arm"]"#
        ),
        want(&[
            (Some("y"), None, None, None, Some("a")),
            (Some("y"), None, None, None, Some("b")),
        ])
    );
    assert_eq!(
        slots(r#"{"type": "ewridge"}"#, r#"["y", "z"]"#),
        want(&[
            (Some("y"), None, None, None, None),
            (Some("z"), None, None, None, None),
        ])
    );
}
