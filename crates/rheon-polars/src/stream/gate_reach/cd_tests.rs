//! The unreachable-gate notice at a limit other than √2, where `max² - 1` is
//! not 1.

use super::unreachable_gate_notices;
use crate::spec::Spec;

/// A half-life of 2 rows holds Kish's size below `(1 + λ)/(1 - λ)` = 5.83;
/// 11 coefficients at a limit of 2 need more than `1 + 11 · 4/3` = 15.67,
/// and a fit would open the gate below `(5.83 - 1) · 3/4` = 3.62 effective
/// degrees of freedom.
#[test]
fn the_degrees_of_freedom_named_are_the_ceilings_share_at_the_limit() {
    let features: Vec<String> = (0..10).map(|j| format!("\"x{j}\"")).collect();
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": [{}], "half_life": 2, "max_error_inflation": 2}}"#,
        features.join(", ")
    ))
    .unwrap();
    s.check().unwrap();
    let said = unreachable_gate_notices(&s);
    assert_eq!(said.len(), 1, "{said:?}");
    for part in [
        "below 5.83",
        "need more than 15.7",
        "effective degrees of freedom below 3.62.",
    ] {
        assert!(said[0].contains(part), "{part}: {}", said[0]);
    }
}
