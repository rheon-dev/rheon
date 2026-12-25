//! The half-life a windowed spec is told to pass: the one at which the rows
//! its window holds reach the noise gate's need by Kish's size.

use super::unreachable_gate_notices;
use crate::spec::Spec;

/// Ten features and the intercept at the default limit √2 need Kish's size
/// above 23. Forty rows of weights `2^(-j/h)` have `(Σw)²/Σw²` = 23 at `h` =
/// 8.637 (bisected here on the sums themselves), so a window of 40 rows whose
/// half-life shuts the gate is told to pass 8.64, and passing it is not told.
#[test]
fn a_window_holding_enough_rows_is_told_the_half_life_that_reaches_the_need() {
    let kish = |h: f64| {
        let w: Vec<f64> = (0..40).map(|j| 2f64.powf(-f64::from(j) / h)).collect();
        let sum: f64 = w.iter().sum();
        sum * sum / w.iter().map(|v| v * v).sum::<f64>()
    };
    let (mut low, mut high) = (1.0, 100.0);
    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        if kish(mid) > 23.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    assert!((low - 8.636_870_7).abs() < 1e-6, "{low}");
    let told = |half_life: &str| {
        let features: Vec<String> = (0..10).map(|j| format!("\"x{j}\"")).collect();
        let mut spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "window_size": 40}}, "targets": ["y"],
                "features": [{}], "half_life": {half_life}}}"#,
            features.join(", ")
        ))
        .unwrap();
        spec.check().unwrap();
        unreachable_gate_notices(&spec)
    };
    for half_life in ["5", "7.9"] {
        let said = told(half_life);
        assert_eq!(said.len(), 1, "{half_life}");
        assert!(
            said[0].contains("Increase half_life above 8.64,"),
            "{said:?}"
        );
    }
    assert!(told("8.64").is_empty());
}
