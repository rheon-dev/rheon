//! The half-life and ceiling of a windowed spec (PLAN 1137): judged by
//! `stream_kish` over the learned rows the window actually holds at prediction
//! time (`ceil(W) - 1` under `closed = "right"`, `floor(W)` under `"both"`).

use super::unreachable_gate_notices;
use crate::spec::Spec;

fn exact_half_life_for(rows: u32, need: f64) -> f64 {
    let kish = |h: f64| {
        let w: Vec<f64> = (0..rows).map(|j| 2f64.powf(-f64::from(j) / h)).collect();
        let sum: f64 = w.iter().sum();
        sum * sum / w.iter().map(|v| v * v).sum::<f64>()
    };
    let (mut low, mut high) = (1.0, 100.0);
    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        if kish(mid) > need {
            high = mid;
        } else {
            low = mid;
        }
    }
    low
}

/// Ten features and the intercept at the default limit √2 need Kish's size
/// above 23. Under `closed = "right"`, `window_size = 40` holds 39 learned
/// rows whose `(Σw)²/Σw²` hits 23 at `h = 8.718` (and under `closed = "both"`,
/// 40 learned rows at `h = 8.637`). Every half-life below the ceiling —
/// including the `8.0..=8.71` band where both `rows` and `(1+λ)/(1-λ)` exceed
/// 23 individually — is announced with `window_size 40 with half_life ...` and
/// told to pass the exact half-life that opens the gate.
#[test]
fn a_window_holding_enough_rows_is_told_the_half_life_that_reaches_the_need() {
    assert!((exact_half_life_for(39, 23.0) - 8.718_063_7).abs() < 1e-6);
    assert!((exact_half_life_for(40, 23.0) - 8.636_870_7).abs() < 1e-6);
    let told = |half_life: &str, closed: &str| {
        let features: Vec<String> = (0..10).map(|j| format!("\"x{j}\"")).collect();
        let mut spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "window_size": 40{closed}}}, "targets": ["y"],
                "features": [{}], "half_life": {half_life}}}"#,
            features.join(", ")
        ))
        .unwrap();
        spec.check().unwrap();
        unreachable_gate_notices(&spec)
    };
    for half_life in ["5", "7.9", "8", "8.3", "8.63", "8.64", "8.71"] {
        let said = told(half_life, "");
        assert_eq!(said.len(), 1, "{half_life}");
        assert!(
            said[0].contains(&format!("window_size 40 with half_life {half_life} keeps"))
                && said[0].contains("Increase half_life above 8.72,"),
            "{half_life}: {said:?}"
        );
    }
    // At half_life = 8.3, geometric_kish = 23.96 > 23 so enlarging window_size
    // to 48 (47 learned rows) also opens the gate.
    let at_83 = told("8.3", "");
    assert!(
        at_83[0].contains("increase window_size to at least 48,"),
        "{at_83:?}"
    );
    assert!(told("8.72", "").is_empty());

    let both = r#", "closed": "both""#;
    for half_life in ["5", "8", "8.63"] {
        let said = told(half_life, both);
        assert_eq!(said.len(), 1, "both {half_life}");
        assert!(
            said[0].contains("Increase half_life above 8.64,"),
            "both {half_life}: {said:?}"
        );
    }
    let at_83_both = told("8.3", both);
    assert!(
        at_83_both[0].contains("increase window_size to at least 47,"),
        "{at_83_both:?}"
    );
    assert!(told("8.64", both).is_empty());

    // Extreme short half-life where `lam = 2^(-1/half_life)` underflows to 0.0:
    // `window_size = 1` (0 learned rows) must still announce (no `inf * 0 = NaN`),
    // and `window_size = 40` (39 learned rows) must still suggest `half_life > 8.72`.
    let underflow_40 = told("1e-10", "");
    assert_eq!(underflow_40.len(), 1, "{underflow_40:?}");
    assert!(
        underflow_40[0].contains("Increase half_life above 8.72 "),
        "{underflow_40:?}"
    );
    let features: Vec<String> = (0..10).map(|j| format!("\"x{j}\"")).collect();
    let mut zero_win: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge", "window_size": 1}}, "targets": ["y"],
            "features": [{}], "half_life": 1e-10}}"#,
        features.join(", ")
    ))
    .unwrap();
    zero_win.check().unwrap();
    let underflow_1 = unreachable_gate_notices(&zero_win);
    assert_eq!(underflow_1.len(), 1, "{underflow_1:?}");
    assert!(underflow_1[0].contains("at or below 0,"), "{underflow_1:?}");
}
