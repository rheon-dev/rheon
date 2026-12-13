//! The fixture of centered `ewm_quantile` / `rewm_quantile` sketches:
//! fixed numeric anchor and `"first"` per-stretch anchor across groups.

use super::*;

fn windows_quantile_center_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "fixed", "tree": ["ewm_quantile", ["+", ["lit", 100.0], ["col", "mid"]], {"half_life": 5.0, "quantile": 0.5, "center": 100.0}]},
               {"name": "first_run", "tree": ["ewm_quantile", ["+", ["lit", 100.0], ["col", "mid"]], {"half_life": 5.0, "quantile": 0.5, "center": "first"}]},
               {"name": "first_win", "tree": ["ewm_quantile", ["+", ["lit", 100.0], ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.9, "center": "first"}]},
               {"name": "first_ahead", "tree": ["rewm_quantile", ["+", ["lit", 100.0], ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.25, "center": "first"}]}
             ],
             "clock": "t", "group": "g", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

pub(super) fn windows_quantile_center_first() -> (Vec<u8>, DataFrame) {
    let df = frame().select(["t", "g", "mid"]).unwrap();
    windows_first_of(windows_quantile_center_config(), df)
}

pub(super) fn windows_quantile_center_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_quantile_center_config(), bytes, input)
}

/// The `with_windows_quantile_center` fixture freezes both non-default
/// `quantile_center` forms (`Fixed(100.0)` and `First`) and the per-group
/// stretch `origin`s, while the default `with_windows_quantile` fixture
/// writes neither field.
#[test]
fn the_quantile_center_fixture_freezes_fixed_and_first_anchors() {
    if regenerating() {
        return;
    }
    let leaves_of = |name: &str| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("the {name} fixture"));
        let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
        let mut all = Vec::new();
        leaves(&v, "", &mut all);
        all
    };
    let all = leaves_of("with_windows_quantile_center");
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".quantile_center.fixed") && v.as_f64() == Some(100.0)),
        "no fixed quantile_center in the file"
    );
    assert_eq!(
        all.iter()
            .filter(|(p, v)| p.ends_with(".quantile_center") && v.as_str() == Some("first"))
            .count(),
        3,
        "expected three first-centered quantile operators in the file"
    );
    let origins: Vec<f64> = all
        .iter()
        .filter(|(p, _)| p.ends_with(".origin"))
        .filter_map(|(_, v)| v.as_f64())
        .collect();
    assert!(
        origins.len() >= 3 && origins.iter().all(|x| x.is_finite() && *x > 50.0),
        "expected finite per-group stretch origins in the file, got {origins:?}"
    );
    let default_q = leaves_of("with_windows_quantile");
    assert!(
        !default_q
            .iter()
            .any(|(p, _)| p.contains("quantile_center") || p.ends_with(".origin")),
        "default center=0.0 fixture must omit quantile_center and origin"
    );
}
