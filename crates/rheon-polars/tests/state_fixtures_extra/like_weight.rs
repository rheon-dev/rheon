//! The fixture of a weighted `like=`: its config, input and decode test.

use super::*;

/// `windows_cross_config` under `like=` a spec with a `weight` column, so a
/// row of weight 0 is read without entering any stamp (`Like::weight`).
fn windows_like_weight_config() -> WindowsConfig {
    let mut config = windows_cross_config();
    config.like = Some(
        serde_json::from_str(r#"{"spec": "m", "accept": ["mid", "w"], "weight": "w"}"#).unwrap(),
    );
    config
}

/// `window_cross_input` with weight 0 on the middle row of the stamp open
/// at the save (rows 77 to 79), so the state holds that row's mark in
/// `zero_weight_seqs`.
fn window_like_weight_input(df: &DataFrame) -> DataFrame {
    let mut out = window_cross_input(df);
    let w: Vec<f64> = out
        .column("w")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if i == SPLIT - 2 {
                0.0
            } else {
                v.unwrap_or(1.0)
            }
        })
        .collect();
    out.with_column(Column::new("w".into(), w)).unwrap();
    out
}

pub(super) fn windows_like_weight_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(
        windows_like_weight_config(),
        window_like_weight_input(&frame()),
    )
}

pub(super) fn windows_like_weight_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_like_weight_config(), bytes, input)
}

/// The `with_windows_like_weight` fixture freezes the two forms a weighted
/// `like=` writes: the spec's `weight` column in the call's `like`, and a
/// held zero-weight row's mark in `zero_weight_seqs`; and a fixture without
/// a weighted `like=` writes neither.
#[test]
fn the_like_weight_fixture_freezes_its_weight_and_zero_weight_rows() {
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
    let all = leaves_of("with_windows_like_weight");
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".like.weight") && v.as_str() == Some("w")),
        "no like weight in the file"
    );
    let marks: Vec<&rmpv::Value> = all
        .iter()
        .filter(|(p, _)| p.contains(".zero_weight_seqs."))
        .map(|(_, v)| v)
        .collect();
    assert!(!marks.is_empty(), "no zero-weight row held in the file");
    let plain = leaves_of("with_windows_cross");
    assert!(
        !plain
            .iter()
            .any(|(p, _)| p.contains("zero_weight_seqs") || p.ends_with(".like.weight")),
        "a fixture without a weighted like= writes its forms"
    );
}
