//! The fixture of carried cross-sections (task 712): each carried
//! statistic, both sides, weighted, with and without `max_age`, beside a
//! minimum and a maximum over the stamp's rows alone. New at schema 75,
//! whose window state 16 a version-15 state is without a carried operator:
//! every set kept before it converts to the current bytes exactly, and this
//! case has no kept file.

use super::*;

/// Every form of a carried cross-section: each statistic, both `closed`,
/// weighted and not, with and without `max_age`, beside a minimum and a
/// maximum over the stamp's rows alone.
fn windows_cross_carry_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "cm", "tree": ["cross_mean", ["col", "x0"], {"closed": "right", "weight": ["col", "w"], "carry": true}]},
               {"name": "cs", "tree": ["cross_std", ["col", "x0"], {"closed": "left", "bias": false, "carry": true, "max_age": 3.0}]},
               {"name": "csw", "tree": ["cross_std", ["col", "x0"], {"closed": "right", "bias": true, "weight": ["col", "w"], "carry": true, "max_age": 2.5}]},
               {"name": "cr", "tree": ["cross_rank", ["col", "x0"], {"closed": "right", "method": "average", "descending": false, "carry": true}]},
               {"name": "crl", "tree": ["cross_rank", ["col", "x0"], {"closed": "left", "method": "dense", "descending": true, "carry": true, "max_age": 4.0}]},
               {"name": "cq", "tree": ["cross_quantile", ["col", "x0"], {"closed": "left", "quantile": 0.3, "interpolation": "linear", "carry": true, "max_age": 2.0}]},
               {"name": "cmin", "tree": ["cross_min", ["col", "x0"], {"closed": "right", "carry": true}]},
               {"name": "cmax", "tree": ["cross_max", ["col", "x0"], {"closed": "left", "carry": true, "max_age": 3.0}]},
               {"name": "min", "tree": ["cross_min", ["col", "x0"], {"closed": "right"}]},
               {"name": "max", "tree": ["cross_max", ["col", "x0"], {"closed": "left"}]}
             ],
             "clock": "tc", "gap_cap": 100.0, "group": "k"}"#,
    )
    .unwrap()
}

/// Two rows a stamp from five groups, so a group is missing from most
/// stamps and now and then has both of a stamp's rows, with a step of four
/// stamps every thirty rows so that values age out; `x0`'s nulls and `w`'s
/// zeros leave a group with nothing.
fn window_cross_carry_input(df: &DataFrame) -> DataFrame {
    let n = df.height();
    let keys = ["a", "b", "c", "d", "e"];
    // A stamp ends at the save (`SPLIT`), so the run resumes at the next
    // one with rows 78 and 79's stamp still open.
    let tc: Vec<f64> = (0..n).map(|i| (i / 2 + 3 * (i / 30)) as f64).collect();
    let k: Vec<&str> = (0..n).map(|i| keys[(3 * i + i / 7) % 5]).collect();
    let mut out = df.select(["x0", "w"]).unwrap();
    out.with_column(Column::new("tc".into(), tc)).unwrap();
    out.with_column(Column::new("k".into(), k)).unwrap();
    out
}

pub(super) fn windows_cross_carry_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(
        windows_cross_carry_config(),
        window_cross_carry_input(&frame()),
    )
}

pub(super) fn windows_cross_carry_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_cross_carry_config(), bytes, input)
}

/// The `with_windows_cross_carry` fixture freezes every form of a carried
/// cross-section's state (task 712): each carried operator's living
/// entries, the open stamp's rows not yet taken under `"left"` and for a
/// rank under `"right"`, and the definitions' `carry`, `max_age` and the
/// new statistics.
#[test]
fn the_carried_cross_fixture_freezes_every_form_of_its_state() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "with_windows_cross_carry")
        .expect("the with_windows_cross_carry fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for part in [".carry.", ".entries.", ".pending.", ".max_age"] {
        assert!(
            all.iter().any(|(p, v)| p.contains(part) && !v.is_nil()),
            "no {part} held in the file"
        );
    }
    for stat in ["min", "max"] {
        assert!(
            all.iter().any(|(_, v)| v.as_str() == Some(stat)),
            "no {stat} statistic in the file"
        );
    }
    // Every carried operator keeps entries: eight, the stamp's own two
    // minima and maxima keeping none.
    let carried = all
        .iter()
        .filter(|(p, _)| p.contains(".carry.") && p.ends_with(".entries.0.0"))
        .count();
    assert_eq!(carried, 8, "{all:?}");
}
