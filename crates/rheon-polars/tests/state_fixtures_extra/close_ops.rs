//! Frozen state fixtures for `group_close = ["idle"]` and `["flag"]` in
//! `with_windows` and `merge` (PLAN 718; hard rule 5: every new persisted
//! form held non-empty in its fixture).
//!
//! The forms: a window run's call keeps `group_close`, `group_idle` and
//! `group_close_on`, and its core a closed group's slot, vacant (a group
//! with no key) until a new key takes it; a merge keeps the newest clock it
//! merged under `"idle"`, and none of the groups it closed. Neither layout
//! moves for a call without the rules: each field is left out when unset.

use super::*;

/// Keys `a` and `b` throughout; `c` until row 30, closed by the save and
/// not back, so its slot is vacant at the save; `d` in bursts, closed and
/// back again on each side of the save.
fn key(i: usize) -> &'static str {
    match i {
        _ if (0..10).contains(&i) || (40..50).contains(&i) || (85..95).contains(&i) => "d",
        _ if i < 30 && i % 3 == 2 => "c",
        _ if i.is_multiple_of(2) => "a",
        _ => "b",
    }
}

fn windows_close_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 4.0}]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "k",
             "group_close": ["idle", "flag"], "group_idle": 3.0, "group_close_on": "f"}"#,
    )
    .unwrap()
}

fn window_close_input(df: &DataFrame) -> DataFrame {
    let mut out = df.select(["t", "mid", "cum"]).unwrap();
    let k: Vec<&str> = (0..out.height()).map(key).collect();
    let f: Vec<bool> = (0..out.height()).map(|i| i % 17 == 4).collect();
    out.with_column(Column::new("k".into(), k)).unwrap();
    out.with_column(Column::new("f".into(), f)).unwrap();
    out
}

pub(super) fn windows_close_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_close_config(), window_close_input(&frame()))
}

pub(super) fn windows_close_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_close_config(), bytes, input)
}

fn merge_close_cfg() -> MergeConfig {
    MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: Some("k".into()),
        restart: None,
        restart_text: None,
        carry: vec!["x".into()],
        skip_step_back: false,
        monotone: false,
        close: MergeClose {
            idle: Some(serde_json::from_str("3.0").unwrap()),
            flag: Some("f".into()),
        },
    }
}

/// Quotes with a flag and trades without, over the keys of [`key`].
fn merge_close_streams() -> Vec<(&'static str, DataFrame)> {
    let df = frame();
    let t = df.column("t").unwrap().f64().unwrap().clone();
    let make = |odd: usize, flags: bool| {
        let rows: Vec<usize> = (0..df.height()).filter(|i| i % 2 == odd).collect();
        let tt: Vec<f64> = rows.iter().map(|&i| t.get(i).unwrap()).collect();
        let k: Vec<&str> = rows.iter().map(|&i| key(i / 2 + 30 * odd)).collect();
        let x: Vec<Option<f64>> = rows
            .iter()
            .map(|&i| (i % 5 != 3).then_some(i as f64))
            .collect();
        let mut d = df!("t" => tt, "k" => k, "x" => x).unwrap();
        if flags {
            let f: Vec<bool> = rows.iter().map(|&i| i % 17 == 4).collect();
            d.with_column(Column::new("f".into(), f)).unwrap();
        }
        d
    };
    vec![("quotes", make(0, true)), ("trades", make(1, false))]
}

fn merge_close_of(
    streams: &[(&'static str, DataFrame)],
    state: Option<&[u8]>,
) -> Result<Merge, String> {
    let names = streams.iter().map(|(n, _)| (*n).to_owned()).collect();
    let schemas = streams
        .iter()
        .map(|(_, d)| d.schema().as_ref().clone())
        .collect();
    let cfg = merge_close_cfg();
    match state {
        None => Merge::new(names, schemas, cfg).map_err(|e| e.to_string()),
        Some(bytes) => Merge::load_bytes(bytes, names, schemas, cfg).map_err(|e| e.to_string()),
    }
}

pub(super) fn merge_close_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_close_streams();
    let cut = [40usize, 40];
    let mut m = merge_close_of(&streams, None).unwrap();
    let first: Vec<DataFrame> = streams
        .iter()
        .zip(cut)
        .map(|((_, d), k)| d.head(Some(k)))
        .collect();
    merge_drive(&mut m, &first, None, true).unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .zip(cut)
        .map(|((_, d), k)| d.slice(k as i64, d.height() - k))
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

pub(super) fn merge_close_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let streams = merge_close_streams();
    let mut m = merge_close_of(&streams, Some(bytes))?;
    let again = m.save_bytes()?;
    let parts = merge_split(&streams, input)?;
    let out = merge_drive(&mut m, &parts, None, false)?;
    Ok((again, vec![("merged".into(), out)]))
}

fn leaves_of(name: &str) -> Vec<(String, rmpv::Value)> {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("the {name} fixture"));
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    all
}

/// The new forms, each frozen non-empty: the window call's three settings
/// and a vacant slot; the merge's newest clock beside fewer groups than its
/// streams named by the save.
#[test]
fn the_close_fixtures_freeze_their_forms() {
    if regenerating() {
        return;
    }
    let all = leaves_of("with_windows_group_close");
    for (path, want) in [
        (".config.group_close.0", "idle"),
        (".config.group_close.1", "flag"),
        (".config.group_close_on", "f"),
    ] {
        assert!(
            all.iter()
                .any(|(p, v)| p == path && v.as_str() == Some(want)),
            "with_windows_group_close holds no {path} = {want:?}"
        );
    }
    assert!(
        all.iter()
            .any(|(p, v)| p == ".config.group_idle" && v.as_f64().is_some_and(|x| x == 3.0)),
        "with_windows_group_close holds no group_idle"
    );
    // A slot's last clock is a leaf of its own (`Nil` while vacant) or one
    // under its tag; a key is the index's pair.
    let slots = all
        .iter()
        .filter(|(p, _)| {
            p.starts_with(".core.groups.") && (p.ends_with(".last_raw") || p.contains(".last_raw."))
        })
        .count();
    let keyed = all
        .iter()
        .filter(|(p, _)| p.starts_with(".core.index.") && p.ends_with(".0"))
        .count();
    assert!(keyed > 0, "with_windows_group_close holds no key");
    assert!(
        slots > keyed,
        "with_windows_group_close holds no vacant slot: {slots} slots, {keyed} keys"
    );
    // A fixture without the rules writes none of their fields.
    let plain = leaves_of("with_windows");
    assert!(
        !plain
            .iter()
            .any(|(p, _)| p.contains(".group_close") || p.contains(".group_idle"))
    );

    let merge = leaves_of("merge_group_close");
    assert!(
        merge.iter().any(|(p, _)| p.starts_with(".newest")),
        "merge_group_close holds no newest clock"
    );
    let groups = merge
        .iter()
        .filter(|(p, _)| p.starts_with(".groups.") && p.ends_with(".0"))
        .count();
    assert!(
        (1..4).contains(&groups),
        "merge_group_close holds {groups} groups, not the live ones alone"
    );
    let plain = leaves_of("merge");
    assert!(!plain.iter().any(|(p, _)| p.starts_with(".newest")));
}
