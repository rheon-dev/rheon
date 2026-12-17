//! Frozen state fixtures for the close rules that end a group at a row,
//! `group_close = ["idle"]` and `["flag"]` (hard rule 5: every new
//! persisted form held non-empty in its fixture).

use super::*;
use rheon_codec::BankFiles;

/// The specs of `bank_group_idle` (schema 75, PLAN 707): groups closed by
/// `group_close = ["idle"]` on an integer clock in order across groups,
/// alone and beside `"flag"` (PLAN 709), which at
/// the save has closed a group at the newest clock and ignored a flag on a
/// row of weight 0. At the save each spec has read a newest clock and
/// closed groups, all kept only when there is something to keep, and the
/// continuation closes more, some saved before the save.
fn group_idle_specs() -> Vec<Spec> {
    [
        r#"{"name": "idle", "model": {"type": "ewridge", "ridge": 1.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 30.0, "gap_cap": 50.0, "weight": "w", "group": "g", "group_close": ["idle"], "group_idle": 9}"#,
        r#"{"name": "flag", "model": {"type": "ewridge", "ridge": 1.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 30.0, "gap_cap": 50.0, "weight": "w", "group": "g", "group_close": ["idle", "flag"], "group_idle": 9, "group_close_on": "f"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Rows of `bank_group_idle`: five groups taking turns at random-looking
/// steps of an integer clock, a group now and then silent for long.
const GROUP_IDLE_N: usize = 80;
const GROUP_IDLE_SPLIT: usize = 60;

fn group_idle_frame() -> DataFrame {
    let mut t = 0i64;
    let mut ts = Vec::new();
    let mut gs = Vec::new();
    for i in 0..GROUP_IDLE_N {
        t += [0i64, 1, 2, 1, 0, 3, 1, 1, 6][i % 9];
        ts.push(t);
        // Group "e" only now and then; "d" silent in the middle.
        let g = match (i * 7) % 11 {
            0 => "e",
            1..=3 if (30..70).contains(&i) => "a",
            1..=3 => "d",
            4..=6 => "a",
            7 | 8 => "b",
            _ => "c",
        };
        gs.push(g);
    }
    let x0: Vec<f64> = (0..GROUP_IDLE_N)
        .map(|i| ((i * 7) % 11) as f64 - 5.0)
        .collect();
    let x1: Vec<f64> = (0..GROUP_IDLE_N)
        .map(|i| ((i * 5) % 9) as f64 - 4.0)
        .collect();
    let y: Vec<f64> = (0..GROUP_IDLE_N)
        .map(|i| 0.5 * x0[i] - x1[i] + ((i * 3) % 7) as f64 * 0.1)
        .collect();
    let w: Vec<f64> = (0..GROUP_IDLE_N)
        .map(|i| if i % 10 == 7 { 0.0 } else { 1.0 })
        .collect();
    let s: Vec<String> = ts.iter().map(|t| format!("s{}", t / 40)).collect();
    // Now and then; row 59, the save's last, closes its group at the
    // newest clock; row 57 weighs 0, so its flag is ignored.
    let f: Vec<bool> = (0..GROUP_IDLE_N)
        .map(|i| i % 13 == 5 || i == 57 || i == 59)
        .collect();
    df!("t" => ts, "g" => gs, "s" => s, "x0" => x0, "x1" => x1, "y" => y, "w" => w, "f" => f)
        .unwrap()
}

pub(super) fn group_idle_first() -> (Vec<u8>, DataFrame) {
    let df = group_idle_frame();
    let mut bank = kept_bank(group_idle_specs()).unwrap();
    bank.fit_predict(&df.slice(0, GROUP_IDLE_SPLIT)).unwrap();
    for si in 0..2 {
        let summary = bank.summary(si, None).unwrap();
        let closed = summary.column("groups_closed_idle").unwrap().i64().unwrap();
        assert!(
            closed.get(0).unwrap() > 0,
            "spec {si} closed a group by the save"
        );
    }
    let summary = bank.summary(1, None).unwrap();
    for c in ["groups_closed_flag", "close_flags_ignored"] {
        let n = summary.column(c).unwrap().i64().unwrap().get(0);
        assert!(n > Some(0), "spec 1's {c} by the save");
    }
    (
        bank.save_bytes().unwrap(),
        df.slice(GROUP_IDLE_SPLIT as i64, GROUP_IDLE_N - GROUP_IDLE_SPLIT),
    )
}

pub(super) fn group_idle_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&group_idle_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let mut frames = vec![("fit_predict".into(), out)];
    for si in 0..2 {
        frames.push((format!("summary_{si}"), bank.summary(si, None)?));
    }
    frames.push(("closed_groups".into(), bank.closed_groups(None, true)?));
    Ok((again, frames))
}

/// Hard rule 5: what a spec under `group_close = ["idle"]` keeps -- its
/// newest clock and its count of closed groups, each written only when
/// there is something to keep -- is frozen in `bank_group_idle`.
#[test]
fn the_group_idle_fixture_freezes_its_mark() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_group_idle")
        .expect("the fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for si in 0..2 {
        assert!(
            all.iter().any(
                |(p, v)| p.starts_with(&format!(".closes.{si}.1.closed_idle"))
                    && v.as_u64().is_some_and(|n| n > 0)
            ),
            "bank_group_idle holds no count of closed groups for spec {si}: {all:?}"
        );
        assert!(
            all.iter()
                .any(|(p, _)| p.starts_with(&format!(".closes.{si}.1.newest"))),
            "bank_group_idle holds no newest clock for spec {si}"
        );
    }
    // The flag's forms, on spec 1: its count of closes and of flags
    // ignored, and the group it closed at the newest clock.
    for field in ["closed_flag", "flags_ignored"] {
        assert!(
            all.iter()
                .any(|(p, v)| p.starts_with(&format!(".closes.1.1.{field}"))
                    && v.as_u64().is_some_and(|n| n > 0)),
            "bank_group_idle holds no {field} for spec 1"
        );
    }
    assert!(
        all.iter()
            .any(|(p, _)| p.starts_with(".closes.1.1.flagged.0")),
        "bank_group_idle holds no group closed by a flag at the newest clock"
    );
}
