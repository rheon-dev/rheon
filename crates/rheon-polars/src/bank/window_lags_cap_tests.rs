//! `marginal`'s `lags` under a window, held to `max_state_bytes` with the
//! origin its lagged moments are taken about (PLAN 1062): a new bank is
//! refused below the bytes it holds, and a state 2.2.0 saved there loads.

use crate::{Bank, Spec};

/// Two features and one target at lags 1, 2 and 4, over `window`, with
/// `extra` on the spec.
fn lagged(window: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "marginal", "lags": [1, 2, 4]{window}}},
            "targets": ["y"], "features": ["a", "b"], "clock": "t", "gap_cap": 100, "half_life": "inf"{extra}}}"#
    ))
    .unwrap()
}

const WINDOW: &str = r#", "window_size": 50, "window_lags": true"#;

/// The rings, 4 rows of three numbers and two headers, and the lagged
/// sums: a variance a target, one a pair, and two cross moments a pair, at
/// three lags. What 2.2.0 counted, and all a spec without a window holds.
const COUNTED: u64 = 4 * (3 * 8 + 48) + 3 * (1 + 2 + 2 * 2) * 8;
/// The origin: at three lags the pairs' lagged side, their side now and
/// their side now at a cross lag, and five numbers a target; two numbers a
/// feature, one a target and a flag each.
const ORIGIN: u64 = 3 * (3 * 2 + 5) * 8 + 2 * 17 + 9;

fn capped(window: &str, extra: &str, cap: u64) -> Spec {
    lagged(window, &format!(r#", "max_state_bytes": {cap}{extra}"#))
}

fn refusal(s: Spec) -> String {
    let e = Bank::new(vec![s]).map(|_| ()).expect_err("refused");
    e.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A cap of what 2.2.0 counted held about half of what a windowed spec
/// sets aside. It is refused up to a byte under its bytes, which it names,
/// and taken at them; without a window the count it had stands.
#[test]
fn a_windowed_spec_is_held_to_its_origins_bytes() {
    let all = COUNTED + ORIGIN;
    for cap in [COUNTED, all - 1] {
        let e = refusal(capped(WINDOW, "", cap));
        assert!(
            e.starts_with(&format!(
                "spec \"m\": lags under window_size sizes {all} bytes of each group's state before \
                 its first row, past max_state_bytes of {cap}."
            )),
            "{e}"
        );
        assert!(e.contains(&format!("at least {all}")), "{e}");
    }
    Bank::new(vec![capped(WINDOW, "", all)]).expect("the cap holds them");
    Bank::new(vec![capped("", "", COUNTED)]).expect("no window, no origin");
    let e = refusal(capped("", "", COUNTED - 1));
    assert!(e.contains(&format!("lags sizes {COUNTED} bytes")), "{e}");
}

/// Each half-life keeps lags, and an origin, of its own.
#[test]
fn every_half_life_holds_an_origin() {
    let grid = |cap: u64| {
        let mut s = capped(WINDOW, "", cap);
        s.half_life = serde_json::from_str("[10, 20, 40]").unwrap();
        s
    };
    let all = 3 * (COUNTED + ORIGIN);
    let e = refusal(grid(all - 1));
    assert!(e.contains(&format!("sizes {all} bytes")), "{e}");
    Bank::new(vec![grid(all)]).expect("the cap holds them");
}

/// Beside another part the settings size, the two are summed against the
/// cap.
#[test]
fn the_origin_is_summed_with_the_other_parts() {
    let held = r#", "embargo": 5, "max_held_rows": 3"#;
    let parts = capped(WINDOW, held, 1 << 20).settings_parts();
    let others: u64 = parts.iter().filter(|p| p.0 != "lags").map(|p| p.1).sum();
    assert!(others > 0, "{parts:?}");
    let all = COUNTED + ORIGIN + others;
    let e = refusal(capped(WINDOW, held, all - 1));
    assert!(
        e.contains(&format!(
            "beside the {others} bytes its other settings size"
        )),
        "{e}"
    );
    assert!(e.contains(&format!("at least {all}")), "{e}");
    Bank::new(vec![capped(WINDOW, held, all)]).expect("the cap holds them");
}

/// A state saved under a cap 2.2.0 took loads, re-saves byte for byte and
/// is told; its parts keep the share of the cap they had.
#[test]
fn a_state_saved_under_the_old_count_loads() {
    let s = capped(WINDOW, "", COUNTED);
    let saved = Bank::resuming(vec![s])
        .expect("2.2.0 took it")
        .save_bytes()
        .unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(loaded.save_bytes().unwrap(), saved);
    let notices = loaded.take_notices();
    assert!(
        notices.iter().any(|n| n.contains("lags under window_size")
            && n.ends_with("A state saved with it still loads; a new bank refuses it.")),
        "{notices:?}"
    );
    assert_eq!(
        capped(WINDOW, "", 1 << 20).settings_parts(),
        vec![("lags", COUNTED)]
    );
}

/// The notice of a spec that gives no cap names the bytes a windowed spec
/// holds: 5,000 features at one lag are 160 KB, within the default of 256
/// KiB, and 365 KB with the origin.
#[test]
fn the_notice_counts_the_origin() {
    let notices = |window: &str| {
        let names: Vec<String> = (0..5_000).map(|i| format!("\"x{i}\"")).collect();
        let s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "marginal", "lags": [1]{window}}},
                "targets": ["y"], "features": [{}], "clock": "t", "gap_cap": 100, "half_life": "inf"}}"#,
            names.join(", ")
        ))
        .unwrap();
        s.count_cap_notices()
    };
    let plain = 5_001 * 8 + 48 + (1 + 3 * 5_000) * 8;
    let origin = (3 * 5_000 + 5) * 8 + 17 * 5_000 + 9;
    assert_eq!((plain, plain + origin), (160_064, 365_113));
    assert!(notices("").is_empty());
    let said = notices(WINDOW);
    assert!(
        said.len() == 1 && said[0].starts_with("lags sizes 365113 bytes"),
        "{said:?}"
    );
}

/// A lag past the ring's ceiling is refused with the bytes to ask for, the
/// origin's among them.
#[test]
fn a_lag_too_deep_asks_for_the_origins_bytes_too() {
    let deep = |window: &str| {
        let s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "marginal", "lags": [100000000]{window}}},
                "targets": ["y"], "features": ["a", "b"], "clock": "t", "gap_cap": 100, "half_life": "inf"}}"#
        ))
        .unwrap();
        refusal(s)
    };
    let plain = 100_000_000_u64 * (3 * 8 + 48) + (1 + 3 * 2) * 8;
    let origin = (3 * 2 + 5) * 8 + 2 * 17 + 9;
    assert!(
        deep("").contains(&format!("({plain} bytes)")),
        "{}",
        deep("")
    );
    let e = deep(WINDOW);
    assert!(e.contains(&format!("({} bytes)", plain + origin)), "{e}");
}
