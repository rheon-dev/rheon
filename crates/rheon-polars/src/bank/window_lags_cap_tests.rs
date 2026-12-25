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
/// is told, at each load, the second too.
#[test]
fn a_state_saved_under_the_old_count_loads() {
    let s = uncounted(capped(WINDOW, "", COUNTED));
    let saved = Bank::resuming(vec![s])
        .expect("2.2.0 took it")
        .save_bytes()
        .unwrap();
    let saved = loads_twice(saved, |n| {
        n.contains("lags under window_size")
            && n.ends_with("A state saved with it still loads; a new bank refuses it.")
    });
    assert!(Bank::new(Bank::load_bytes(&saved, None).unwrap().specs().to_vec()).is_err());
}

/// `saved` loaded, saved again and loaded: its bytes stand, and each load
/// gives one notice, which `says` holds.
fn loads_twice(mut saved: Vec<u8>, says: impl Fn(&str) -> bool) -> Vec<u8> {
    for _ in 0..2 {
        let mut b = Bank::load_bytes(&saved, None).expect("a saved state loads");
        let again = b.save_bytes().unwrap();
        assert_eq!(again, saved);
        let notices = b.take_notices();
        assert!(notices.len() == 1 && says(&notices[0]), "{notices:?}");
        saved = again;
    }
    saved
}

/// One whose cap holds the whole too is told what its cap leaves out; a new
/// bank, or the same state under no cap, is told nothing.
#[test]
fn a_loaded_bank_is_told_what_its_cap_leaves_out() {
    let all = COUNTED + ORIGIN;
    let bytes = |s: Spec| Bank::resuming(vec![s]).unwrap().save_bytes().unwrap();
    let saved = loads_twice(bytes(uncounted(capped(WINDOW, "", all))), |n| {
        n.starts_with(&format!(
            "spec \"m\": max_state_bytes of {all} leaves out {ORIGIN} bytes that lags keep"
        ))
    });
    let told = |saved: &[u8], given: Option<&[Spec]>| {
        Bank::load_bytes(saved, given).unwrap().take_notices()
    };
    assert_eq!(
        told(&bytes(capped(WINDOW, "", all)), None),
        Vec::<String>::new()
    );
    let free = [lagged(WINDOW, "")];
    assert_eq!(told(&saved, Some(&free)), Vec::<String>::new());
}

/// `s` as 2.2.0's file gives it, without the origin counted.
fn uncounted(mut s: Spec) -> Spec {
    s.pinned = serde_json::from_str(r#"{"window_lags_origin": "uncounted"}"#).unwrap();
    s
}

/// The lags' part of the cap: with the origin for a new spec, without it for
/// one 2.2.0 left.
#[test]
fn the_origin_is_deducted_for_a_new_bank_alone() {
    let new = capped(WINDOW, "", 1 << 20);
    assert_eq!(new.settings_parts(), vec![("lags", COUNTED + ORIGIN)]);
    assert_eq!(uncounted(new).settings_parts(), vec![("lags", COUNTED)]);
    let plain = capped("", "", 1 << 20);
    assert_eq!(plain.settings_parts(), vec![("lags", COUNTED)]);
}

/// The rows one bank holds for their labels until its share of the cap
/// stops it, from row `at` on, under an embargo no row passes.
fn held_until_stopped(bank: &mut Bank, at: i64) -> i64 {
    use polars::prelude::*;
    for i in at..400 {
        let x = [i as f64];
        let df = df!("t" => x, "a" => x, "b" => x, "y" => x).unwrap();
        if let Err(e) = bank.fit_predict(&df) {
            assert!(
                e.to_string().contains("until their labels are known"),
                "{e}"
            );
            return i;
        }
    }
    panic!("the cap never stopped it");
}

/// Rows held beside the lags: a new bank stops where the cap less all the
/// lags' bytes is full, and one 2.2.0 left where it did, at the cap less
/// what 2.2.0 counted, however often it is saved and loaded, under the
/// file's spec or the caller's.
#[test]
fn a_loaded_bank_holds_the_rows_it_held() {
    // Longer than the embargo, as a window must be.
    let window = r#", "window_size": 5000, "window_lags": true"#;
    let spec = |cap: u64| capped(window, r#", "embargo": 1000"#, cap);
    let mut new = Bank::new(vec![spec(4096)]).unwrap();
    let new_at = held_until_stopped(&mut new, 0);
    // What a cap larger by the origin gives a new bank is what 2.2.0 gave.
    let old_at = held_until_stopped(&mut Bank::new(vec![spec(4096 + ORIGIN)]).unwrap(), 0);
    assert!(new_at < old_at, "{new_at} {old_at}");

    let mut old = Bank::resuming(vec![uncounted(spec(4096))]).unwrap();
    for i in 0..5 {
        let x = [i as f64];
        let df = polars::df!("t" => x, "a" => x, "b" => x, "y" => x).unwrap();
        old.fit_predict(&df).unwrap();
    }
    let mut bytes = old.save_bytes().unwrap();
    for _ in 0..3 {
        for given in [None, Some(vec![spec(4096)])] {
            let mut b = Bank::load_bytes(&bytes, given.as_deref()).unwrap();
            assert_eq!(held_until_stopped(&mut b, 5), old_at);
        }
        let again = Bank::load_bytes(&bytes, None)
            .unwrap()
            .save_bytes()
            .unwrap();
        assert_eq!(again, bytes);
        bytes = again;
    }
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
