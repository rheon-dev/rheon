//! Acceptance tests for AMF forests' state-cap contract through `Bank`:
//! - loading a 16 MiB-grown forest under a 256 KiB `max_state_bytes` is refused
//!   in the cap's own words, never pruned silently or marked damaged; without
//!   the key it loads under a forest's 64 MiB default and goes on to the bit;
//! - loading at `state_bytes() - 1` is refused with `"above max_state_bytes of"`;
//! - loading at exact `state_bytes()` succeeds, stays bounded, and continues
//!   bit-for-bit;
//! - one-time notice emitted on the exact row where a tree first hits the cap,
//!   absent one row before and on every row afterward (including after reload).

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

/// Extract the exact model `state_bytes()` reported by a load refusal
/// (`"its forest holds <N> bytes in the state file"`).
fn extract_forest_bytes(err: &str) -> u64 {
    let rest = err
        .split("its forest holds ")
        .nth(1)
        .unwrap_or_else(|| panic!("missing forest byte count in: {err}"));
    rest.split(" bytes")
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|e| panic!("bad forest byte count in {err}: {e}"))
}

fn reg_spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "reg", "model": {{"type": "amf_regressor", "seed": 7{extra}}},
            "targets": ["y"], "features": ["x0", "x1"], "min_weight": 0.0}}"#
    ))
    .unwrap()
}

fn reg_spec_cap(cap: Option<u64>, extra_model: &str) -> Spec {
    let cap_kv = cap.map_or_else(String::new, |c| format!(r#", "max_state_bytes": {c}"#));
    serde_json::from_str(&format!(
        r#"{{"name": "reg", "model": {{"type": "amf_regressor", "seed": 7{extra_model}}},
            "targets": ["y"], "features": ["x0", "x1"], "min_weight": 0.0{cap_kv}}}"#
    ))
    .unwrap()
}

fn clf_spec_cap(cap: Option<u64>, extra_model: &str) -> Spec {
    let cap_kv = cap.map_or_else(String::new, |c| format!(r#", "max_state_bytes": {c}"#));
    serde_json::from_str(&format!(
        r#"{{"name": "clf", "model": {{"type": "amf_classifier", "classes": ["a", "b"], "seed": 7{extra_model}}},
            "targets": ["lab"], "features": ["x0", "x1"], "min_weight": 0.0{cap_kv}}}"#
    ))
    .unwrap()
}

fn reg_frame(start: usize, n: usize) -> DataFrame {
    let x0: Vec<f64> = (start..start + n)
        .map(|i| ((i as f64 * 0.618_033_988_7) % 1.0) + (i as f64) * 1e-4)
        .collect();
    let x1: Vec<f64> = (start..start + n)
        .map(|i| ((i as f64 * 0.381_966_011_3) % 1.0) - (i as f64) * 1e-4)
        .collect();
    let y: Vec<f64> = x0
        .iter()
        .zip(&x1)
        .map(|(&a, &b)| (3.0 * a).sin() + b * b)
        .collect();
    df!("x0" => x0, "x1" => x1, "y" => y).unwrap()
}

fn clf_frame(start: usize, n: usize) -> DataFrame {
    let x0: Vec<f64> = (start..start + n)
        .map(|i| ((i as f64 * 0.618_033_988_7) % 1.0) + (i as f64) * 1e-4)
        .collect();
    let x1: Vec<f64> = (start..start + n)
        .map(|i| ((i as f64 * 0.381_966_011_3) % 1.0) - (i as f64) * 1e-4)
        .collect();
    let lab: Vec<&str> = (start..start + n)
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    df!("x0" => x0, "x1" => x1, "lab" => lab).unwrap()
}

#[test]
fn amf_regressor_refuses_load_past_cap_and_continues_to_the_bit_at_or_above_size() {
    let cap_16m = 16 << 20;
    let first = reg_frame(0, 450);
    let tail = reg_frame(450, 80);

    let mut bank = Bank::new(vec![reg_spec_cap(Some(cap_16m), "")]).unwrap();
    bank.fit_predict(&first).unwrap();
    let saved = bank.save_bytes().unwrap();

    // 1. Loaded under 256 KiB, every other model's default: refused, not
    // damaged. Without the key, a forest's default is 64 MiB (PLAN 694), so
    // the forest loads and goes on to the bit with the bank that grew it.
    let err_small = Bank::load_bytes(&saved, Some(&[reg_spec_cap(Some(262_144), "")]))
        .err()
        .expect("a 256 KiB load must refuse a forest past it");
    assert!(
        err_small.contains("above max_state_bytes of 262144"),
        "{err_small}"
    );
    assert!(err_small.contains("its forest"), "{err_small}");
    assert!(!err_small.contains("damaged"), "{err_small}");
    let held = extract_forest_bytes(&err_small);
    assert!(held > 262_144, "the forest should exceed 256 KiB: {held}");
    // Saved bytes are unchanged by the refused load.
    assert_eq!(bank.save_bytes().unwrap(), saved);
    let mut no_key = Bank::load_bytes(&saved, Some(&[reg_spec("")])).unwrap();
    let mut grown = Bank::load_bytes(&saved, Some(&[reg_spec_cap(Some(cap_16m), "")])).unwrap();
    assert_eq!(
        no_key.fit_predict(&tail).unwrap(),
        grown.fit_predict(&tail).unwrap()
    );

    // 2. Loaded at `state_bytes() - 1`: refused with `"above max_state_bytes of"`.
    let under = held - 1;
    let err_under = Bank::load_bytes(&saved, Some(&[reg_spec_cap(Some(under), "")]))
        .err()
        .expect("one byte below held must refuse");
    assert!(
        err_under.contains(&format!("above max_state_bytes of {under}")),
        "{err_under}"
    );
    assert!(!err_under.contains("damaged"), "{err_under}");

    // 3. Loaded at exact `state_bytes()`: succeeds, immediate predict matches
    // bit-for-bit, stays bounded <= held, and re-saves/re-loads cleanly.
    let mut at_exact = Bank::load_bytes(&saved, Some(&[reg_spec_cap(Some(held), "")])).unwrap();
    assert_eq!(
        at_exact.predict(&tail).unwrap(),
        bank.predict(&tail).unwrap()
    );
    let total_before = at_exact.total_bytes();
    at_exact.fit_predict(&tail).unwrap();
    // Draining the one-time cap notice returns `total_bytes()` to the exact
    // pre-tail footprint (no new nodes were allocated past `held`).
    let exact_notices = at_exact.take_notices();
    assert_eq!(exact_notices.len(), 1, "{exact_notices:?}");
    assert_eq!(at_exact.total_bytes(), total_before);
    let resaved = at_exact.save_bytes().unwrap();
    assert!(Bank::load_bytes(&resaved, Some(&[reg_spec_cap(Some(held), "")])).is_ok());

    // 4. Loaded under a larger cap: continues bit-for-bit identically to an
    // uninterrupted bank built with that cap.
    let cap_32m = 32 << 20;
    let mut resumed = Bank::load_bytes(&saved, Some(&[reg_spec_cap(Some(cap_32m), "")])).unwrap();
    let got = resumed.fit_predict(&tail).unwrap();
    let mut fresh = Bank::new(vec![reg_spec_cap(Some(cap_32m), "")]).unwrap();
    fresh.fit_predict(&first).unwrap();
    let want = fresh.fit_predict(&tail).unwrap();
    assert_eq!(got, want);

    // 5. A forest already at its own cap saved and reloaded at exact `state_bytes()`
    // continues bit-for-bit on all subsequent rows (and 1 byte less is refused).
    let tight = 20_000u64;
    let mut capped = Bank::new(vec![reg_spec_cap(Some(tight), "")]).unwrap();
    capped.fit_predict(&first).unwrap();
    let capped_saved = capped.save_bytes().unwrap();
    let probe_err = Bank::load_bytes(&capped_saved, Some(&[reg_spec_cap(Some(2_000), "")]))
        .err()
        .expect("probe below capped size must refuse");
    let exact_bytes = extract_forest_bytes(&probe_err);
    assert!(exact_bytes <= tight);
    assert!(
        Bank::load_bytes(
            &capped_saved,
            Some(&[reg_spec_cap(Some(exact_bytes - 1), "")])
        )
        .is_err()
    );
    let want_capped = capped.fit_predict(&tail).unwrap();
    let mut reloaded_exact =
        Bank::load_bytes(&capped_saved, Some(&[reg_spec_cap(Some(exact_bytes), "")])).unwrap();
    let got_capped = reloaded_exact.fit_predict(&tail).unwrap();
    assert_eq!(got_capped, want_capped);
}

#[test]
fn amf_classifier_refuses_load_past_cap_and_continues_to_the_bit_at_or_above_size() {
    let cap_16m = 16 << 20;
    let first = clf_frame(0, 600);
    let tail = clf_frame(600, 80);

    let mut bank = Bank::new(vec![clf_spec_cap(Some(cap_16m), "")]).unwrap();
    bank.fit_predict(&first).unwrap();
    let saved = bank.save_bytes().unwrap();

    // 1. Under 256 KiB refused; without the key, loaded under the 64 MiB
    // default and continued to the bit.
    let err_small = Bank::load_bytes(&saved, Some(&[clf_spec_cap(Some(262_144), "")]))
        .err()
        .expect("a 256 KiB load must refuse a forest past it");
    assert!(
        err_small.contains("above max_state_bytes of 262144"),
        "{err_small}"
    );
    assert!(err_small.contains("its forest"), "{err_small}");
    assert!(!err_small.contains("damaged"), "{err_small}");
    let held = extract_forest_bytes(&err_small);
    assert!(held > 262_144, "the forest should exceed 256 KiB: {held}");
    assert_eq!(bank.save_bytes().unwrap(), saved);
    let mut no_key = Bank::load_bytes(&saved, Some(&[clf_spec_cap(None, "")])).unwrap();
    let mut grown = Bank::load_bytes(&saved, Some(&[clf_spec_cap(Some(cap_16m), "")])).unwrap();
    assert_eq!(
        no_key.fit_predict(&tail).unwrap(),
        grown.fit_predict(&tail).unwrap()
    );

    // 2. `state_bytes() - 1` refuses.
    let under = held - 1;
    let err_under = Bank::load_bytes(&saved, Some(&[clf_spec_cap(Some(under), "")]))
        .err()
        .expect("one byte below held must refuse");
    assert!(
        err_under.contains(&format!("above max_state_bytes of {under}")),
        "{err_under}"
    );
    assert!(!err_under.contains("damaged"), "{err_under}");

    // 3. Exact `state_bytes()` succeeds, predict matches bit-for-bit, stays <= held,
    // and re-saves/re-loads even when trees have uneven node counts!
    let mut at_exact = Bank::load_bytes(&saved, Some(&[clf_spec_cap(Some(held), "")])).unwrap();
    assert_eq!(
        at_exact.predict(&tail).unwrap(),
        bank.predict(&tail).unwrap()
    );
    let total_before = at_exact.total_bytes();
    at_exact.fit_predict(&tail).unwrap();
    // Draining the one-time cap notice returns `total_bytes()` to the exact
    // pre-tail footprint (no new nodes were allocated past `held`).
    let exact_notices = at_exact.take_notices();
    assert_eq!(exact_notices.len(), 1, "{exact_notices:?}");
    assert_eq!(at_exact.total_bytes(), total_before);
    let resaved = at_exact.save_bytes().unwrap();
    assert!(Bank::load_bytes(&resaved, Some(&[clf_spec_cap(Some(held), "")])).is_ok());

    // 4. Larger cap continues bit-for-bit identically.
    let cap_32m = 32 << 20;
    let mut resumed = Bank::load_bytes(&saved, Some(&[clf_spec_cap(Some(cap_32m), "")])).unwrap();
    let got = resumed.fit_predict(&tail).unwrap();
    let mut fresh = Bank::new(vec![clf_spec_cap(Some(cap_32m), "")]).unwrap();
    fresh.fit_predict(&first).unwrap();
    let want = fresh.fit_predict(&tail).unwrap();
    assert_eq!(got, want);

    // 5. Capped classifier loaded at exact `state_bytes()` continues bit-for-bit.
    let tight = 20_000u64;
    let mut capped = Bank::new(vec![clf_spec_cap(Some(tight), "")]).unwrap();
    capped.fit_predict(&first).unwrap();
    let capped_saved = capped.save_bytes().unwrap();
    let probe_err = Bank::load_bytes(&capped_saved, Some(&[clf_spec_cap(Some(2_000), "")]))
        .err()
        .expect("probe below capped size must refuse");
    let exact_bytes = extract_forest_bytes(&probe_err);
    assert!(exact_bytes <= tight);
    assert!(
        Bank::load_bytes(
            &capped_saved,
            Some(&[clf_spec_cap(Some(exact_bytes - 1), "")])
        )
        .is_err()
    );
    let want_capped = capped.fit_predict(&tail).unwrap();
    let mut reloaded_exact =
        Bank::load_bytes(&capped_saved, Some(&[clf_spec_cap(Some(exact_bytes), "")])).unwrap();
    let got_capped = reloaded_exact.fit_predict(&tail).unwrap();
    assert_eq!(got_capped, want_capped);
}

#[test]
fn bank_emits_cap_notice_once_on_the_cap_row_for_both_amf_kinds() {
    // Regressor: 1 tree, k=2 => 96 B/node, fixed overhead = 64 + 48 + 16 = 128 B.
    // 7 nodes => cap = 128 + 7 * 96 = 800 B. With strictly increasing x0, row 0 -> 1 node,
    // row 1 -> 3, row 2 -> 5 (no notice), row 3 -> 7 (notice!), row 4+ -> no notice.
    let cap_reg = 128 + 7 * 96;
    let spec_r = reg_spec_cap(Some(cap_reg), r#", "n_estimators": 1"#);
    let mut bank_r = Bank::new(vec![spec_r.clone()]).unwrap();
    let df_r = df!(
        "x0" => (0..20).map(|i| i as f64).collect::<Vec<_>>(),
        "x1" => vec![0.0; 20],
        "y" => (0..20).map(|i| (i as f64) * 0.5).collect::<Vec<_>>()
    )
    .unwrap();
    for i in 0..12 {
        bank_r.fit_predict(&df_r.slice(i as i64, 1)).unwrap();
        let notices = bank_r.take_notices();
        if i < 3 {
            assert!(notices.is_empty(), "reg row {i}: unexpected {notices:?}");
        } else if i == 3 {
            assert_eq!(
                notices.len(),
                1,
                "reg row 3 must emit 1 notice: {notices:?}"
            );
            assert!(notices[0].contains("max_state_bytes"), "{notices:?}");
            assert!(notices[0].contains(&cap_reg.to_string()), "{notices:?}");
            // A forest is not refused at its cap: the notice says it stops
            // cutting and goes on learning (PLAN 694), never the window
            // models' "refuses the run".
            assert!(
                notices[0].contains("reached its node budget"),
                "{notices:?}"
            );
            assert!(notices[0].contains("stops cutting"), "{notices:?}");
            assert!(!notices[0].contains("refuses"), "{notices:?}");
        } else {
            assert!(notices.is_empty(), "reg row {i}: duplicate {notices:?}");
        }
    }
    // Reload under same cap: still no second notice.
    let saved_r = bank_r.save_bytes().unwrap();
    let mut reloaded_r = Bank::load_bytes(&saved_r, Some(&[spec_r])).unwrap();
    reloaded_r.fit_predict(&df_r.slice(12, 8)).unwrap();
    assert!(reloaded_r.take_notices().is_empty());

    // Classifier: 1 tree, k=2, C=2 => 104 B/node, fixed overhead = 64 + 16 = 80 B.
    // 7 nodes => cap = 80 + 7 * 104 = 808 B.
    let cap_clf = 80 + 7 * 104;
    let spec_c = clf_spec_cap(Some(cap_clf), r#", "n_estimators": 1, "split_pure": true"#);
    let mut bank_c = Bank::new(vec![spec_c.clone()]).unwrap();
    let df_c = df!(
        "x0" => (0..20).map(|i| i as f64).collect::<Vec<_>>(),
        "x1" => vec![0.0; 20],
        "lab" => (0..20).map(|i| if i % 2 == 0 { "a" } else { "b" }).collect::<Vec<_>>()
    )
    .unwrap();
    for i in 0..12 {
        bank_c.fit_predict(&df_c.slice(i as i64, 1)).unwrap();
        let notices = bank_c.take_notices();
        if i < 3 {
            assert!(notices.is_empty(), "clf row {i}: unexpected {notices:?}");
        } else if i == 3 {
            assert_eq!(
                notices.len(),
                1,
                "clf row 3 must emit 1 notice: {notices:?}"
            );
            assert!(notices[0].contains("max_state_bytes"), "{notices:?}");
            assert!(notices[0].contains(&cap_clf.to_string()), "{notices:?}");
            // A forest is not refused at its cap: the notice says it stops
            // cutting and goes on learning (PLAN 694), never the window
            // models' "refuses the run".
            assert!(
                notices[0].contains("reached its node budget"),
                "{notices:?}"
            );
            assert!(notices[0].contains("stops cutting"), "{notices:?}");
            assert!(!notices[0].contains("refuses"), "{notices:?}");
        } else {
            assert!(notices.is_empty(), "clf row {i}: duplicate {notices:?}");
        }
    }
    let saved_c = bank_c.save_bytes().unwrap();
    let mut reloaded_c = Bank::load_bytes(&saved_c, Some(&[spec_c])).unwrap();
    reloaded_c.fit_predict(&df_c.slice(12, 8)).unwrap();
    assert!(reloaded_c.take_notices().is_empty());
}
