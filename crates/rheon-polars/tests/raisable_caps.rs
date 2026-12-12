//! Every memory bound is the user's to raise (the user, 2026-12-12; PLAN
//! 700). A group's `max_state_bytes` is bounded by the run's
//! `max_total_bytes` alone -- 1 GiB where none is set, no bound under `inf`
//! -- and no longer by a fixed 64 MiB: one group cannot hold more than
//! every group together, and the caller who raises the total raises the
//! most a group may hold. Each side of each threshold.

use std::path::Path;

use polars::prelude::*;
use rheon_polars::{Bank, RunConfig, Spec};

const MIB_64: u64 = 64 << 20;
const GIB: u64 = 1 << 30;

fn spec(cap: u64) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "r", "model": {{"type": "ewridge", "ridge": 0.5}},
            "targets": ["y"], "features": ["x0"], "half_life": 4.0,
            "emit_robust_se": true, "max_state_bytes": {cap}}}"#
    ))
    .unwrap()
}

fn frame() -> DataFrame {
    let x: Vec<f64> = (0..50).map(|i| (f64::from(i) * 0.3).sin()).collect();
    let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v).collect();
    df!("x0" => x, "y" => y).unwrap()
}

/// Past the 64 MiB a group was once held to, a cap is built and runs under
/// the default total; at the default total it is taken, one byte past it is
/// refused in the total's words, and the caller's `max_total_bytes` raises
/// it, `inf` lifting it.
#[test]
fn a_groups_cap_is_bounded_by_the_banks_total() {
    for cap in [MIB_64, MIB_64 + 1, GIB] {
        let mut bank = Bank::new(vec![spec(cap)]).unwrap();
        bank.set_max_total_bytes(None).unwrap();
        bank.fit_predict(&frame()).unwrap();
    }
    let mut bank = Bank::new(vec![spec(GIB + 1)]).unwrap();
    let e = bank.set_max_total_bytes(None).unwrap_err();
    assert!(
        e.contains(r#"bank: spec "r": max_state_bytes is 1073741825 bytes"#),
        "{e}"
    );
    assert!(
        e.contains("above max_total_bytes of 1073741824 (1 GiB) where none is set"),
        "{e}"
    );
    assert!(
        e.contains("Raise max_total_bytes to at least 1073741825"),
        "{e}"
    );
    bank.set_max_total_bytes(Some((GIB + 1) as f64)).unwrap();
    bank.set_max_total_bytes(Some(f64::INFINITY)).unwrap();
    bank.fit_predict(&frame()).unwrap();
    // A total set below a group's cap is refused, and left as it was.
    let mut bank = Bank::new(vec![spec(1 << 20)]).unwrap();
    bank.set_max_total_bytes(Some(f64::from(1 << 20))).unwrap();
    let e = bank
        .set_max_total_bytes(Some(f64::from((1 << 20) - 1)))
        .unwrap_err();
    assert!(e.contains("above max_total_bytes of 1048575:"), "{e}");
    assert_eq!(bank.max_total_bytes(), Some(f64::from(1 << 20)));
}

/// The cap in a model block and `drift_options`' are held to the total too.
#[test]
fn every_cap_a_spec_gives_is_held_to_the_total() {
    let block: Spec = serde_json::from_str(&format!(
        r#"{{"name": "q", "model": {{"type": "tdigest", "quantiles": [0.5],
            "max_state_bytes": {}}}, "targets": ["y"], "features": []}}"#,
        GIB + 1
    ))
    .unwrap();
    let mut bank = Bank::new(vec![block]).unwrap();
    assert!(bank.set_max_total_bytes(None).is_err());
    bank.set_max_total_bytes(Some(f64::INFINITY)).unwrap();
    let drift: Spec = serde_json::from_str(&format!(
        r#"{{"name": "d", "model": {{"type": "ewridge"}}, "targets": ["y"],
            "features": ["x0"], "half_life": 4.0, "emit_drift": true, "drift_kind": "adwin",
            "drift_options": {{"max_state_bytes": {}}}}}"#,
        GIB + 1
    ))
    .unwrap();
    let mut bank = Bank::new(vec![drift]).unwrap();
    let e = bank.set_max_total_bytes(None).unwrap_err();
    assert!(e.contains("drift_options' max_state_bytes"), "{e}");
    bank.set_max_total_bytes(Some(f64::INFINITY)).unwrap();
}

/// The CLI's dry run holds each group's cap to its `max_total_bytes` as the
/// run does when it opens the bank.
#[test]
fn the_cli_dry_run_holds_a_cap_to_the_total() {
    let cfg = |cap: u64, total: Option<f64>| RunConfig {
        input: Path::new("in.parquet").to_path_buf(),
        output: Path::new("out.parquet").to_path_buf(),
        input_format: None,
        output_format: None,
        output_layout: Default::default(),
        chunk_size: 64,
        threads: None,
        max_total_bytes: total,
        load_state: None,
        skip_learned: false,
        clock_runs_on: false,
        save_state: None,
        keep_columns: vec![],
        predict: false,
        closed_groups: None,
        specs: vec![spec(cap)],
    };
    cfg(GIB, None).validate().unwrap();
    let e = cfg(GIB + 1, None).validate().unwrap_err();
    assert!(e.contains("Raise max_total_bytes"), "{e}");
    cfg(GIB + 1, Some(f64::INFINITY)).validate().unwrap();
    assert!(cfg(MIB_64 + 1, Some(MIB_64 as f64)).validate().is_err());
}
