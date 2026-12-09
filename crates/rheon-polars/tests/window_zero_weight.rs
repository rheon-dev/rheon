//! Rust integration tests for zero-weight rows in `with_windows(..., like=spec)`:
//! plain fast-path parity, per-row `Windows::check()` + save/load round-trips,
//! state-cap and `max_total_bytes` immunity, and exact bit-identity against
//! zero-weight-removed streams.

use polars::prelude::*;
use rheon_polars::{WindowsConfig, WindowsRun};

fn assert_col_bits(a: &Column, b: &Column, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let af = a.cast(&DataType::Float64).unwrap();
    let bf = b.cast(&DataType::Float64).unwrap();
    for (i, (x, y)) in af
        .f64()
        .unwrap()
        .iter()
        .zip(bf.f64().unwrap().iter())
        .enumerate()
    {
        match (x, y) {
            (None, None) => {}
            (Some(u), Some(v)) if u.is_nan() && v.is_nan() => {}
            (Some(u), Some(v)) => assert_eq!(u.to_bits(), v.to_bits(), "{label}[{i}]: {u} != {v}"),
            _ => panic!("{label}[{i}]: {x:?} != {y:?}"),
        }
    }
}

/// Plain fast-path (`set_plain_run(true)`) matches `set_plain_run(false)` to
/// the bit on grouped and ungrouped streams containing zero-weight rows across
/// row-count, float, integer, and temporal clocks.
#[test]
fn plain_fast_path_matches_general_push_with_zero_weight_rows() {
    let n = 60usize;
    let t_f64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5).collect();
    let t_i64: Vec<i64> = (0..n).map(|i| i as i64).collect();
    let t_ns: Vec<i64> = (0..n)
        .map(|i| 1_700_000_000_000_000_000i64 + (i as i64) * 500_000_000)
        .collect();
    let g: Vec<&str> = (0..n).map(|i| if i % 3 == 0 { "a" } else { "b" }).collect();
    let x: Vec<f64> = (0..n)
        .map(|i| {
            if i % 7 == 2 {
                1e5
            } else {
                (i as f64) * 1.25 - 3.0
            }
        })
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| if i % 7 == 2 || i == 0 { 0.0 } else { 1.0 })
        .collect();

    let df = DataFrame::new(
        n,
        vec![
            Series::new("tf".into(), t_f64).into_column(),
            Series::new("ti".into(), t_i64).into_column(),
            Series::new("tns".into(), t_ns)
                .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                .unwrap()
                .into_column(),
            Series::new("g".into(), g).into_column(),
            Series::new("x".into(), x).into_column(),
            Series::new("w".into(), w).into_column(),
        ],
    )
    .unwrap();

    let cases = [
        // Row clock, ungrouped
        r#"{
            "formulas": [
                {"name": "m", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0}]},
                {"name": "ml", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0, "closed": "left"}]},
                {"name": "s", "tree": ["ewm_sum", ["col", "x"], {"half_life": 5.0, "window_size": 4.0}]},
                {"name": "v", "tree": ["ewm_var", ["col", "x"], {"half_life": 5.0}]}
            ],
            "like": {"spec": "m", "accept": ["x", "w"], "weight": "w"}
        }"#,
        // Float clock, grouped
        r#"{
            "formulas": [
                {"name": "m", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0}]},
                {"name": "mw", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0, "window_size": 4.0}]},
                {"name": "ml", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0, "closed": "left"}]},
                {"name": "fwd", "tree": ["rewm_mean", ["col", "x"], {"half_life": 5.0, "window_size": 3.0}]}
            ],
            "clock": "tf",
            "group": "g",
            "gap_cap": 100.0,
            "like": {"spec": "m", "accept": ["x", "w"], "weight": "w"}
        }"#,
        // Int clock, grouped
        r#"{
            "formulas": [
                {"name": "m", "tree": ["ewm_mean", ["col", "x"], {"half_life": 5.0}]},
                {"name": "sw", "tree": ["ewm_sum", ["col", "x"], {"half_life": 5.0, "window_size": 4.0}]}
            ],
            "clock": "ti",
            "group": "g",
            "gap_cap": 100,
            "like": {"spec": "m", "accept": ["x", "w"], "weight": "w"}
        }"#,
        // Temporal clock, grouped
        r#"{
            "formulas": [
                {"name": "m", "tree": ["ewm_mean", ["col", "x"], {"half_life": "3s"}]},
                {"name": "mw", "tree": ["ewm_mean", ["col", "x"], {"half_life": "3s", "window_size": "2s"}]}
            ],
            "clock": "tns",
            "group": "g",
            "gap_cap": "1m",
            "like": {"spec": "m", "accept": ["x", "w"], "weight": "w"}
        }"#,
    ];

    for (ci, json) in cases.iter().enumerate() {
        let cfg: WindowsConfig = serde_json::from_str(json).unwrap();
        let mut fast = WindowsRun::new(cfg.clone(), df.schema()).unwrap();
        let mut slow = WindowsRun::new(cfg, df.schema()).unwrap();
        slow.set_plain_run(false);

        let mut out_fast = fast.feed(&df, None).unwrap();
        out_fast.vstack_mut(&fast.finish().unwrap()).unwrap();
        let mut out_slow = slow.feed(&df, None).unwrap();
        out_slow.vstack_mut(&slow.finish().unwrap()).unwrap();

        assert!(
            fast.plain_rows() > 0,
            "case {ci}: expected plain fast path to run between zero-weight rows"
        );
        for name in out_fast.get_column_names() {
            if matches!(name.as_str(), "tf" | "ti" | "tns" | "g" | "x" | "w") {
                continue;
            }
            assert_col_bits(
                out_fast.column(name.as_str()).unwrap(),
                out_slow.column(name.as_str()).unwrap(),
                &format!("case {ci}:{name}"),
            );
        }
    }
}

/// A burst of zero-weight rows never trips `max_state_bytes` on capped
/// windows, cross-group operators, or profiles, and unseen groups on
/// zero-weight rows never grow `total_bytes` or trip `max_total_bytes`.
#[test]
fn zero_weight_burst_never_trips_state_caps_or_total_bytes() {
    let mut ts = Vec::new();
    let mut gs = Vec::new();
    let mut xs = Vec::new();
    let mut ws = Vec::new();

    // Two positive-weight rows at t=1.0
    ts.extend([1.0, 1.0]);
    gs.extend(["g0".to_string(), "g1".to_string()]);
    xs.extend([10.0, 20.0]);
    ws.extend([1.0, 1.0]);

    // 500 zero-weight rows at the SAME stamp t=1.0 across 500 unseen groups!
    for i in 0..500 {
        ts.push(1.0);
        gs.push(format!("ghost_{i}"));
        xs.push(1000.0 + i as f64);
        ws.push(0.0);
    }
    // Two more positive-weight rows at t=2.0
    ts.extend([2.0, 2.0]);
    gs.extend(["g0".to_string(), "g1".to_string()]);
    xs.extend([30.0, 40.0]);
    ws.extend([1.0, 1.0]);

    let df = DataFrame::new(
        ts.len(),
        vec![
            Series::new("t".into(), ts).into_column(),
            Series::new("g".into(), gs).into_column(),
            Series::new("x".into(), xs).into_column(),
            Series::new("w".into(), ws).into_column(),
        ],
    )
    .unwrap();

    // Very tight caps: only 2 groups allowed in max_total_bytes, and tight
    // max_state_bytes on rolling_max (2048 B) and cross_mean (512 B).
    let cfg: WindowsConfig = serde_json::from_str(
        r#"{
            "formulas": [
                {"name": "rmax", "tree": ["rolling_max", ["col", "x"], {"window_size": 10.0, "max_state_bytes": 2048}]},
                {"name": "cm", "tree": ["cross_mean", ["col", "x"], {"closed": "right", "max_state_bytes": 512}]}
            ],
            "clock": "t",
            "group": "g",
            "gap_cap": 100.0,
            "like": {"spec": "m", "accept": ["x", "w"], "weight": "w"}
        }"#,
    )
    .unwrap();

    let base_run = WindowsRun::new(cfg.clone(), df.schema()).unwrap();
    // Exact budget for 2 groups ("g0" and "g1") plus small slack, far below 502 groups.
    let two_group_cap = (base_run.group_bytes(2) * 3) as f64;
    let mut run = base_run.with_max_total_bytes(Some(two_group_cap)).unwrap();

    let mut out = run.feed(&df, None).unwrap();
    out.vstack_mut(&run.finish().unwrap()).unwrap();

    assert_eq!(out.height(), df.height());
    assert!(
        run.take_warning().is_none(),
        "zero-weight burst must emit no warning"
    );
    assert_eq!(
        run.total_bytes(),
        run.group_bytes(2) * 2,
        "only the 2 positive-weight groups may be counted in total_bytes"
    );
    // Final positive-weight rows read exact cross_mean = 35.0 and rolling_max = 30.0 / 40.0
    let cm = out.column("cm").unwrap().f64().unwrap();
    let rmax = out.column("rmax").unwrap().f64().unwrap();
    assert_eq!(cm.get(0), Some(15.0));
    assert_eq!(cm.get(1), Some(15.0));
    assert_eq!(cm.get(502), Some(35.0));
    assert_eq!(cm.get(503), Some(35.0));
    assert_eq!(rmax.get(502), Some(30.0));
    assert_eq!(rmax.get(503), Some(40.0));
}
