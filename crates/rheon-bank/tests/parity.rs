//! The plain-column bank against the frame path, to the bit.
//!
//! The facade builds the same chunk from the same frame the Python package's
//! `ModelBank` builds, and calls the same bank: so each call here is made
//! twice -- once through `rheon_bank::Bank` on a `Batch`, once through
//! `rheon_polars::Bank` on a Polars frame built independently from the same
//! values -- and every output field, every null and the saved state are
//! held equal. The stream is a realistic one: groups keyed by integers and
//! by text, a zoned `Datetime` clock with repeated instants, an integer
//! clock, label times, an embargo, weights with zeros, `NaN`s and nulls in
//! features and targets, class labels, and six model kinds, fed in batches
//! of 1 to 333 rows with `predict`, `fit_predict` and learn-only `fit`
//! calls between them.

mod common;

use common::{Owned, Table, assert_outputs, lcg};
use rheon_bank::{Bank, Spec, TimeUnit};
use rheon_codec::BankFiles;

/// The specs, as `json.dumps` of the Python builders' dicts writes them
/// (the fields a builder leaves at its default left out).
const SPECS: &str = r#"[
  {"name": "ridge_dt", "model": {"type": "ewridge", "ridge": 1e-6},
   "targets": ["y"], "features": ["x0", "x1", "x2"], "clock": "t",
   "half_life": "30m", "gap_cap": "2h", "group": "g", "embargo": "5m",
   "weight": "w", "min_weight": 3.0, "emit_sigma": true, "emit_zscore": true,
   "conformal": 0.9, "emit_clocks": true, "resid_quantiles": [0.5, 0.9]},
  {"name": "rls_s", "model": {"type": "rls"}, "targets": ["y"],
   "features": ["x0", "x1"], "group": "s", "half_life": 200.0, "min_weight": 5.0},
  {"name": "cls", "model": {"type": "ew_class", "classes": ["up", "down"], "precision_prior": 1.0},
   "targets": ["lab"], "features": ["x0", "x2"], "group": "s", "half_life": 100.0},
  {"name": "cov", "model": {"type": "ew_cov"}, "targets": ["x0"],
   "features": ["x0", "x1"], "group": "g", "half_life": 50.0},
  {"name": "lab_clk", "model": {"type": "ewridge"}, "targets": ["y"],
   "features": ["x0", "x1"], "clock": "t", "label_clock": "avail",
   "half_life": "30m", "gap_cap": "2h", "min_weight": 2.0, "emit_clocks": true},
  {"name": "kal_int", "model": {"type": "kalman", "coef_half_life": 100.0},
   "targets": ["y"], "features": ["x0"], "clock": "k", "gap_cap": 50.0,
   "half_life": 80.0, "emit_clocks": true},
  {"name": "aud", "model": {"type": "audit"}, "targets": ["y"], "features": ["x0", "x1"]}
]"#;

/// `n` rows of the stream, from `seed`.
fn stream(n: usize, seed: u64) -> Table {
    let mut r = lcg(seed);
    // 2024-03-10 06:00 UTC, the night New York's clocks went forward, in
    // microseconds: a zoned clock across a change of offset.
    let mut t = 1_710_050_400_000_000_i64;
    let mut k = 0_i32;
    let (mut ts, mut avail, mut ks) = (Vec::new(), Vec::new(), Vec::new());
    let mut avail_ok = Vec::new();
    for i in 0..n {
        if i > 0 {
            // A repeated instant now and then, else up to two minutes.
            t += [0, 1, 5, 30, 61, 120][(r() * 6.0) as usize] * 1_000_000;
            k += [0, 1, 1, 2, 3][(r() * 5.0) as usize];
        }
        ts.push(t);
        ks.push(k);
        // The label is known up to ten minutes later; one in 23 never.
        avail.push(t + (r() * 600.0) as i64 * 1_000_000);
        avail_ok.push(i % 23 != 7);
    }
    let g: Vec<i64> = (0..n).map(|_| (r() * 7.0) as i64).collect();
    let g_ok: Vec<bool> = (0..n).map(|i| i % 53 != 11).collect();
    let s: Vec<String> = (0..n)
        .map(|_| ["a", "b", "c", "d", "e"][(r() * 5.0) as usize].to_string())
        .collect();
    let mut x = |nan_every: usize| -> Vec<f64> {
        (0..n)
            .map(|i| {
                if nan_every > 0 && i % nan_every == 4 {
                    f64::NAN
                } else {
                    r() * 2.0 - 1.0
                }
            })
            .collect()
    };
    let (x0, x1, x2) = (x(13), x(0), x(0));
    let x1_ok: Vec<bool> = (0..n).map(|i| i % 17 != 9).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if i % 29 == 6 {
                f64::NAN
            } else {
                let x0 = if x0[i].is_nan() { 0.0 } else { x0[i] };
                0.3 + 1.5 * x0 - 0.7 * x1[i] + 0.2 * x2[i] + 0.3 * (r() - 0.5)
            }
        })
        .collect();
    let y_ok: Vec<bool> = (0..n).map(|i| i % 19 != 2).collect();
    let w: Vec<f64> = (0..n)
        .map(|i| if i % 31 == 0 { 0.0 } else { 0.5 + r() })
        .collect();
    let lab: Vec<String> = y
        .iter()
        .map(|&v| if v > 0.3 { "up" } else { "down" }.to_string())
        .collect();
    let lab_ok: Vec<bool> = (0..n).map(|i| y_ok[i] && !y[i].is_nan()).collect();
    let tz = Some("America/New_York".to_string());
    let mut table = Table::default();
    table
        .push(
            "t",
            Owned::Datetime(ts, TimeUnit::Microseconds, tz.clone()),
            None,
        )
        .push(
            "avail",
            Owned::Datetime(avail, TimeUnit::Microseconds, tz),
            Some(avail_ok),
        )
        .push("k", Owned::I32(ks), None)
        .push("g", Owned::I64(g), Some(g_ok))
        .push("s", Owned::Str(s), None)
        .push("x0", Owned::F64(x0), None)
        .push("x1", Owned::F64(x1), Some(x1_ok))
        .push("x2", Owned::F64(x2), None)
        .push("y", Owned::F64(y), Some(y_ok))
        .push("w", Owned::F64(w), None)
        .push("lab", Owned::Str(lab), Some(lab_ok))
        // A column no spec reads.
        .push(
            "note",
            Owned::Bool((0..n).map(|i| i % 2 == 0).collect()),
            None,
        );
    table
}

fn frame_specs(json: &str) -> Vec<rheon_polars::Spec> {
    serde_json::from_str(json).unwrap()
}

/// The stream through the facade (on `threads`) and through the frame
/// path, call by call, every output and every saved state held equal.
fn run(threads: Option<usize>, seed: u64) {
    let table = stream(2400, seed);
    let mut facade = Bank::new(Spec::list_from_json(SPECS).unwrap()).unwrap();
    facade.set_threads(threads).unwrap();
    let mut frame = rheon_polars::Bank::new(frame_specs(SPECS)).unwrap();
    let sizes = [1, 7, 50, 200, 3, 333, 64, 2, 120];
    let (mut lo, mut call) = (0, 0);
    while lo < table.height() {
        let hi = (lo + sizes[call % sizes.len()]).min(table.height());
        let part = table.slice(lo, hi);
        let batch = part.batch().with_row_base(lo);
        let df = part.frame();
        let ctx = format!("seed {seed}, threads {threads:?}, rows {lo}..{hi}");

        // Scoring, before the rows are learned; the targets left out on
        // every other call, as a server scoring new rows has none.
        let (sb, sdf) = if call % 2 == 0 {
            (batch.clone(), df.clone())
        } else {
            let mut scored = part.clone();
            scored.cols.retain(|(n, ..)| n != "y" && n != "lab");
            (scored.batch().with_row_base(lo), scored.frame())
        };
        let got = facade.predict(&sb).unwrap();
        let want = frame.predict_from(&sdf, lo).unwrap();
        assert_outputs(&got, &want, &format!("{ctx}, predict"));

        if call % 4 == 3 {
            facade.fit(&batch).unwrap();
            frame.fit_predict_from_with(&df, lo, true).unwrap();
        } else {
            let got = facade.fit_predict(&batch).unwrap();
            let want = frame.fit_predict_from(&df, lo).unwrap();
            assert_outputs(&got, &want, &format!("{ctx}, fit_predict"));
        }
        assert_eq!(
            facade.save_bytes().unwrap(),
            frame.save_bytes().unwrap(),
            "{ctx}: the saved states"
        );
        lo = hi;
        call += 1;
    }
    assert_eq!(facade.rows_fed(), frame.rows_fed());
    assert_eq!(facade.groups().len(), 7);
    let groups: Vec<usize> = facade.groups().iter().map(Vec::len).collect();
    let want: Vec<usize> = frame.groups().iter().map(Vec::len).collect();
    assert_eq!(groups, want);
    assert!(
        groups[0] >= 7,
        "every group key and the null one: {groups:?}"
    );
    let failures: Vec<Vec<(Option<String>, u64)>> = facade
        .solve_failures()
        .into_iter()
        .map(|v| {
            v.into_iter()
                .map(|(k, n)| (k.as_str().map(str::to_string), n))
                .collect()
        })
        .collect();
    let want: Vec<Vec<(Option<String>, u64)>> = frame
        .solve_failures()
        .into_iter()
        .map(|v| v.into_iter().map(|(k, n)| (k.0, n)).collect())
        .collect();
    assert_eq!(failures, want);
}

#[test]
fn a_realistic_stream_gives_the_frame_paths_outputs_and_state_to_the_bit() {
    run(None, 7);
}

#[test]
fn one_thread_gives_the_same_bits() {
    run(Some(1), 7);
}

#[test]
#[ignore = "extended: more seeds and threads of the realistic stream"]
fn more_seeds_give_the_frame_paths_outputs_and_state_to_the_bit() {
    for seed in [1, 2, 3] {
        for threads in [None, Some(1), Some(3)] {
            run(threads, seed);
        }
    }
}

/// The outputs are what the stream's specs say: each spec's output holds the
/// fields its spec names, and the stream exercises the forms a field can
/// take -- numbers, integers, instants, booleans, words, lists.
#[test]
fn the_stream_covers_every_kind_of_output_field() {
    let table = stream(600, 7);
    let specs = Spec::list_from_json(SPECS).unwrap();
    let mut bank = Bank::new(specs.clone()).unwrap();
    let out = bank.fit_predict(&table.batch()).unwrap();
    for (o, s) in out.iter().zip(&specs) {
        let names: Vec<&str> = o.fields().iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, s.output_fields(), "spec {:?}", s.name());
    }
    let mut kinds = std::collections::BTreeSet::new();
    for o in &out {
        for f in o.fields() {
            kinds.insert(
                format!("{:?}", f.dtype)
                    .split([' ', '(', '{'])
                    .next()
                    .unwrap()
                    .to_string(),
            );
        }
    }
    for k in ["Float64", "Datetime", "Int32", "Enum", "List"] {
        assert!(kinds.contains(k), "no {k} field among {kinds:?}");
    }
    // Some rows of every spec that predicts have a value, and some do not.
    let pred = out[0].field("pred_y").unwrap();
    let have = (0..pred.len()).filter(|&i| pred.is_valid(i)).count();
    assert!(have > 300 && have < 600, "{have} of 600 predicted");
    assert!(!bank.is_broken());
}

#[test]
fn prior_from_cap_refusal_keeps_rheon_bank_unbroken() {
    let specs = Spec::list_from_json(
        r#"[
            {"name": "parent", "model": {"type": "ewridge", "ridge": 0.1},
             "targets": ["y"], "features": ["x"], "clock": "t",
             "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0},
            {"name": "child", "model": {"type": "ewridge", "ridge": 0.1,
             "prior_from": "parent", "prior_weight": 5.0},
             "targets": ["y"], "features": ["x"], "clock": "t",
             "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0,
             "max_state_bytes": 4096}
        ]"#,
    )
    .unwrap();
    let mut bank = Bank::new(specs).unwrap();
    assert!(!bank.is_broken());

    let make = |start: usize, n: usize| {
        let t: Vec<f64> = (start..start + n).map(|i| i as f64).collect();
        let x: Vec<f64> = (start..start + n)
            .map(|i| (i as f64 * 0.25).sin())
            .collect();
        let y: Vec<f64> = x.iter().map(|&v| 1.0 + 2.0 * v).collect();
        (t, x, y)
    };
    let (t0, x0, y0) = make(0, 4);
    let b0 = rheon_bank::Batch::new(&[
        rheon_bank::Column::f64("t", &t0),
        rheon_bank::Column::f64("x", &x0),
        rheon_bank::Column::f64("y", &y0),
    ])
    .unwrap();
    bank.fit_predict(&b0).unwrap();
    assert!(!bank.is_broken());
    let saved = bank.save_bytes().unwrap();

    let (t1, x1, y1) = make(4, 80);
    let b1 = rheon_bank::Batch::new(&[
        rheon_bank::Column::f64("t", &t1),
        rheon_bank::Column::f64("x", &x1),
        rheon_bank::Column::f64("y", &y1),
    ])
    .unwrap();
    let err = bank.fit_predict(&b1).unwrap_err();
    assert!(err.to_string().contains("learned none of it"), "{err}");
    assert!(!bank.is_broken());
    assert_eq!(bank.save_bytes().unwrap(), saved);
}

/// A batch refused after the bank learned part of it breaks the bank, and
/// every way out of it says `Refused`, the kind `save_bytes` gives: the save
/// to a file too (it said `Io`, as if the filesystem had failed), and
/// `drop_groups`, which would change a state that cannot be saved.
#[test]
fn a_broken_bank_refuses_its_save_and_drop_groups() {
    use rheon_bank::{Column, ErrorKind, GroupKey};
    // A window ring past a refusing budget, found as the rows go in, since
    // drift resets keep the pre-pass from seeing it.
    let spec = Spec::from_json(
        r#"{"name": "m", "model": {"type": "ewridge", "window_size": 200.0,
            "snapshot_every": 1, "window_budget": {"refuse": 0.004}},
            "targets": ["y"], "features": ["x0", "x1"], "clock": "t",
            "gap_cap": 30.0, "half_life": 40.0, "min_weight": 0.0,
            "emit_drift": true, "drift_threshold": 20.0, "drift_action": "reset"}"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    let mut r = lcg(7);
    let n = 400;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x0: Vec<f64> = (0..n).map(|_| r()).collect();
    let x1: Vec<f64> = (0..n).map(|_| r()).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 * x0[i] - x1[i] + 0.1 * r()).collect();
    let batch = rheon_bank::Batch::new(&[
        Column::f64("t", &t),
        Column::f64("x0", &x0),
        Column::f64("x1", &x1),
        Column::f64("y", &y),
    ])
    .unwrap();
    assert!(bank.fit_predict(&batch).is_err());
    assert!(bank.is_broken());
    let dir = std::env::temp_dir().join(format!("rheon-bank-broken-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("b.state");
    let e = bank.save(&path).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
    assert!(e.message().contains("cannot go on"), "{e}");
    assert!(!path.exists());
    let e = bank.save_bytes().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
    let e = bank.drop_groups(&[GroupKey::null()], None).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
    assert!(e.message().contains("cannot go on"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn drain_to_releases_matured_rows_and_matches_uninterrupted_continuation() {
    let specs = Spec::list_from_json(
        r#"[{
            "name": "m",
            "model": {"type": "ewridge", "ridge": 0.1, "standardize": false},
            "targets": ["y"],
            "features": ["x"],
            "clock": "t",
            "half_life": 20.0,
            "gap_cap": 100.0,
            "embargo": 3.0,
            "min_weight": 1.0
        }]"#,
    )
    .unwrap();
    let t: Vec<f64> = (0..15).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..15).map(|i| ((i % 5) as f64) - 2.0).collect();
    let y: Vec<f64> = x.iter().map(|&v| 1.5 + 2.5 * v).collect();

    let first = rheon_bank::Batch::new(&[
        rheon_bank::Column::f64("t", &t[..10]),
        rheon_bank::Column::f64("x", &x[..10]),
        rheon_bank::Column::f64("y", &y[..10]),
    ])
    .unwrap();
    let rest = rheon_bank::Batch::new(&[
        rheon_bank::Column::f64("t", &t[10..]),
        rheon_bank::Column::f64("x", &x[10..]),
        rheon_bank::Column::f64("y", &y[10..]),
    ])
    .unwrap();

    let mut reference = Bank::new(specs.clone()).unwrap();
    reference.fit_predict(&first).unwrap();
    let ref_out = reference.fit_predict(&rest).unwrap();

    let mut bank = Bank::new(specs).unwrap();
    bank.fit_predict(&first).unwrap();
    assert_eq!(bank.rows_fed(), 10);
    // Step back is refused atomically.
    let saved = bank.save_bytes().unwrap();
    let back = bank.drain_to(rheon_bank::Clock::F64(5.0)).unwrap_err();
    assert_eq!(back.kind(), rheon_bank::ErrorKind::Refused);
    assert_eq!(bank.save_bytes().unwrap(), saved);
    // Wrong clock type maps to ErrorKind::WrongType and leaves bank unchanged.
    let wrong = bank.drain_to(rheon_bank::Clock::Nanos(10)).unwrap_err();
    assert_eq!(wrong.kind(), rheon_bank::ErrorKind::WrongType);
    assert_eq!(bank.save_bytes().unwrap(), saved);
    // Drain to t=10.0 releases the row at t=7.0 without changing rows_fed.
    assert_eq!(bank.drain_to(rheon_bank::Clock::F64(10.0)).unwrap(), 1);
    assert_eq!(bank.rows_fed(), 10);
    let got_out = bank.fit_predict(&rest).unwrap();
    assert_eq!(
        got_out[0].field("pred_y").unwrap().as_f64().unwrap(),
        ref_out[0].field("pred_y").unwrap().as_f64().unwrap()
    );
    assert_eq!(bank.save_bytes().unwrap(), reference.save_bytes().unwrap());
    // Full drain past remaining 3 held rows.
    assert_eq!(bank.drain_to(rheon_bank::Clock::F64(20.0)).unwrap(), 3);
    assert_eq!(bank.drain_to(rheon_bank::Clock::F64(20.0)).unwrap(), 0);
}
