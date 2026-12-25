//! The held rows' clock as a restarted instance reads it (the survivors of a
//! mutation sweep, batch CF).

use super::{held_as_read, held_since_restart};

/// A restarted instance leaves out the part of the held clock a fresh bank
/// would not have seen, and reads none where no row is held.
#[test]
fn a_restarted_instance_reads_the_held_clock_less_the_cut() {
    assert_eq!(held_since_restart(10.0, Some(3.0)), 7.0);
    assert_eq!(held_since_restart(10.0, Some(0.0)), 10.0);
    assert_eq!(held_since_restart(10.0, None), 0.0);
}

/// An instance not restarted, or a row that keeps no cut, reads the held clock
/// whole; a restarted one the row's cut, or the row's own where it is the
/// first held.
#[test]
fn the_held_clock_is_read_whole_until_a_restart() {
    let cut = Some(3.0);
    assert_eq!(held_as_read(10.0, false, Some(&cut), Some(2.0)), 10.0);
    assert_eq!(held_as_read(10.0, true, None, Some(2.0)), 10.0);
    assert_eq!(held_as_read(10.0, true, Some(&cut), Some(2.0)), 7.0);
    assert_eq!(held_as_read(10.0, true, Some(&None), Some(2.0)), 8.0);
    assert_eq!(held_as_read(10.0, true, Some(&None), None), 0.0);
}

/// `summary`'s settled fraction is the next row's: `1 − 2^(−T/h)`, `T` the
/// clock of every row so far, the rows an `embargo` still holds included.
#[test]
fn the_summary_counts_the_held_rows_clock() {
    let spec: crate::Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 100, "half_life": 20, "embargo": 5}"#,
    )
    .unwrap();
    let mut bank = crate::Bank::new(vec![spec]).unwrap();
    let t: Vec<f64> = (0..30).map(f64::from).collect();
    let x: Vec<f64> = (0..30).map(|i| f64::from(i % 7) - 3.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let df = polars::df!("t" => t, "x" => x, "y" => y).unwrap();
    bank.fit_predict(&df).unwrap();
    let summary = bank.summary(0, None).unwrap();
    let settled = summary
        .column("settled_frac")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let want = 1.0 - (-29.0_f64 / 20.0).exp2();
    assert!((settled - want).abs() < 1e-12, "{settled} {want}");
}
