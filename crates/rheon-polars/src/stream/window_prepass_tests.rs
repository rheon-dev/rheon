//! What the window's pre-pass reads of a chunk and of a stream, each held to
//! its definition: the rows' effect on a snapshot's size (`growth`), when a
//! ring could refuse at all, and that the pre-pass's verdict is the ring's.

use super::*;
use crate::{Bank, Spec};
use polars::prelude::*;

/// A spec of `model` over `x0` on the targets, with `extra` fields.
fn spec(model: &str, extra: &str) -> Spec {
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "features": ["x0"], "clock": "t",
            "gap_cap": 1000.0, "half_life": 1000.0, "min_weight": 0.0{extra}}}"#
    ))
    .unwrap();
    s.check().unwrap();
    s
}

const RIDGE: &str = r#"{"type": "ewridge", "window_size": 1e6, "snapshot_every": 1}"#;

fn ridge(window_budget: f64, extra: &str) -> Spec {
    spec(
        &format!(
            r#"{{"type": "ewridge", "window_size": 1e6, "snapshot_every": 1,
                "window_budget": {{"refuse": {window_budget}}}}}"#
        ),
        extra,
    )
}

fn mib(bytes: f64) -> f64 {
    bytes / (1024.0 * 1024.0)
}

fn stream(spec: &Spec) -> Stream {
    Stream::new_for(spec, 0).unwrap()
}

/// The bytes one snapshot of the stream's first ring takes, read off its
/// shadow after one row.
fn snapshot_bytes(s: &Stream) -> usize {
    let mut shadows = s.window_shadows(
        1,
        WindowGrowth {
            parts: false,
            weighs: false,
        },
    );
    shadows[0].0.learn(1.0, None);
    shadows[0].0.bytes()
}

fn held(w: f64, ys: &[Option<f64>]) -> PendingRow {
    PendingRow {
        arrived: None,
        d_clock: 1.0,
        d_fresh: 0.0,
        stamp: None,
        w,
        xs: vec![0.0],
        ys: ys.to_vec(),
        session_changed: false,
        blend: false,
        capped: false,
        clock: None,
        seq: 0,
        resolved: true,
        label: None,
        stale_prior: false,
    }
}

/// A row may part the Grams of its targets when one of its own targets is
/// present and another is not; rows outside `[base, base + rows)` are no
/// part of the chunk's run; a formula's targets are not known until they
/// resolve.
#[test]
fn the_growth_of_a_chunks_targets_is_read_from_its_own_rows() {
    let s = stream(&spec(RIDGE, r#", "targets": ["y0", "y1"]"#));
    let n = f64::NAN;
    // Rows 1 and 6 lack y1; the run is rows 2 to 4, three of them.
    let y0 = vec![1.0; 7];
    let y1 = vec![1.0, n, 1.0, 1.0, 1.0, 1.0, n];
    let rows = [0, 1, 2];
    let sp = spec(RIDGE, r#", "targets": ["y0", "y1"]"#);
    let parts = |y1: &[f64], formulas: bool| {
        s.growth(
            &sp,
            &[y0.clone(), y1.to_vec()],
            None,
            &rows,
            2,
            formulas,
        )
        .parts
    };
    assert!(!parts(&y1, false), "a gap before the run or past it");
    assert!(parts(&y1, true), "a formula's targets are unknown");
    for at in 2..5 {
        let mut gap = vec![1.0; 7];
        gap[at] = n;
        assert!(parts(&gap, false), "a gap at row {at} of the run");
    }
    // A row with no target at all parts nothing.
    let none = vec![1.0, 1.0, n, 1.0, 1.0, 1.0, 1.0];
    let mut y0_none = vec![1.0; 7];
    y0_none[2] = n;
    let g = s.growth(&sp, &[y0_none, none], None, &rows, 2, false);
    assert!(!g.parts);
}

/// A row may give a `prior_weight` fit a mean weight where its weight is not
/// 1, or where it is learned late (under `label_clock`).
#[test]
fn the_growth_of_a_chunks_weights_is_read_from_its_own_rows() {
    let sp = spec(RIDGE, r#", "targets": ["y0"]"#);
    let s = stream(&sp);
    let y = [vec![1.0; 7]];
    let rows = [0, 1, 2];
    let weighs = |sp: &Spec, w: Option<&[f64]>| s.growth(sp, &y, w, &rows, 2, false).weighs;
    assert!(!weighs(&sp, None));
    assert!(!weighs(&sp, Some(&[1.0; 7])));
    // Weights other than 1 outside rows 2 to 4 are no part of the run.
    assert!(!weighs(&sp, Some(&[0.5, 2.0, 1.0, 1.0, 1.0, 0.5, 2.0])));
    for at in 2..5 {
        let mut w = vec![1.0; 7];
        w[at] = 0.5;
        assert!(weighs(&sp, Some(&w)), "row {at}");
    }
    let late = spec(
        RIDGE,
        r#", "targets": ["y0"], "label_clock": "t_known""#,
    );
    assert!(weighs(&late, None));
}

/// The rows waiting for their labels are learned too: a gap among their
/// targets parts, and a weight other than 1 weighs.
#[test]
fn the_growth_counts_the_rows_held_for_their_labels() {
    let sp = spec(RIDGE, r#", "targets": ["y0", "y1"]"#);
    let y = [vec![1.0; 2], vec![1.0; 2]];
    let grow = |rows: &[PendingRow]| {
        let mut s = stream(&sp);
        for r in rows {
            s.persisted.pending.push_back(r.clone());
        }
        let g = s.growth(&sp, &y, None, &[0, 1], 0, false);
        (g.parts, g.weighs)
    };
    let both = [Some(1.0), Some(1.0)];
    assert_eq!(grow(&[held(1.0, &both)]), (false, false));
    assert_eq!(grow(&[held(1.0, &[None, None])]), (false, false));
    assert_eq!(grow(&[held(1.0, &[Some(1.0), None])]), (true, false));
    assert_eq!(grow(&[held(1.0, &[None, Some(1.0)])]), (true, false));
    assert_eq!(grow(&[held(0.5, &both)]), (false, true));
    // Any one of several.
    assert_eq!(
        grow(&[held(1.0, &both), held(0.5, &[None, Some(1.0)])]),
        (true, true)
    );
}

/// A ring could refuse a chunk when the snapshots its rows and the held ones
/// add, one a row, could pass the budget: `(rows + held) * s > B`, `s` the
/// bytes of one snapshot.
#[test]
fn a_ring_could_refuse_from_the_row_that_passes_its_budget() {
    let ew = r#"{"type": "ew_cov", "stats": ["mean"], "window_size": 1e6,
                 "snapshot_every": 1, "window_budget": {"refuse": B}}"#;
    let make = |bytes: f64| spec(&ew.replace('B', &mib(bytes).to_string()), "");
    let size = snapshot_bytes(&stream(&make(1e9)));
    // Room for ten snapshots and a half.
    let sp = make(10.5 * size as f64);
    let s = stream(&sp);
    assert!(!s.could_refuse_window(10));
    assert!(s.could_refuse_window(11));
    assert!(s.keeps_window_ring());
    assert!(!s.rings_could_refuse(10));
    assert!(s.rings_could_refuse(11));
    // Three rows held for their labels are learned with the chunk's.
    let mut with_held = stream(&sp);
    for _ in 0..3 {
        with_held.persisted.pending.push_back(held(1.0, &[]));
    }
    assert!(!with_held.could_refuse_window(7));
    assert!(with_held.could_refuse_window(8));
    // Without a budget that refuses, or without a window, nothing can.
    let thin = stream(&spec(
        r#"{"type": "ew_cov", "stats": ["mean"], "window_size": 1e6,
            "window_budget": {"thin": 1.0}}"#,
        "",
    ));
    assert!(!thin.could_refuse_window(1_000_000));
    let plain = stream(&spec(r#"{"type": "ew_cov", "stats": ["mean"]}"#, ""));
    assert!(!plain.could_refuse_window(1_000_000));
    assert!(!plain.rings_could_refuse(1_000_000));
    assert!(!plain.keeps_window_ring());
}

/// The residual spread's ring is a ring of the stream beside the model's,
/// and its shadow follows the models'.
#[test]
fn a_residual_ring_is_counted_with_the_models_rings() {
    let sp = ridge(1.0, r#", "targets": ["y0"], "emit_sigma": true"#);
    let s = stream(&sp);
    let none = WindowGrowth {
        parts: false,
        weighs: false,
    };
    assert_eq!(s.window_shadows(1, none).len(), 2);
    assert!(s.keeps_window_ring());
}

/// The snapshots' most size is what the rows can make them: a model whose
/// targets can part is shadowed grown (`true`), and the growth is judged at
/// the rows the replay would take.
#[test]
fn a_shadow_is_grown_only_where_the_rows_can_part_the_targets() {
    let size = snapshot_bytes(&stream(&ridge(
        1.0,
        r#", "targets": ["y0", "y1"]"#,
    )));
    let sp = ridge(
        mib(10.5 * size as f64),
        r#", "targets": ["y0", "y1"]"#,
    );
    let s = stream(&sp);
    let grown = |most: usize, parts: bool| {
        let shadows = s.window_shadows(
            most,
            WindowGrowth {
                parts,
                weighs: false,
            },
        );
        assert_eq!(shadows.len(), 1);
        shadows[0].1
    };
    assert!(!grown(10, false), "no row parts the targets");
    assert!(grown(10, true), "a ring of ten, each grown, passes the budget");
    assert!(!grown(2, true), "two snapshots, grown, still fit");
}

/// Feed `df` in pieces of `size` rows to a bank with the pre-pass and to one
/// without. Until a piece is refused their outputs are equal; a piece one
/// refuses the other refuses too, and the bank with the pre-pass is as it
/// was before the piece, while the one without has learned part of it and
/// stopped. Whether a piece was refused.
fn verdicts_match(sp: &Spec, df: &DataFrame, size: usize) -> bool {
    let mut with = Bank::new(vec![sp.clone()]).unwrap();
    let mut without = Bank::new(vec![sp.clone()]).unwrap();
    without.set_window_prepass(false);
    let mut start = 0;
    while start < df.height() {
        let piece = df.slice(start as i64, size);
        let before = with.save_bytes().unwrap();
        match (with.fit_predict(&piece), without.fit_predict(&piece)) {
            (Ok(a), Ok(b)) => {
                for (x, y) in a.iter().zip(&b) {
                    assert!(
                        x.as_materialized_series()
                            .equals_missing(y.as_materialized_series()),
                        "row {start}: the pre-pass changed an output"
                    );
                }
            }
            (Err(a), Err(b)) => {
                assert!(a.to_string().contains("window_budget"), "{a}");
                assert!(b.to_string().contains("window_budget"), "{b}");
                assert_eq!(
                    with.save_bytes().unwrap(),
                    before,
                    "row {start}: the refused piece taught the bank something"
                );
                assert!(without.save_bytes().is_err());
                return true;
            }
            (a, b) => panic!(
                "row {start}: with the pre-pass {:?}, without it {:?}",
                a.map(|_| ()),
                b.map(|_| ())
            ),
        }
        start += size;
    }
    false
}

/// [`verdicts_match`] at budgets from a hundred bytes to some tens of
/// kilobytes, each 12% above the last: somewhere among them the ring passes
/// at a row of the chunk, and somewhere a ring of the grown size passes
/// where the ring as it stands does not. Some budget must refuse and some
/// must not.
fn every_budget(sp: &dyn Fn(f64) -> Spec, df: &DataFrame, size: usize) {
    let (mut refused, mut taken) = (0, 0);
    let mut bytes = 100.0_f64;
    while bytes < 60_000.0 {
        if verdicts_match(&sp(mib(bytes)), df, size) {
            refused += 1;
        } else {
            taken += 1;
        }
        bytes *= 1.12;
    }
    assert!(refused > 3 && taken > 3, "refused {refused}, taken {taken}");
}

/// `n` rows a unit apart, `x0`, two targets with a gap in `y1` every third
/// row, weights that are not 1, a clock for the labels three units on, a
/// session changing every `session_rows` rows and a weight of 0 every
/// `zero_every` rows.
fn frame(n: usize, session_rows: usize, zero_every: usize) -> DataFrame {
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 101.0).collect();
    let y0: Vec<f64> = x.iter().map(|v| 2.0 * v + 0.1).collect();
    let y1: Vec<Option<f64>> = x
        .iter()
        .enumerate()
        .map(|(i, v)| (i % 3 != 1).then_some(1.0 - v))
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| {
            if zero_every > 0 && i % zero_every == zero_every - 1 {
                0.0
            } else {
                1.0 + 0.25 * ((i % 3) as f64)
            }
        })
        .collect();
    let known: Vec<f64> = t.iter().map(|v| v + 3.0).collect();
    let s: Vec<String> = (0..n).map(|i| format!("s{}", i / session_rows)).collect();
    let prior: Vec<Series> = (0..n)
        .map(|_| Series::new("".into(), [0.0, 2.0]))
        .collect();
    df!("t" => t, "x0" => x, "y0" => y0, "y1" => y1, "w" => w,
        "t_known" => known, "s" => s, "p" => prior)
    .unwrap()
}

/// Targets with gaps part their shared Gram, so a snapshot's size is known
/// only from the rows: where the grown size would pass the budget and the
/// size as it stands would not, a copy runs the chunk and the bank still
/// refuses it whole.
#[test]
fn a_ring_whose_targets_part_is_refused_whole() {
    let df = frame(60, 1000, 0);
    let sp = |b: f64| ridge(b, r#", "targets": ["y0", "y1"]"#);
    every_budget(&sp, &df, 60);
}

/// `emit_drift` alone resets nothing, so the replay still sees the whole
/// run; only `drift_action = "reset"` makes it stand down.
#[test]
fn a_ring_under_a_drift_flag_is_refused_whole() {
    let df = frame(60, 1000, 0);
    let sp = |b: f64| {
        ridge(
            b,
            r#", "targets": ["y0"], "emit_drift": true, "drift_threshold": 1e9"#,
        )
    };
    every_budget(&sp, &df, 60);
}

/// Weights other than 1 give a `prior_weight` fit (its prior the column `p`)
/// a mean weight to keep in its snapshots.
#[test]
fn a_ring_whose_rows_weigh_is_refused_whole() {
    let df = frame(60, 1000, 0);
    let sp = |b: f64| {
        spec(
            &format!(
                r#"{{"type": "ewridge", "window_size": 1e6, "snapshot_every": 1,
                    "coef_prior": "p", "prior_weight": 1.0,
                    "window_budget": {{"refuse": {b}}}}}"#
            ),
            r#", "targets": ["y0"], "weight": "w""#,
        )
    };
    every_budget(&sp, &df, 60);
}

/// Rows held for an `embargo` are learned in the pieces after their own,
/// and rows of weight 0 release none of them and add no snapshot.
#[test]
fn a_ring_behind_an_embargo_is_refused_whole() {
    let df = frame(60, 1000, 5);
    let sp = |b: f64| {
        ridge(
            b,
            r#", "targets": ["y0"], "embargo": 4.0, "weight": "w""#,
        )
    };
    every_budget(&sp, &df, 11);
}

/// Under `label_clock` a row is scored, held and learned when its label
/// comes.
#[test]
fn a_ring_behind_a_label_clock_is_refused_whole() {
    let df = frame(60, 1000, 7);
    let sp = |b: f64| {
        ridge(
            b,
            r#", "targets": ["y0"], "label_clock": "t_known", "weight": "w""#,
        )
    };
    every_budget(&sp, &df, 11);
}

/// A reset session starts the models and their rings again, so a ring that
/// fills only over two sessions is never full.
#[test]
fn a_ring_reset_by_its_sessions_is_judged_from_each_start() {
    let df = frame(60, 20, 0);
    let sp = |b: f64| {
        ridge(
            b,
            r#", "targets": ["y0"], "session": "s", "session_gap": "reset""#,
        )
    };
    every_budget(&sp, &df, 60);
}

/// A released row enters an `embargo` ring at the time of the row that
/// releases it, and a `label_clock` ring at its own: with a window shorter
/// than a few delays, the two hold different numbers of snapshots.
#[test]
fn a_short_window_behind_a_delay_is_judged_at_the_rings_stamps() {
    let df = frame(60, 1000, 0);
    for delay in [r#", "embargo": 4.0"#, r#", "label_clock": "t_known""#] {
        let sp = |b: f64| {
            spec(
                &format!(
                    r#"{{"type": "ewridge", "window_size": 9.0, "snapshot_every": 1,
                        "window_budget": {{"refuse": {b}}}}}"#
                ),
                &format!(r#", "targets": ["y0"]{delay}"#),
            )
        };
        every_budget(&sp, &df, 60);
    }
}
