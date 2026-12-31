//! A row whose label comes late joins the window's snapshots that follow it.
//! Where one of its targets is null and another is not, a snapshot whose
//! targets shared a Gram takes a second: the ring grows without a snapshot
//! more. `window_budget` is a promise about those bytes, so they are counted
//! on the row that adds them. A bank under it then saves only states it
//! loads, a loaded bank goes on as the one that saved it, and a refused
//! chunk is refused before any of it is learned.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` rows a clock unit apart, two targets, `z` null on 3 rows in 10, and
/// labels that come at once or up to 12 units on, so that rows are learned
/// out of their order.
fn frame(n: usize, seed: u64) -> DataFrame {
    let mut r = Draw(seed);
    let mut col = |f: &mut dyn FnMut(&mut Draw, usize) -> Option<f64>| -> Vec<Option<f64>> {
        (0..n).map(|i| f(&mut r, i)).collect()
    };
    let x0 = col(&mut |r, _| Some(2.0 * r.unit() - 1.0));
    let x1 = col(&mut |r, _| Some(2.0 * r.unit() - 1.0));
    let y = col(&mut |r, i| Some(x0[i]? - 0.5 * x1[i]? + 0.1 * r.unit()));
    let z = col(&mut |r, i| (r.unit() > 0.3).then(|| 0.3 * x0[i].unwrap_or(0.0) + 0.1 * r.unit()));
    let label = col(&mut |r, i| {
        let late = if r.unit() < 0.5 { 0.0 } else { 12.0 * r.unit() };
        Some(i as f64 + late)
    });
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    df!("t" => t, "x0" => x0, "x1" => x1, "y" => y, "z" => z, "lt" => label).unwrap()
}

/// `kind` under a window of 40 and `budget`, `more` its other settings and
/// `hold` its decay and what its rows wait for.
fn spec((kind, more, hold): Case, budget: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "{kind}", {more} "window_size": 40.0,
            "window_budget": {budget}}}, "targets": ["y", "z"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 50.0, {hold},
            "min_weight": 0.0}}"#
    ))
    .unwrap()
}

type Case = (&'static str, &'static str, &'static str);

/// The seeds, cases and budgets a check runs over: a few on each commit,
/// all of them in the extended tier.
type Over = (u64, &'static [Case], &'static [f64]);

const FEW: Over = (1, &[CASES[0]], &[0.006, 0.02]);
const ALL: Over = (2, &CASES, &BUDGETS);

const LATE: &str = r#""half_life": 30.0, "label_clock": "lt""#;
const LATE_UNDECAYED: &str = r#""half_life": "inf", "label_clock": "lt""#;
const HELD: &str = r#""half_life": 30.0, "embargo": 5.0"#;

const CASES: [Case; 7] = [
    ("ewridge", "", LATE),
    ("ewridge", "", LATE_UNDECAYED),
    ("ewridge", "", HELD),
    ("ewridge", r#""max_rows_between_snapshots": 3,"#, LATE),
    ("ewridge", r#""target_gaps": "pairwise","#, LATE),
    ("lasso", r#""penalties": [0.1, 0.01],"#, LATE),
    ("lasso", r#""penalties": [0.1, 0.01],"#, HELD),
];

/// Budgets in MiB, from one a snapshot or two fills to one the window never
/// reaches.
const BUDGETS: [f64; 7] = [0.001, 0.003, 0.006, 0.012, 0.02, 0.03, 0.06];

/// Each output's fields but the coefficients, which are written on a
/// chunk's last row, compared as numbers, nulls and lists.
fn same(a: &[Column], b: &[Column], tag: &str) {
    assert_eq!(a.len(), b.len(), "{tag}");
    let fields = |c: &Column| {
        let c = c.rechunk();
        let mut f = c.struct_().unwrap().fields_as_series();
        f.retain(|f| !f.name().contains("coef"));
        f
    };
    for (a, b) in a.iter().zip(b) {
        let (a, b) = (fields(a), fields(b));
        assert!(a.len() > 5 && a.len() == b.len(), "{tag}");
        for (a, b) in a.iter().zip(&b) {
            assert!(a.equals_missing(b), "{tag}: {} differs", a.name());
        }
    }
}

/// Every state a bank saves under its budget loads under it, and the loaded
/// bank predicts and saves what the one never saved does, to the bit.
fn saves_load_and_go_on((seeds, cases, budgets): Over) {
    let mut loaded = 0;
    for seed in 1..=seeds {
        let df = frame(150, seed);
        for &case in cases {
            for mode in ["refuse", "thin"] {
                for &mib in budgets {
                    let s = spec(case, &format!(r#"{{"{mode}": {mib}}}"#));
                    let tag = format!("{case:?} {mode} {mib}, seed {seed}");
                    let mut bank = Bank::new(vec![s.clone()]).unwrap();
                    for start in (0..150).step_by(10) {
                        let saved = bank.save_bytes().unwrap();
                        let mut back = Bank::load_bytes(&saved, Some(std::slice::from_ref(&s)))
                            .unwrap_or_else(|e| panic!("{tag}, before row {start}: {e}"));
                        loaded += 1;
                        let piece = df.slice(start, 10);
                        let here = format!("{tag}, rows from {start}");
                        match (bank.fit_predict(&piece), back.fit_predict(&piece)) {
                            (Ok(a), Ok(b)) => same(&a, &b, &here),
                            (Err(a), Err(b)) => {
                                assert_eq!(a.to_string(), b.to_string(), "{here}");
                                break;
                            }
                            (a, b) => panic!("{here}: {:?} {:?}", a.err(), b.err()),
                        }
                        assert_eq!(
                            bank.save_bytes().unwrap(),
                            back.save_bytes().unwrap(),
                            "{here}: the states part"
                        );
                    }
                }
            }
        }
    }
    assert!(loaded > 20 * cases.len(), "{loaded}");
}

/// Blocks thinned together hold a Gram for each target any of them told
/// apart, more than they were counted at: the window is thinned until those
/// fit, so a state saved after any row is the one its load holds.
#[test]
fn a_thinned_window_fits_its_budget_after_every_row() {
    for (case, mib) in [(CASES[6], 0.001), (CASES[2], 0.001), (CASES[2], 0.002)] {
        for seed in 1..=3 {
            let df = frame(60, seed);
            let s = spec(case, &format!(r#"{{"thin": {mib}}}"#));
            let mut bank = Bank::new(vec![s.clone()]).unwrap();
            for start in 0..60 {
                bank.fit_predict(&df.slice(start, 1)).unwrap();
                let saved = bank.save_bytes().unwrap();
                let back = Bank::load_bytes(&saved, Some(std::slice::from_ref(&s))).unwrap();
                let again = back.save_bytes().unwrap();
                assert!(saved == again, "{case:?} {mib}, seed {seed}, row {start}");
            }
        }
    }
}

/// The input row a refusal names, counted from the stream's first.
fn refused_row(e: &str, start: usize) -> usize {
    let at = "at the chunk's row ";
    let i = e.find(at).unwrap_or_else(|| panic!("names no row: {e}")) + at.len();
    let digits: String = e[i..].chars().take_while(char::is_ascii_digit).collect();
    start + digits.parse::<usize>().unwrap()
}

/// A chunk that a row's growth would take past a refusing budget is refused
/// before it is learned, naming that row, the same however the rows are cut
/// into chunks; and the bank is as it was, and goes on.
fn growth_is_known_before((seeds, cases, budgets): Over) {
    let mut refused = 0;
    for seed in 1..=seeds {
        let df = frame(150, seed);
        for &case in cases {
            for &mib in budgets {
                let s = spec(case, &format!(r#"{{"refuse": {mib}}}"#));
                let mut rows = Vec::new();
                for size in [1usize, 7, 50, 150] {
                    let tag = format!("{case:?} {mib}, seed {seed}, pieces of {size}");
                    let mut bank = Bank::new(vec![s.clone()]).unwrap();
                    let mut at = None;
                    for start in (0..150).step_by(size) {
                        let piece = df.slice(start as i64, size);
                        let before = bank.save_bytes().unwrap();
                        if let Err(e) = bank.fit_predict(&piece) {
                            at = Some(refused_row(&e.to_string(), start));
                            assert_eq!(bank.save_bytes().unwrap(), before, "{tag}: {e}");
                            bank.predict(&piece).unwrap();
                            break;
                        }
                    }
                    rows.push(at);
                }
                assert!(
                    rows.iter().all(|r| *r == rows[0]),
                    "{case:?} {mib}, seed {seed}: refused at {rows:?}"
                );
                refused += usize::from(rows[0].is_some());
            }
        }
    }
    assert!(refused >= cases.len(), "{refused}");
}

/// A ring thins on the row that takes it past its budget, a late one or
/// not: the outputs do not depend on how the rows are cut into chunks.
fn thins_alike((seeds, cases, budgets): Over) {
    for seed in 1..=seeds {
        let df = frame(150, seed);
        for &case in cases {
            for &mib in budgets {
                let s = spec(case, &format!(r#"{{"thin": {mib}}}"#));
                let run = |size: usize| {
                    let mut bank = Bank::new(vec![s.clone()]).unwrap();
                    let mut out: Vec<Column> = Vec::new();
                    for start in (0..150).step_by(size) {
                        let part = bank.fit_predict(&df.slice(start as i64, size)).unwrap();
                        if out.is_empty() {
                            out = part;
                        } else {
                            for (o, p) in out.iter_mut().zip(&part) {
                                o.append(p).unwrap();
                            }
                        }
                    }
                    (out, bank.save_bytes().unwrap())
                };
                let (whole, state) = run(150);
                for size in [1, 11] {
                    let tag = format!("{case:?} {mib}, seed {seed}, pieces of {size}");
                    let (out, end) = run(size);
                    same(&whole, &out, &tag);
                    assert_eq!(state, end, "{tag}: the states part");
                }
            }
        }
    }
}

#[test]
fn every_state_saved_under_a_budget_loads_and_goes_on() {
    saves_load_and_go_on(FEW);
}

#[test]
#[ignore = "extended: a second or more (8 s)"]
fn every_state_saved_under_a_budget_loads_and_goes_on_in_every_case() {
    saves_load_and_go_on(ALL);
}

#[test]
fn a_rows_growth_is_known_before_the_row_is_learned() {
    growth_is_known_before(FEW);
}

#[test]
#[ignore = "extended: a second or more (8 s)"]
fn a_rows_growth_is_known_before_the_row_is_learned_in_every_case() {
    growth_is_known_before(ALL);
}

#[test]
fn a_ring_thins_alike_at_any_chunking() {
    thins_alike(FEW);
}

#[test]
#[ignore = "extended: a second or more (8 s)"]
fn a_ring_thins_alike_at_any_chunking_in_every_case() {
    thins_alike(ALL);
}

/// Without decay a window keeps the low parts of its sums of squared
/// weights from its first row on. The first chunk's refusal counts them, for
/// every kind that keeps a ring: at any chunking it names the same row, and
/// the bank has learned none of the chunk.
#[test]
fn a_first_chunk_counts_what_an_undecayed_window_keeps() {
    let n = 24;
    let mut df = frame(n, 1);
    let class: Vec<&str> = (0..n).map(|i| ["a", "b"][i % 2]).collect();
    df.with_column(Column::new("c".into(), class)).unwrap();
    let kinds = [
        ("ew_cov", r#""stats": ["mean", "var", "cov"],"#, "[]"),
        ("marginal", "", r#"["y"]"#),
        (
            "ew_class",
            r#""classes": ["a", "b"], "precision_prior": 1.0,"#,
            r#"["c"]"#,
        ),
        ("ewridge", "", r#"["y"]"#),
        ("lasso", r#""penalties": [0.1],"#, r#"["y"]"#),
    ];
    for (kind, more, targets) in kinds {
        // The first snapshot's bytes, which a budget of nothing names; then
        // budgets a float either side of every count of snapshots up to 4.
        let at = |bytes: f64, size: usize| {
            let mib = bytes / (1024.0 * 1024.0);
            let s: Spec = serde_json::from_str(&format!(
                r#"{{"name": "m", "model": {{"type": "{kind}", {more} "window_size": 20.0,
                    "window_budget": {{"refuse": {mib}}}}}, "targets": {targets},
                    "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0,
                    "half_life": "inf", "min_weight": 0.0}}"#
            ))
            .unwrap();
            let mut bank = Bank::new(vec![s]).unwrap();
            for start in (0..n).step_by(size) {
                let before = bank.save_bytes().unwrap();
                if let Err(e) = bank.fit_predict(&df.slice(start as i64, size)) {
                    let tag = format!("{kind} at {bytes} bytes, pieces of {size}");
                    assert!(bank.save_bytes().ok() == Some(before), "{tag}: {e}");
                    return Some(refused_row(&e.to_string(), start));
                }
            }
            None
        };
        let one = (1..4000)
            .step_by(8)
            .find(|b| at(f64::from(*b), 1) != Some(0))
            .unwrap_or_else(|| panic!("{kind}: no budget holds one snapshot"));
        for snapshots in 1..=4 {
            for off in [-24, -16, -8, 0, 8] {
                let bytes = f64::from(snapshots * one + off);
                let rows = [1, 5, n].map(|size| at(bytes, size));
                assert_eq!(rows, [rows[0]; 3], "{kind} at {bytes} bytes");
            }
        }
    }
}

/// One row that lacks a target parts the model's Grams once it is learned,
/// so the next snapshot is larger than the newest held, though no row after
/// it lacks a target. A budget that the rows up to there fit in, and the
/// larger snapshot does not, refuses the row after it before it is learned,
/// whole and row by row.
#[test]
fn the_next_snapshot_is_sized_by_the_model_not_by_the_newest_held() {
    let (n, lacks) = (45, 30);
    let mut df = frame(n, 3);
    let z: Vec<Option<f64>> = (0..n)
        .map(|i| (i != lacks).then_some((i % 7) as f64))
        .collect();
    df.with_column(Column::new("z".into(), z)).unwrap();
    for (kind, more) in [("ewridge", ""), ("lasso", r#""penalties": [0.1],"#)] {
        let at = |bytes: usize, size: usize| {
            let mib = bytes as f64 / (1024.0 * 1024.0);
            let s: Spec = serde_json::from_str(&format!(
                r#"{{"name": "m", "model": {{"type": "{kind}", {more} "window_size": 60.0,
                    "window_budget": {{"refuse": {mib}}}}}, "targets": ["y", "z"],
                    "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0,
                    "half_life": 30.0, "min_weight": 0.0}}"#
            ))
            .unwrap();
            let mut bank = Bank::new(vec![s]).unwrap();
            for start in (0..n).step_by(size) {
                let before = bank.save_bytes().unwrap();
                if let Err(e) = bank.fit_predict(&df.slice(start as i64, size)) {
                    let tag = format!("{kind} at {bytes} bytes, pieces of {size}");
                    assert!(bank.save_bytes().ok() == Some(before), "{tag}: {e}");
                    return Some(refused_row(&e.to_string(), start));
                }
            }
            None
        };
        let one = (8..4000)
            .step_by(8)
            .find(|b| at(*b, 1) != Some(0))
            .unwrap_or_else(|| panic!("{kind}: no budget holds one snapshot"));
        // A snapshot before each row up to the one that lacks a target; the
        // next would fit at their size.
        let mut on_the_next = 0;
        for off in [-8, 0, 8, 16, 32, 64] {
            let bytes = ((lacks + 2) * one).checked_add_signed(off).unwrap();
            let rows = [n, 7, 1].map(|size| at(bytes, size));
            assert_eq!(rows, [rows[0]; 3], "{kind} at {bytes} bytes");
            on_the_next += usize::from(rows[0] == Some(lacks + 1));
        }
        assert!(on_the_next > 1, "{kind}: {on_the_next}");
    }
}
