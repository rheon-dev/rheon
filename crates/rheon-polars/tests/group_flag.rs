//! `group_close = ["flag"]` with `group_close_on` (PLAN 709): a row of
//! weight above 0 its flag column holds true at is learned, then its group
//! closes. The oracle is `drop_groups` called just after each flagged row,
//! on a bank without the rule: the outputs agree to the bit, at any
//! chunking. Beside `"idle"`, the idle closes come just before their
//! closing row and the flag's just after theirs.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, GroupKey, Spec};

/// A grouped ridge, `close` spliced in as JSON.
fn spec(close: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{
            "name": "m",
            "model": {{"type": "ewridge", "ridge": 1e-3, "max_rows_between_solves": 1}},
            "targets": ["y"],
            "features": ["x0", "x1"],
            "clock": "t",
            "half_life": 20.0,
            "gap_cap": 1000.0,
            "weight": "w",
            "coef_every": 0,
            "group": "g"
            {close}
        }}"#
    ))
    .unwrap()
}

fn flag_spec() -> Spec {
    spec(r#", "group_close": ["flag"], "group_close_on": "f""#)
}

fn both_spec(idle: f64) -> Spec {
    spec(&format!(
        r#", "group_close": ["flag", "idle"], "group_idle": {idle}, "group_close_on": "f""#
    ))
}

/// A seeded stream over `groups` groups, a flag now and then (on rows of
/// weight 0 too, and null now and then), in clock order across groups
/// where `ordered`, else each group's clock its own.
fn stream(n: usize, groups: u64, seed: u64, ordered: bool) -> DataFrame {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s >> 11
    };
    let mut t = 0.0f64;
    let mut own: Vec<f64> = vec![0.0; groups as usize];
    let (mut ts, mut gs, mut x0, mut x1, mut y, mut w, mut f) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::<Option<bool>>::new(),
    );
    for _ in 0..n {
        let step = match next() % 20 {
            0..=5 => 0.0,
            6..=17 => 1.0,
            18 => 7.0,
            _ => 15.0,
        };
        let g = next() % groups;
        let now = if ordered {
            t += step;
            t
        } else {
            own[g as usize] += step;
            own[g as usize] + 100.0 * g as f64
        };
        let a = (next() % 1000) as f64 / 500.0 - 1.0;
        let b = (next() % 1000) as f64 / 500.0 - 1.0;
        ts.push(now);
        gs.push(format!("g{g}"));
        x0.push(a);
        x1.push(b);
        y.push(0.5 * a - 1.5 * b + g as f64 + (next() % 100) as f64 / 1000.0);
        w.push(if next() % 9 == 0 { 0.0 } else { 1.0 });
        f.push(match next() % 30 {
            0 | 1 => Some(true),
            2 => None,
            _ => Some(false),
        });
    }
    df!("t" => ts, "g" => gs, "x0" => x0, "x1" => x1, "y" => y, "w" => w, "f" => f).unwrap()
}

/// The closes the rules say, row by row: `(row, after, group)`, where
/// `after` is whether the group closes just after the row (a flag) or just
/// before it (`"idle"`, when `idle` is given). The flags on rows of weight
/// 0 are counted apart.
fn closes(df: &DataFrame, idle: Option<f64>) -> (Vec<(usize, bool, String)>, usize) {
    let t = df.column("t").unwrap().f64().unwrap();
    let g = df.column("g").unwrap().str().unwrap();
    let w = df.column("w").unwrap().f64().unwrap();
    let f = df.column("f").unwrap().bool().unwrap();
    let mut last: std::collections::BTreeMap<String, f64> = Default::default();
    let (mut out, mut ignored) = (Vec::new(), 0);
    for r in 0..df.height() {
        let flagged = f.get(r) == Some(true);
        if w.get(r) == Some(0.0) {
            ignored += usize::from(flagged);
            continue;
        }
        let now = t.get(r).unwrap();
        let key = g.get(r).unwrap().to_string();
        if let Some(idle) = idle {
            let gone: Vec<String> = last
                .iter()
                .filter(|(_, l)| now - **l > idle)
                .map(|(k, _)| k.clone())
                .collect();
            for k in gone {
                last.remove(&k);
                out.push((r, false, k));
            }
            last.insert(key.clone(), now);
        }
        if flagged {
            last.remove(&key);
            out.push((r, true, key));
        }
    }
    (out, ignored)
}

fn stack(frames: Vec<DataFrame>) -> DataFrame {
    let mut it = frames.into_iter();
    let mut acc = it.next().unwrap();
    for d in it {
        acc.vstack_mut(&d).unwrap();
    }
    acc
}

/// `df` through `bank` in chunks cut at `cuts` (sorted row places).
fn run(bank: &mut Bank, df: &DataFrame, cuts: &[usize]) -> DataFrame {
    let mut at = 0;
    let mut outs = Vec::new();
    for &c in cuts.iter().chain(std::iter::once(&df.height())) {
        if c <= at {
            continue;
        }
        let chunk = df.slice(at as i64, c - at);
        outs.push(DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap());
        at = c;
    }
    stack(outs)
}

fn fields(df: &DataFrame) -> DataFrame {
    let s = df.column("m").unwrap().struct_().unwrap();
    let cols: Vec<Column> = s.fields_as_series().into_iter().map(Column::from).collect();
    DataFrame::new(df.height(), cols).unwrap()
}

/// Whether two outputs agree, saying where they first part if not.
fn same(a: &DataFrame, b: &DataFrame) -> bool {
    let (a, b) = (fields(a), fields(b));
    if a.equals_missing(&b) {
        return true;
    }
    for (x, y) in a.columns().iter().zip(b.columns()) {
        let (x, y) = (x.as_materialized_series(), y.as_materialized_series());
        for i in 0..x.len().min(y.len()) {
            let (p, q) = (x.get(i).unwrap(), y.get(i).unwrap());
            if p != q && !(format!("{p}") == "NaN" && format!("{q}") == "NaN") {
                eprintln!("{} row {i}: {p} vs {q}", x.name());
                return false;
            }
        }
    }
    eprintln!("heights {} vs {}", a.height(), b.height());
    false
}

/// The oracle: a bank without the rules, each group the rules close
/// dropped just before (`"idle"`) or just after (a flag) its row.
fn oracle(df: &DataFrame, idle: Option<f64>) -> DataFrame {
    let (closing, _) = closes(df, idle);
    assert!(closing.len() > 5, "the stream should close groups");
    let mut bank = Bank::new(vec![spec("")]).unwrap();
    let mut outs = Vec::new();
    let mut at = 0;
    // A drop at (row, after) happens once the rows before `row`, and `row`
    // itself where `after`, are fed.
    for (r, after, g) in &closing {
        let to = r + usize::from(*after);
        if to > at {
            let chunk = df.slice(at as i64, to - at);
            outs.push(DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap());
            at = to;
        }
        bank.drop_groups(&[GroupKey(Some(g.clone()))], None)
            .unwrap();
    }
    let chunk = df.slice(at as i64, df.height() - at);
    outs.push(DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap());
    stack(outs)
}

fn count(bank: &Bank, column: &str) -> Option<i64> {
    let s = bank.summary(0, None).unwrap();
    s.column(column).unwrap().i64().unwrap().get(0)
}

#[test]
fn a_flag_close_is_drop_groups_just_after_the_flagged_row() {
    let df = stream(600, 6, 7, true);
    let mut bank = Bank::new(vec![flag_spec()]).unwrap();
    let got = run(&mut bank, &df, &[]);
    assert!(same(&got, &oracle(&df, None)));
    let (closing, ignored) = closes(&df, None);
    assert!(ignored > 0, "the stream should flag rows of weight 0");
    assert_eq!(
        bank.closed_groups(None, false).unwrap().height(),
        closing.len()
    );
    assert_eq!(
        count(&bank, "groups_closed_flag"),
        Some(closing.len() as i64)
    );
    assert_eq!(count(&bank, "close_flags_ignored"), Some(ignored as i64));
    assert_eq!(count(&bank, "groups_closed_idle"), None);
}

/// The flag reads each group's own rows: no order across groups is asked.
#[test]
fn a_flag_close_needs_no_order_across_groups() {
    let df = stream(500, 5, 3, false);
    let mut bank = Bank::new(vec![flag_spec()]).unwrap();
    let got = run(&mut bank, &df, &[]);
    assert!(same(&got, &oracle(&df, None)));
}

#[test]
fn a_flag_close_is_the_same_at_any_chunking() {
    for (spec, ordered) in [(flag_spec(), false), (both_spec(6.0), true)] {
        let df = stream(400, 5, 11, ordered);
        let mut one = Bank::new(vec![spec.clone()]).unwrap();
        let whole = run(&mut one, &df, &[]);
        let whole_closed = one.closed_groups(None, true).unwrap();
        for step in [1usize, 2, 3, 7, 64] {
            let cuts: Vec<usize> = (step..df.height()).step_by(step).collect();
            let mut bank = Bank::new(vec![spec.clone()]).unwrap();
            let got = run(&mut bank, &df, &cuts);
            assert!(same(&got, &whole), "step {step}");
            let closed = bank.closed_groups(None, true).unwrap();
            assert!(closed.equals_missing(&whole_closed), "step {step}");
            assert_eq!(bank.save_bytes(), one.save_bytes(), "step {step}");
        }
    }
}

#[test]
fn a_flag_beside_idle_is_both_oracles_at_once() {
    let df = stream(600, 6, 5, true);
    let mut bank = Bank::new(vec![both_spec(8.0)]).unwrap();
    let got = run(&mut bank, &df, &[]);
    assert!(same(&got, &oracle(&df, Some(8.0))));
    let (closing, _) = closes(&df, Some(8.0));
    let flags = closing.iter().filter(|c| c.1).count() as i64;
    assert!(flags > 0 && (closing.len() as i64) > flags);
    assert_eq!(count(&bank, "groups_closed_flag"), Some(flags));
    assert_eq!(
        count(&bank, "groups_closed_idle"),
        Some(closing.len() as i64 - flags)
    );
}

fn tiny(f: [Option<bool>; 3], w: [f64; 3]) -> DataFrame {
    df!(
        "t" => [0.0, 1.0, 2.0],
        "g" => ["a", "a", "a"],
        "x0" => [0.1, 0.2, 0.3],
        "x1" => [0.3, 0.2, 0.1],
        "y" => [1.0, 2.0, 3.0],
        "w" => w,
        "f" => f,
    )
    .unwrap()
}

/// True closes; false and null do not; a flag on a row of weight 0 closes
/// nothing and is counted. The flagged row is the closed row's last.
#[test]
fn only_a_true_flag_on_a_learned_row_closes() {
    let closed = |f, w| {
        let mut bank = Bank::new(vec![flag_spec()]).unwrap();
        bank.fit_predict(&tiny(f, w)).unwrap();
        let rows = bank.closed_groups(None, true).unwrap();
        let fed = rows.column("rows_fed").ok().map(|c| {
            c.cast(&DataType::Int64)
                .unwrap()
                .i64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<_>>()
        });
        (rows.height(), fed, count(&bank, "close_flags_ignored"))
    };
    let one = [1.0, 1.0, 1.0];
    assert_eq!(closed([None, Some(false), None], one).0, 0);
    assert_eq!(
        closed([None, Some(true), None], one),
        (1, Some(vec![2]), Some(0))
    );
    let zero = closed([None, Some(true), None], [1.0, 0.0, 1.0]);
    assert_eq!((zero.0, zero.2), (0, Some(1)));
}

/// A flag column that is not a Boolean is refused by name.
#[test]
fn a_flag_column_must_be_a_boolean() {
    let df = tiny([None, Some(true), None], [1.0, 1.0, 1.0])
        .lazy()
        .with_column(col("f").cast(DataType::Int32))
        .collect()
        .unwrap();
    let mut bank = Bank::new(vec![flag_spec()]).unwrap();
    let e = bank.fit_predict(&df).unwrap_err().to_string();
    assert!(e.contains("group_close_on") && e.contains("Boolean"), "{e}");
}

/// Beside `"idle"`, a resume drops a flag-closed group's rows at the newest
/// clock (they were learned), and without `"idle"` it is refused.
#[test]
fn skip_learned_reads_the_flagged_groups_at_the_newest_clock() {
    let df = df!(
        "t" => [0.0, 1.0, 2.0, 2.0, 2.0, 3.0],
        "g" => ["a", "b", "a", "b", "b", "a"],
        "x0" => [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "x1" => [0.3, 0.2, 0.1, 0.0, 0.1, 0.2],
        "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "w" => [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "f" => [false, false, true, false, false, false],
    )
    .unwrap();
    // Saved after row 3: "a" closed by its flag at t = 2, "b" at t = 2.
    let cut = 4;
    let mut first = Bank::new(vec![both_spec(100.0)]).unwrap();
    first.fit_predict(&df.slice(0, cut)).unwrap();
    let mut bank = Bank::load_bytes(&first.save_bytes().unwrap(), None).unwrap();
    let keep = bank.learned(false).unwrap().unlearned(&df).unwrap();
    let kept: Vec<bool> = keep.iter().map(|k| k == Some(true)).collect();
    // Rows 2 ("a", flagged) and 3 ("b") at the newest clock were learned;
    // row 4 ("b" at 2) is tied with "b"'s last clock and counts as learned,
    // as everywhere; row 5 is new.
    assert_eq!(kept, [false, false, false, false, false, true]);
    let rest = df
        .filter(&BooleanChunked::from_slice("k".into(), &kept))
        .unwrap();
    let resumed = run(&mut bank, &rest, &[]);
    let mut whole = Bank::new(vec![both_spec(100.0)]).unwrap();
    let all = run(&mut whole, &df, &[]);
    assert!(same(&resumed, &all.slice(5, 1)));

    let mut plain = Bank::new(vec![flag_spec()]).unwrap();
    plain.fit_predict(&df).unwrap();
    let e = plain.learned(true).unwrap_err();
    assert!(e.contains("\"idle\""), "{e}");
}

#[test]
fn the_flag_rule_is_refused_where_it_cannot_hold() {
    for (close, says) in [
        (r#", "group_close": ["flag"]"#, "group_close_on"),
        (r#", "group_close_on": "f""#, "group_close_on"),
        (
            r#", "group_close": ["monotone", "flag"], "group_close_on": "f""#,
            "monotone",
        ),
        (
            r#", "group_close": ["flag"], "group_close_on": "f", "embargo": 1.0"#,
            "embargo",
        ),
    ] {
        let e = Bank::new(vec![spec(close)]).err().expect(close).to_string();
        assert!(e.contains(says), "{close}: {e}");
    }
}

#[test]
fn a_list_is_written_in_one_order() {
    let s = both_spec(5.0);
    let written = serde_json::to_value(Bank::new(vec![s]).unwrap().specs()[0].clone()).unwrap();
    assert_eq!(written["group_close"], serde_json::json!(["idle", "flag"]));
    assert_eq!(written["group_close_on"], "f");
}
