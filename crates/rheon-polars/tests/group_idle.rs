//! `group_close = ["idle"]` with `group_idle` (PLAN 707): a group closes at
//! the first row of weight above 0 of its spec more than `group_idle` past
//! the group's last such row. The oracle is `drop_groups` called just
//! before each closing row, on a bank without the rule: the outputs agree
//! to the bit. Each threshold is tested on both sides.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, GroupKey, Spec};

/// A grouped ridge, `close` and `extra` spliced in as JSON.
fn spec(close: &str, extra: &str) -> Spec {
    spec_with(r#""ridge": 1e-3"#, close, extra)
}

/// [`spec`] with the model's own settings `model`.
fn spec_with(model: &str, close: &str, extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{
            "name": "m",
            "model": {{"type": "ewridge", {model}, "max_rows_between_solves": 1}},
            "targets": ["y"],
            "features": ["x0", "x1"],
            "clock": "t",
            "half_life": 20.0,
            "gap_cap": 1000.0,
            "weight": "w",
            "coef_every": 0,
            "group": "g"
            {close}
            {extra}
        }}"#
    ))
    .unwrap()
}

fn idle_spec(idle: f64) -> Spec {
    spec(
        &format!(r#", "group_close": ["idle"], "group_idle": {idle}"#),
        "",
    )
}

/// A seeded stream over `groups` groups in clock order across groups, ties
/// included, some gaps long enough to close a group, and rows of weight 0
/// among them.
fn stream(n: usize, groups: u64, seed: u64) -> DataFrame {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s >> 11
    };
    let (mut t, mut ts, mut gs, mut x0, mut x1, mut y, mut w) = (
        0.0f64,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for _ in 0..n {
        // Mostly a step of 0 or 1, now and then a long one.
        t += match next() % 20 {
            0..=5 => 0.0,
            6..=17 => 1.0,
            18 => 7.0,
            _ => 15.0,
        };
        let g = next() % groups;
        let a = (next() % 1000) as f64 / 500.0 - 1.0;
        let b = (next() % 1000) as f64 / 500.0 - 1.0;
        ts.push(t);
        gs.push(format!("g{g}"));
        x0.push(a);
        x1.push(b);
        y.push(0.5 * a - 1.5 * b + g as f64 + (next() % 100) as f64 / 1000.0);
        w.push(if next() % 9 == 0 { 0.0 } else { 1.0 });
    }
    df!("t" => ts, "g" => gs, "x0" => x0, "x1" => x1, "y" => y, "w" => w).unwrap()
}

/// The rows each group closes at under the rule, as the rule says it, row
/// by row over every group: `(row, group)`.
fn closes(df: &DataFrame, idle: f64) -> Vec<(usize, String)> {
    let t = df.column("t").unwrap().f64().unwrap();
    let g = df.column("g").unwrap().str().unwrap();
    let w = df.column("w").unwrap().f64().unwrap();
    let mut last: std::collections::BTreeMap<String, f64> = Default::default();
    let mut out = Vec::new();
    for r in 0..df.height() {
        if w.get(r) == Some(0.0) {
            continue;
        }
        let now = t.get(r).unwrap();
        let gone: Vec<String> = last
            .iter()
            .filter(|(_, l)| now - **l > idle)
            .map(|(k, _)| k.clone())
            .collect();
        for k in gone {
            last.remove(&k);
            out.push((r, k));
        }
        last.insert(g.get(r).unwrap().to_string(), now);
    }
    out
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

/// The output's fields, `coef` among them: on every row (`coef_every =
/// 0`), so no field rides on a chunk's end.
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

fn key(g: &str) -> GroupKey {
    GroupKey(Some(g.into()))
}

/// The oracle: a bank without the rule, each closing group dropped just
/// before its closing row.
fn oracle(df: &DataFrame, idle: f64) -> DataFrame {
    oracle_of(spec("", ""), df, idle)
}

/// [`oracle`] on a bank of `base`, a spec without `"idle"`.
fn oracle_of(base: Spec, df: &DataFrame, idle: f64) -> DataFrame {
    let mut bank = Bank::new(vec![base]).unwrap();
    let closing = closes(df, idle);
    assert!(closing.len() > 5, "the stream should close groups");
    let mut outs = Vec::new();
    let mut at = 0;
    let mut i = 0;
    while i < closing.len() {
        let r = closing[i].0;
        if r > at {
            let chunk = df.slice(at as i64, r - at);
            outs.push(DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap());
            at = r;
        }
        let mut gone = Vec::new();
        while i < closing.len() && closing[i].0 == r {
            gone.push(key(&closing[i].1));
            i += 1;
        }
        bank.drop_groups(&gone, None).unwrap();
    }
    let chunk = df.slice(at as i64, df.height() - at);
    outs.push(DataFrame::new(chunk.height(), bank.fit_predict(&chunk).unwrap()).unwrap());
    stack(outs)
}

#[test]
fn an_idle_close_is_drop_groups_just_before_the_closing_row() {
    let df = stream(600, 6, 7);
    let idle = 10.0;
    let mut bank = Bank::new(vec![idle_spec(idle)]).unwrap();
    let got = run(&mut bank, &df, &[]);
    assert!(same(&got, &oracle(&df, idle)));
    // Every close has its row in the queue, at its closing row.
    let closed = bank.closed_groups(None, false).unwrap();
    assert_eq!(closed.height(), closes(&df, idle).len());
    let summary = bank.summary(0, None).unwrap();
    let counted = summary.column("groups_closed_idle").unwrap().i64().unwrap();
    assert!(
        counted
            .iter()
            .all(|c| c == Some(closes(&df, idle).len() as i64))
    );
}

#[test]
fn an_idle_close_is_the_same_at_any_chunking() {
    let df = stream(400, 5, 11);
    let idle = 6.0;
    let mut one = Bank::new(vec![idle_spec(idle)]).unwrap();
    let whole = run(&mut one, &df, &[]);
    let whole_closed = one.closed_groups(None, true).unwrap();
    for step in [1usize, 2, 3, 7, 64] {
        let cuts: Vec<usize> = (step..df.height()).step_by(step).collect();
        let mut bank = Bank::new(vec![idle_spec(idle)]).unwrap();
        let got = run(&mut bank, &df, &cuts);
        assert!(same(&got, &whole), "step {step}");
        let closed = bank.closed_groups(None, true).unwrap();
        assert!(closed.equals_missing(&whole_closed), "step {step}");
        assert_eq!(bank.save_bytes(), one.save_bytes(), "step {step}");
    }
}

/// A row exactly `group_idle` past a group's last row does not close it;
/// one just past it does, on an integer clock where the difference is exact.
#[test]
fn a_group_closes_only_past_group_idle() {
    let at = |t1: i64| {
        let df = df!(
            "t" => [0i64, 0, t1],
            "g" => ["a", "b", "b"],
            "x0" => [0.1, 0.2, 0.3],
            "x1" => [0.3, 0.2, 0.1],
            "y" => [1.0, 2.0, 3.0],
            "w" => [1.0, 1.0, 1.0],
        )
        .unwrap();
        let mut bank = Bank::new(vec![idle_spec(10.0)]).unwrap();
        bank.fit_predict(&df).unwrap();
        bank.closed_groups(None, true).unwrap()
    };
    // At exactly 10 nothing closes; at 11 both "a" and "b" (its own row).
    assert_eq!(at(10).height(), 0);
    let closed = at(11);
    assert_eq!(closed.height(), 2);
}

/// On a temporal clock the difference is read in exact nanoseconds.
#[test]
fn a_temporal_clock_closes_in_exact_nanoseconds() {
    let at = |ns: i64| {
        let t = Series::new("t".into(), [0i64, ns])
            .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
            .unwrap();
        let mut df = df!(
            "g" => ["a", "b"],
            "x0" => [0.1, 0.2],
            "x1" => [0.3, 0.2],
            "y" => [1.0, 2.0],
            "w" => [1.0, 1.0],
        )
        .unwrap();
        df.with_column(t.into()).unwrap();
        let s = spec(r#", "group_close": ["idle"], "group_idle": "1s""#, "");
        let mut s = s;
        s.gap_cap = Some(serde_json::from_str(r#""1h""#).unwrap());
        s.half_life = serde_json::from_str(r#""20s""#).unwrap();
        let mut bank = Bank::new(vec![s]).unwrap();
        bank.fit_predict(&df).unwrap();
        bank.closed_groups(None, true).unwrap().height()
    };
    assert_eq!(at(1_000_000_000), 0);
    assert_eq!(at(1_000_000_001), 1);
}

/// A row of weight 0 closes nothing, keeps no group alive and is not held
/// to the order.
#[test]
fn a_row_of_weight_zero_moves_no_clock() {
    let df = df!(
        "t" => [0.0, 50.0, 1.0, 5.0],
        "g" => ["a", "b", "a", "a"],
        "x0" => [0.1, 0.2, 0.3, 0.4],
        "x1" => [0.3, 0.2, 0.1, 0.0],
        "y" => [1.0, 2.0, 3.0, 4.0],
        "w" => [1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();
    let mut bank = Bank::new(vec![idle_spec(3.0)]).unwrap();
    // Row 1 is 50 past "a" but weighs 0; row 2 is behind it and weighs 0;
    // row 3 is 5 past "a"'s last row of weight above 0, and closes it.
    bank.fit_predict(&df).unwrap();
    let closed = bank.closed_groups(None, true).unwrap();
    assert_eq!(closed.height(), 1);
}

/// A row of weight above 0 behind the newest clock the spec has read, in
/// another group, is refused by row with the bank left as it was.
#[test]
fn a_row_behind_the_newest_clock_is_refused_by_row() {
    let first = df!(
        "t" => [0.0, 5.0],
        "g" => ["a", "b"],
        "x0" => [0.1, 0.2],
        "x1" => [0.3, 0.2],
        "y" => [1.0, 2.0],
        "w" => [1.0, 1.0],
    )
    .unwrap();
    let mut bank = Bank::new(vec![idle_spec(100.0)]).unwrap();
    bank.fit_predict(&first).unwrap();
    let before = bank.save_bytes().unwrap();
    let late = df!(
        "t" => [6.0, 4.0],
        "g" => ["c", "a"],
        "x0" => [0.1, 0.2],
        "x1" => [0.3, 0.2],
        "y" => [1.0, 2.0],
        "w" => [1.0, 1.0],
    )
    .unwrap();
    let e = bank.fit_predict(&late).unwrap_err().to_string();
    assert!(e.contains("row 1 (counting from 0)"), "{e}");
    assert!(e.contains("behind the newest clock"), "{e}");
    assert_eq!(bank.save_bytes().unwrap(), before);
}

#[test]
fn a_saved_bank_goes_on_as_the_one_that_was_not_saved() {
    let df = stream(500, 5, 3);
    let idle = 8.0;
    let mut whole = Bank::new(vec![idle_spec(idle)]).unwrap();
    let all = run(&mut whole, &df, &[]);
    for cut in [1usize, 137, 250, 420] {
        let cut = clean_cut(&df, cut);
        let mut first = Bank::new(vec![idle_spec(idle)]).unwrap();
        run(&mut first, &df.slice(0, cut), &[]);
        let mut loaded = Bank::load_bytes(&first.save_bytes().unwrap(), None).unwrap();
        // The resumed input is the whole stream: what was learned is
        // skipped, the closed groups' rows included.
        let keep = loaded.learned(false).unwrap().unlearned(&df).unwrap();
        let rest = df.filter(&keep).unwrap();
        assert!(
            rest.equals_missing(&df.slice(cut as i64, df.height() - cut)),
            "cut {cut}"
        );
        let got = run(&mut loaded, &rest, &[]);
        let want = all.slice(cut as i64, rest.height());
        assert!(same(&got, &want), "cut {cut}");
        assert_eq!(loaded.save_bytes(), whole.save_bytes(), "cut {cut}");
    }
}

/// The first place at or after `cut` between two clocks, with no row of
/// weight 0 at the clock before it: there a resumed input's learned rows
/// are exactly the rows before it (a row of weight 0 at the last clock is
/// replayed, as it learns nothing).
fn clean_cut(df: &DataFrame, mut cut: usize) -> usize {
    let t = df.column("t").unwrap().f64().unwrap();
    let w = df.column("w").unwrap().f64().unwrap();
    loop {
        let last = t.get(cut - 1).unwrap();
        let between = t.get(cut).unwrap() > last;
        let zero_at_last = (0..cut).any(|i| t.get(i) == Some(last) && w.get(i) == Some(0.0));
        if between && !zero_at_last {
            return cut;
        }
        cut += 1;
    }
}

#[test]
fn the_state_holds_no_closed_group() {
    let df = stream(2000, 40, 5);
    let mut bank = Bank::new(vec![idle_spec(5.0)]).unwrap();
    run(&mut bank, &df, &[]);
    let held = bank.group_counts()[0];
    let mut never = Bank::new(vec![spec("", "")]).unwrap();
    run(&mut never, &df, &[]);
    assert!(held < never.group_counts()[0], "{held}");
}

#[test]
fn group_idle_is_refused_where_it_cannot_hold() {
    let refused = |close: &str, extra: &str, says: &str| {
        let s = spec(close, extra);
        let e = Bank::new(vec![s]).err().unwrap_or_default();
        assert!(e.contains(says), "{close} {extra}: {e}");
    };
    refused(r#", "group_close": ["idle"]"#, "", "group_idle");
    refused(r#", "group_idle": 5.0"#, "", "group_idle");
    refused(
        r#", "group_close": ["idle"], "group_idle": 0.0"#,
        "",
        "group_idle",
    );
    refused(
        r#", "group_close": ["idle"], "group_idle": 5.0"#,
        r#", "embargo": 1.0"#,
        "embargo",
    );
    refused(
        r#", "group_close": ["idle"], "group_idle": 5.0"#,
        r#", "restart_after_step_back": 1.0"#,
        "restart_after_step_back",
    );
    refused(
        r#", "group_close": ["idle"], "group_idle": 5.0"#,
        r#", "on_step_back": "skip""#,
        "on_step_back",
    );
    refused(
        r#", "group_close": ["monotone", "idle"], "group_idle": 5.0"#,
        "",
        "monotone",
    );
    refused(
        r#", "group_close": ["idle", "idle"], "group_idle": 5.0"#,
        "",
        "idle",
    );
}

/// One word is written as the word, a list in one order whatever the
/// order given, so no existing spec's bytes move.
#[test]
fn group_close_is_written_in_one_form() {
    let one: Spec = spec(r#", "group_close": "monotone""#, "");
    let json = serde_json::to_string(&one).unwrap();
    assert!(json.contains(r#""group_close":"monotone""#), "{json}");
    let mut two = spec(
        r#", "group_close": ["idle", "session"], "group_idle": 5.0, "session": "s""#,
        "",
    );
    two.fill_defaults();
    let json = serde_json::to_string(&two).unwrap();
    assert!(
        json.contains(r#""group_close":["session","idle"]"#),
        "{json}"
    );
}

/// A window's ring, replayed before any group learns, starts afresh at an
/// idle close as the run does.
#[test]
fn a_windowed_spec_closes_as_drop_groups_does() {
    let df = stream(600, 6, 13);
    let idle = 9.0;
    let window = r#""ridge": 1e-3, "window_size": 12.0"#;
    let idle_close = format!(r#", "group_close": ["idle"], "group_idle": {idle}"#);
    assert!(spec_with(window, "", "").model.keeps_window_ring());
    let mut bank = Bank::new(vec![spec_with(window, &idle_close, "")]).unwrap();
    let got = run(&mut bank, &df, &[]);
    assert!(same(&got, &oracle_of(spec_with(window, "", ""), &df, idle)));
    let cuts: Vec<usize> = (3..df.height()).step_by(3).collect();
    let mut chunked = Bank::new(vec![spec_with(window, &idle_close, "")]).unwrap();
    assert!(same(&run(&mut chunked, &df, &cuts), &got));
}

/// Beside `"session"`: a session change closes a span as it does alone,
/// and an idle close starts the group afresh, its next row no session
/// change.
#[test]
fn session_and_idle_close_together() {
    let mut df = stream(600, 5, 17);
    let t = df.column("t").unwrap().f64().unwrap().clone();
    let s: Vec<String> = t
        .iter()
        .map(|v| format!("s{}", (v.unwrap() / 25.0).floor()))
        .collect();
    df.with_column(Column::new("s".into(), s)).unwrap();
    let idle = 10.0;
    let both = || {
        spec(
            &format!(r#", "group_close": ["session", "idle"], "group_idle": {idle}"#),
            r#", "session": "s""#,
        )
    };
    let mut bank = Bank::new(vec![both()]).unwrap();
    let got = run(&mut bank, &df, &[]);
    let session = spec(r#", "group_close": "session""#, r#", "session": "s""#);
    assert!(same(&got, &oracle_of(session, &df, idle)));
    let closed = bank.closed_groups(None, true).unwrap();
    for step in [1usize, 4, 29] {
        let cuts: Vec<usize> = (step..df.height()).step_by(step).collect();
        let mut chunked = Bank::new(vec![both()]).unwrap();
        assert!(same(&run(&mut chunked, &df, &cuts), &got), "step {step}");
        let again = chunked.closed_groups(None, true).unwrap();
        assert!(again.equals_missing(&closed), "step {step}");
    }
}

/// Under a `refit_budget` that binds, which groups refit is decided at
/// each span's first row in row order, a close giving its reservation
/// back at its row: the same at any chunking.
#[test]
fn a_binding_refit_budget_is_the_same_at_any_chunking() {
    let make = |budget: f64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m",
                "model": {{"type": "huber", "huber_refit_rows": 40, "refit_budget": {budget}}},
                "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0,
                "gap_cap": 1000.0, "weight": "w", "coef_every": 0, "group": "g",
                "group_close": ["idle"], "group_idle": 6.0}}"#
        ))
        .unwrap()
    };
    let need = rheon_polars::Stream::new_for(&make(1.0), 0)
        .unwrap()
        .refit_reservation() as f64;
    assert!(need > 0.0);
    // Room for two groups' reservations at once, of the six.
    let budget = 2.5 * need / (1024.0 * 1024.0);
    let df = stream(700, 6, 19);
    let mut one = Bank::new(vec![make(budget)]).unwrap();
    let whole = run(&mut one, &df, &[]);
    let given_up = |bank: &Bank| {
        let s = bank.summary(0, None).unwrap();
        s.column("refit_given_up")
            .unwrap()
            .i64()
            .unwrap()
            .sum()
            .unwrap_or(0)
    };
    let notices = one.take_notices();
    assert!(
        notices.iter().any(|n| n.contains("refit_budget")),
        "the budget should bind: {notices:?}"
    );
    for step in [1usize, 5, 33] {
        let cuts: Vec<usize> = (step..df.height()).step_by(step).collect();
        let mut bank = Bank::new(vec![make(budget)]).unwrap();
        assert!(same(&run(&mut bank, &df, &cuts), &whole), "step {step}");
        assert_eq!(given_up(&bank), given_up(&one), "step {step}");
        assert_eq!(bank.save_bytes(), one.save_bytes(), "step {step}");
    }
}
