//! Under an `embargo`, the clock of the rows held, across every event that
//! starts a model over: a session change under `session_gap = "reset"`, a
//! drift detection under `drift_action = "reset"`, both, and a row of weight
//! 0 that begins a session, which is scored by a fresh model and starts
//! nothing over.
//!
//! The oracle recounts from the raw rows, with none of the bank's counters.
//! A model's rows are those after its last restart. The clock behind
//! `settled_frac` is the sum of their steps, held or learned, each at most
//! `gap_cap`, the first of them stepping from nothing; the step a row is
//! scored over is what a bank without an embargo, a session or a detector,
//! fed only the rows learned by then, reads when asked to `predict` it. A
//! row of weight 0 is in neither count. The clocks are whole numbers, so the
//! sums are exact.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

const DELAY: f64 = 6.0;
const CAP: f64 = 8.0;
const HALF_LIFE: f64 = 20.0;

/// A seeded generator in `[0, 1)`.
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The raw rows: a null weight is a row skipped, which its clock counts.
#[derive(Clone, Default)]
struct Rows {
    t: Vec<f64>,
    s: Vec<i64>,
    w: Vec<Option<f64>>,
    y: Vec<f64>,
}

impl Rows {
    fn frame(&self) -> DataFrame {
        df!("t" => &self.t, "s" => &self.s, "w" => &self.w, "y" => &self.y).unwrap()
    }

    fn accepted(&self, i: usize) -> bool {
        self.w[i].is_some_and(|w| w > 0.0)
    }

    /// Steps of 0 to 4 and some past the cap, sessions of about 30 rows, one
    /// row in eight of weight 0 and one in twelve skipped, a session's first
    /// rows among both, and a level that jumps so that the detector fires.
    fn drawn(seed: u64, n: usize) -> Self {
        let mut r = lcg(seed);
        let mut rows = Rows::default();
        let (mut t, mut s, mut level) = (0.0, 0, 0.0);
        for _ in 0..n {
            t += if r() < 0.06 {
                11.0
            } else {
                (r() * 5.0).floor()
            };
            let fresh = r() < 1.0 / 30.0;
            s += i64::from(fresh);
            if r() < 0.05 {
                level += 30.0;
            }
            let odd = if fresh { 0.5 } else { 0.2 };
            let u = r();
            rows.t.push(t);
            rows.s.push(s);
            rows.w.push(if u < odd * 0.6 {
                Some(0.0)
            } else if u < odd {
                None
            } else {
                Some(1.0)
            });
            rows.y.push(level + 0.3 * t + r());
        }
        rows
    }
}

fn spec(half_lives: &str, rest: &str) -> Spec {
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "holt"}}, "targets": ["y"], "features": [],
            "clock": "t", "weight": "w", "gap_cap": {CAP}, "min_weight": 0.0,
            "half_life": {half_lives}{rest}}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn held(half_lives: &str) -> Spec {
    spec(
        half_lives,
        &format!(
            r#", "embargo": {DELAY}, "session": "s", "session_gap": "reset",
               "emit_drift": true, "drift_action": "reset", "drift_threshold": 6.0"#
        ),
    )
}

fn unnested(row: &DataFrame, cols: Vec<Column>) -> DataFrame {
    DataFrame::new(row.height(), cols)
        .unwrap()
        .unnest(["m"], None)
        .unwrap()
}

fn fit_predict(bank: &mut Bank, df: &DataFrame) -> DataFrame {
    let cols = bank.fit_predict(df).unwrap();
    unnested(df, cols)
}

fn number(df: &DataFrame, name: &str, i: usize) -> Option<f64> {
    let v = df.column(name).unwrap().f64().unwrap().get(i);
    v.filter(|v| !v.is_nan())
}

/// The rows of a model restarted before row `from`, up to and without `end`:
/// each accepted row, and the clock from the first row to it, its steps
/// capped and a skipped row's folded into the next accepted one's.
fn clocks(rows: &Rows, from: usize, end: usize) -> Vec<(usize, f64)> {
    let counted: Vec<usize> = (from..end).filter(|&i| rows.w[i] != Some(0.0)).collect();
    let mut last = counted.first().map_or(0.0, |&i| rows.t[i]);
    let mut clock = 0.0;
    let mut out = Vec::new();
    for i in counted.into_iter().filter(|&i| rows.accepted(i)) {
        clock += (rows.t[i] - last).min(CAP);
        last = rows.t[i];
        out.push((i, clock));
    }
    out
}

/// What the recount met, so that a stream with no such row fails a test.
#[derive(Default, Debug)]
struct Met {
    fired: usize,
    fresh_zero_over_held: usize,
    zero_over_held: usize,
    restarted_over_held: usize,
    scored: usize,
}

impl Met {
    fn add(&mut self, o: Met) {
        self.fired += o.fired;
        self.fresh_zero_over_held += o.fresh_zero_over_held;
        self.zero_over_held += o.zero_over_held;
        self.restarted_over_held += o.restarted_over_held;
        self.scored += o.scored;
    }
}

/// Every row of `out`, a run of [`held`] at one half-life, against the
/// recount: `settled_frac`, `weight_sum` and the prediction.
fn recounted(rows: &Rows, out: &DataFrame, at: &str, half_life: f64) -> Met {
    let df = rows.frame();
    let plain = spec(&format!("{half_life}"), "");
    let (settled, weight) = (format!("settled_frac{at}"), format!("weight_sum{at}"));
    let pred = format!("pred_y{at}");
    let mut met = Met::default();
    // The model's first row, whether a drift restarted it, the session of
    // the last row that counted, and the rows released so far.
    let (mut from, mut drifted, mut session) = (0, false, None);
    let mut released = 0;
    let mut bank: Option<(usize, usize, Bank)> = None;
    for i in 0..rows.t.len() {
        let begins = session.is_some_and(|s| s != rows.s[i]);
        if rows.w[i] != Some(0.0) {
            if begins {
                (from, drifted, released) = (i, false, i);
            }
            session = Some(rows.s[i]);
        }
        if rows.w[i].is_none() {
            continue;
        }
        // The rows known by now: only an accepted row's clock releases any.
        let known = if rows.accepted(i) {
            (from..i)
                .rev()
                .find(|&j| rows.accepted(j) && rows.t[i] - rows.t[j] >= DELAY)
                .map_or(released, |j| j + 1)
                .max(released)
        } else {
            released
        };
        let weigh = |from: usize| {
            let learned = clocks(rows, from, known.max(from));
            let last = learned.last().map_or(0.0, |l| l.1);
            learned
                .iter()
                .map(|(_, c)| 0.5f64.powf((last - c) / half_life))
                .sum::<f64>()
        };
        let shown = number(out, &weight, i).unwrap();
        // A detection restarts the model after one of the rows released
        // here: the one whose rows after it weigh what the row reports.
        if fired(out, i) {
            let after: Vec<usize> = (released..known)
                .filter(|&j| rows.accepted(j))
                .map(|j| j + 1)
                .filter(|&f| (weigh(f) - shown).abs() < 1e-9)
                .collect();
            assert_eq!(after.len(), 1, "row {i}: {after:?}");
            (from, drifted) = (after[0], true);
            met.fired += 1;
        }
        released = known;
        let fresh = rows.w[i] == Some(0.0) && begins;
        let waiting = clocks(rows, from, i);
        let holds = waiting.iter().any(|&(j, _)| j >= released);
        met.fresh_zero_over_held += usize::from(fresh && holds);
        met.zero_over_held += usize::from(rows.w[i] == Some(0.0) && !fresh && holds);
        let clock = if fresh {
            0.0
        } else {
            waiting.last().map_or(0.0, |l| l.1)
        };
        let want = 1.0 - 0.5f64.powf(clock / half_life);
        let got = number(out, &settled, i).unwrap();
        assert!(
            (got - want).abs() < 1e-12,
            "row {i}{at}: settled_frac {got}, recounted {want}"
        );
        let want = if fresh { 0.0 } else { weigh(from) };
        assert!(
            (shown - want).abs() < 1e-9,
            "row {i}{at}: weight {shown}, {want}"
        );
        // The prediction, against a bank fed the rows learned and no other.
        let learned = !fresh && !clocks(rows, from, released.max(from)).is_empty();
        met.restarted_over_held += usize::from(drifted && holds && !learned);
        let want = learned.then(|| {
            if bank.as_ref().is_none_or(|b| b.0 != from) {
                bank = Some((from, from, Bank::new(vec![plain.clone()]).unwrap()));
            }
            let (_, fed, plain) = bank.as_mut().unwrap();
            if released > *fed {
                plain
                    .fit_predict(&df.slice(*fed as i64, released - *fed))
                    .unwrap();
                *fed = released;
            }
            let row = df.slice(i as i64, 1);
            number(&unnested(&row, plain.predict(&row).unwrap()), "pred_y", 0)
        });
        let (got, want) = (number(out, &pred, i), want.flatten());
        met.scored += usize::from(want.is_some());
        assert!(
            match (got, want) {
                (Some(g), Some(w)) => (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                (g, w) => g == w,
            },
            "row {i}{at}: pred {got:?}, the bank of the rows learned {want:?}"
        );
    }
    met
}

/// Whether any detector flagged output row `i`.
fn fired(out: &DataFrame, i: usize) -> bool {
    out.columns()
        .iter()
        .filter(|c| c.name().starts_with("drift_"))
        .any(|c| c.bool().unwrap().get(i) == Some(true))
}

/// Saved, loaded and fed one row at a time, every field of every row is the
/// one the whole stream in one chunk gives, `coef` and its kin apart, which
/// each chunk's last row carries; and a row of weight 0 reads what `predict`
/// gives the row.
fn one_row_a_chunk_is_one_chunk(spec: &Spec, df: &DataFrame, whole: &DataFrame) {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    for i in 0..df.height() {
        let row = df.slice(i as i64, 1);
        let weight = row.column("w").unwrap().f64().unwrap().get(0);
        let scored =
            (i > 0 && weight == Some(0.0)).then(|| unnested(&row, bank.predict(&row).unwrap()));
        let got = fit_predict(&mut bank, &row);
        for c in scored.iter().flat_map(DataFrame::columns) {
            let of = |p: &str| c.name().starts_with(p);
            if of("settled_frac") || of("pred") || of("weight_sum") || of("withheld") {
                let want = got.column(c.name()).unwrap();
                assert!(c.equals_missing(want), "row {i}: predict {c:?} {want:?}");
            }
        }
        for c in got.columns().iter().filter(|c| !c.name().contains("coef")) {
            let want = whole.column(c.name()).unwrap().slice(i as i64, 1);
            assert!(c.equals_missing(&want), "row {i}: {c:?} {want:?}");
        }
        bank = Bank::load_bytes(&bank.save_bytes().unwrap(), None).unwrap();
    }
}

/// The smallest stream with a row of weight 0 that begins a session while a
/// row is held whose own step is above 0: that step was taken out of a held
/// clock the fresh model does not have, so the row read a clock of -6 and a
/// `settled_frac` below 0. No detection is needed, only the setting.
#[test]
fn a_weight_zero_row_that_begins_a_session_is_a_fresh_banks_first_row() {
    let rows = |w: f64, s: i64| Rows {
        t: vec![0.0, 6.0, 8.0, 9.0],
        s: vec![0, 0, 0, s],
        w: vec![Some(1.0), Some(1.0), Some(1.0), Some(w)],
        y: vec![1.0, 2.0, 3.0, 4.0],
    };
    let settled = |r: &Rows, i: usize| {
        let df = r.frame();
        let out = fit_predict(&mut Bank::new(vec![held("20")]).unwrap(), &df);
        assert!(!fired(&out, 2) && !fired(&out, 3));
        number(&out, "settled_frac", i).unwrap()
    };
    let at = |clock: f64| 1.0 - 0.5f64.powf(clock / HALF_LIFE);
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-15, "{a} {b}");
    // A new session: a fresh model's first row, at either weight.
    assert_eq!(settled(&rows(0.0, 1), 3), 0.0);
    assert_eq!(settled(&rows(1.0, 1), 3), 0.0);
    // The same session: the held rows' clock, at either weight.
    near(settled(&rows(0.0, 0), 3), at(8.0));
    near(settled(&rows(1.0, 0), 3), at(8.0));
}

#[test]
fn the_held_clock_is_recounted_from_the_raw_rows() {
    let mut met = Met::default();
    for seed in 0..6 {
        let rows = Rows::drawn(seed, 400);
        let df = rows.frame();
        for (half_lives, slots) in [
            ("20", vec![("", 20.0)]),
            ("[20, 60]", vec![("@h20", 20.0), ("@h60", 60.0)]),
        ] {
            let spec = held(half_lives);
            let out = fit_predict(&mut Bank::new(vec![spec.clone()]).unwrap(), &df);
            for (at, half_life) in slots {
                met.add(recounted(&rows, &out, at, half_life));
            }
            if seed < 2 {
                one_row_a_chunk_is_one_chunk(&spec, &df, &out);
            }
        }
    }
    println!("{met:?}");
    let Met {
        fired,
        fresh_zero_over_held,
        zero_over_held,
        restarted_over_held,
        scored,
    } = met;
    assert!(fired > 20, "{fired}");
    assert!(fresh_zero_over_held > 20 && zero_over_held > 100);
    assert!(restarted_over_held > 20 && scored > 1000);
}

/// Three levels, each under the embargo: `g0`, its child `p` that a detection
/// restarts, and `p`'s children `c` and `d`. `p` hands them its fit, or
/// `g0`'s while it has learned nothing, once its settled fraction passes
/// that of `clock`. `d` has a group a row, so each of its rows is predicted
/// from what it is handed there, or not at all.
fn hierarchy(clock: f64, embargo: f64) -> Bank {
    let one = |name: &str, model: &str, rest: &str| {
        let text = format!(
            r#"{{"name": "{name}", "model": {{"type": "ewridge"{model}}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "gap_cap": 100.0, "min_weight": 0.0,
                "max_error_inflation": "inf", "fit_intercept": false, "embargo": {embargo},
                "half_life": {HALF_LIFE}{rest}}}"#
        );
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
    };
    let from = |parent: &str| format!(r#", "prior_from": "{parent}", "prior_weight": 5.0"#);
    let min_settled = 1.0 - 0.5f64.powf(clock / HALF_LIFE);
    Bank::new(vec![
        one("g0", "", ""),
        one(
            "p",
            &from("g0"),
            &format!(
                r#", "group": "g", "weight": "w", "emit_drift": true, "drift_action": "reset",
                   "drift_threshold": 8.0, "min_settled_frac": {min_settled}"#
            ),
        ),
        one("c", &from("p"), r#", "group": "h""#),
        one("d", &from("p"), r#", "group": "i""#),
    ])
    .unwrap()
}

/// The hierarchy's rows, whose slope flips and level moves at row 60, where a
/// new group of `c` starts too.
struct Levels {
    rows: Rows,
    x: Vec<f64>,
}

impl Levels {
    fn drawn(seed: u64, n: usize, skips: f64, step: impl Fn(f64) -> f64) -> Self {
        let mut r = lcg(seed);
        let (mut rows, mut x, mut t) = (Rows::default(), Vec::new(), 0.0);
        for i in 0..n {
            t += step(r());
            x.push(2.0 * r() - 1.0);
            rows.t.push(t);
            rows.w.push((i <= 55 || r() >= skips).then_some(1.0));
            let y = if i < 60 { 2.0 * x[i] } else { 8.0 - 2.0 * x[i] };
            rows.y.push(y + 0.1 * r());
        }
        Self { rows, x }
    }

    fn frame(&self) -> DataFrame {
        let n = self.x.len();
        let h: Vec<&str> = (0..n).map(|i| if i < 60 { "u" } else { "v" }).collect();
        let i: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        df!("t" => &self.rows.t, "x" => &self.x, "y" => &self.rows.y, "w" => &self.rows.w,
            "g" => vec!["a"; n], "h" => h, "i" => i)
        .unwrap()
    }

    fn run(&self, clock: f64, embargo: f64) -> DataFrame {
        let df = self.frame();
        let cols = hierarchy(clock, embargo).fit_predict(&df).unwrap();
        DataFrame::new(df.height(), cols).unwrap()
    }
}

fn of(out: &DataFrame, name: &str) -> DataFrame {
    let s = out.column(name).unwrap().struct_().unwrap().clone();
    s.unnest()
}

/// The clock behind a `settled_frac`.
fn clock_of(settled: f64) -> f64 {
    (-HALF_LIFE * (1.0 - settled).log2()).round()
}

fn preds(out: &DataFrame, name: &str) -> Vec<Option<f64>> {
    let f = of(out, name);
    (0..f.height()).map(|i| number(&f, "pred_y", i)).collect()
}

/// What a restarted parent hands its children is held to the parent's own
/// settled fraction, on a row learned, scored or skipped. The step from the
/// row that fired to the first row held after it was counted, so the parent
/// handed down a row or more early. The parent's clock at a row is its own
/// field's, whose count the recount above holds; at a row it skips, the one
/// it reads on a row of weight 0 in its place.
#[test]
fn a_restarted_parent_hands_down_from_its_own_settled_fraction() {
    const N: usize = 90;
    let (mut moved, mut fires, mut early) = (0, 0, 0);
    for (seed, skips) in (0..12).flat_map(|s| [(s, 0.0), (s, 0.3)]) {
        let rows = Levels::drawn(seed, N, skips, |u| 1.0 + (u * 5.0).floor());
        let run = |clock: usize| rows.run(clock as f64 + 0.5, 9.0);
        let first = run(0);
        let parent = of(&first, "p");
        fires += (0..N).filter(|&i| fired(&parent, i)).count();
        let at: Vec<f64> = (0..N)
            .map(|i| {
                number(&parent, "settled_frac", i).unwrap_or_else(|| {
                    let mut read = Levels {
                        rows: rows.rows.clone(),
                        x: rows.x.clone(),
                    };
                    read.rows.w[i] = Some(0.0);
                    number(&of(&read.run(0.5, 9.0), "p"), "settled_frac", i).unwrap()
                })
            })
            .map(clock_of)
            .collect();
        let mut last = preds(&first, "c");
        for clock in 1..30 {
            let out = run(clock);
            // Moved only where the parent was at that clock.
            let now = preds(&out, "c");
            if now != last {
                moved += 1;
                assert!(
                    at.contains(&(clock as f64)),
                    "seed {seed}, skips {skips}: moved at a clock of {clock}"
                );
            }
            last = now;
            for (i, p) in preds(&out, "d").iter().enumerate().skip(56) {
                let handed = at[i] > clock as f64;
                early += usize::from(!handed);
                assert_eq!(
                    p.is_some(),
                    handed,
                    "seed {seed}, skips {skips}, row {i}: the parent at {}, of {clock}",
                    at[i]
                );
            }
        }
    }
    assert!(
        fires >= 12 && moved > 50 && early > 500,
        "{fires} {moved} {early}"
    );
}

/// The row that releases the one that fired is then the only row held, and
/// after skipped rows a fresh bank steps to it from the first of them. The
/// parent hands down after that row at that clock, and no later one.
#[test]
fn a_restarted_parent_counts_the_step_from_the_first_row_skipped() {
    // Steps of 4 past an embargo of 3: each row releases the one before.
    let mut rows = Levels::drawn(3, 80, 0.0, |_| 4.0);
    let parent = |rows: &Levels| of(&rows.run(0.5, 3.0), "p");
    let out = parent(&rows);
    let f = (60..80).find(|&i| fired(&out, i)).unwrap() - 1;
    // Two rows skipped after the one that fires, and a tie with the third,
    // which releases nothing.
    rows.rows.w[f + 1] = None;
    rows.rows.w[f + 2] = None;
    rows.rows.t[f + 4] = rows.rows.t[f + 3];
    let out = parent(&rows);
    assert!(fired(&out, f + 3));
    assert_eq!(number(&out, "weight_sum", f + 4), Some(0.0));
    let clock = clock_of(number(&out, "settled_frac", f + 4).unwrap());
    assert_eq!(clock, rows.rows.t[f + 3] - rows.rows.t[f + 1]);
    let child = |clock: f64| preds(&rows.run(clock, 3.0), "c")[f + 4].unwrap();
    assert_eq!(child(0.5), child(clock - 0.5));
    assert_ne!(child(clock - 0.5), child(clock + 0.5));
    assert_eq!(child(clock + 0.5), child(clock + 4.5));
}
