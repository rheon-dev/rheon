//! `with_windows` under `group_close` (PLAN 718): `"idle"` closes a group at
//! the first row of weight above 0 whose clock is more than `group_idle`
//! past the group's last such row, `"flag"` after a row of weight above 0
//! its `group_close_on` column holds true at. The oracle is the same call
//! without the rule over the stream with each key's rows after each close
//! carrying another key, so nothing of the closed group reaches them: the
//! outputs agree to the bit, at any chunking and across a save. A closed
//! group's forward windows end at the close as at a gap past `gap_cap`,
//! where the oracle's old key leaves them open until its gap or the end:
//! the oracle holds them where the gap comes first (`gap_cap` at most
//! `group_idle`), and chunk invariance holds them everywhere. Each
//! threshold is tested on both sides.

use rheon_codec::WindowsFiles;
use std::collections::BTreeMap;

use polars::prelude::*;
use rheon_polars::{WindowsConfig, WindowsRun};
use serde_json::{Value, json};

/// Every kind of state a group keeps: a backward window, a forward one,
/// the row operators that carry across a cut (`increment`, `tick_sign`,
/// `run_length`), a profile (kept across a cut too) and an extremum.
fn formulas(forward: bool) -> Value {
    let mut f = vec![
        json!({"name": "mean", "tree": ["ewm_mean", ["col", "x"], {"half_life": 4.0, "window_size": 9.0}]}),
        json!({"name": "diff", "tree": ["increment", ["col", "x"]]}),
        json!({"name": "sign", "tree": ["tick_sign", ["col", "x"]]}),
        json!({"name": "run", "tree": ["run_length", ["col", "k"]]}),
        json!({"name": "phase", "tree": ["ewm_profile", ["col", "x"], {"period": 6.0, "bins": 3, "half_life": 5.0}]}),
        json!({"name": "high", "tree": ["rolling_max", ["col", "x"], {"window_size": 5.0}]}),
    ];
    if forward {
        f.push(json!({"name": "ahead", "tree": ["rewm_mean", ["col", "x"], {"half_life": 3.0, "window_size": 4.0}]}));
    }
    Value::Array(f)
}

/// The call: `close` spliced in, over clock `t` and group `g`, with the rows
/// of weight 0 that `w` holds.
fn config(gap: f64, close: Value, forward: bool) -> WindowsConfig {
    let mut c = json!({
        "formulas": formulas(forward),
        "clock": "t",
        "gap_cap": gap,
        "group": "g",
        "like": {"spec": "s", "accept": [], "weight": "w"},
    });
    for (k, v) in close.as_object().unwrap() {
        c[k] = v.clone();
    }
    serde_json::from_value(c).unwrap()
}

fn idle(gap: f64, span: f64) -> WindowsConfig {
    config(
        gap,
        json!({"group_close": ["idle"], "group_idle": span}),
        true,
    )
}

/// A seeded stream over `groups` groups in clock order across groups, ties
/// included, some gaps long enough to close a group, rows of weight 0
/// among them, and now and then a flag.
fn stream(n: usize, groups: u64, seed: u64) -> DataFrame {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s >> 11
    };
    let (mut t, mut ts, mut gs, mut xs, mut ks, mut ws, mut fs) =
        (0.0f64, vec![], vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        t += match next() % 20 {
            0..=5 => 0.0,
            6..=16 => 1.0,
            17 => 3.0,
            18 => 7.0,
            _ => 15.0,
        };
        let g = next() % groups;
        ts.push(t);
        gs.push(format!("g{g}"));
        xs.push((next() % 1000) as f64 / 100.0 + g as f64);
        ks.push((next() % 3) as f64);
        ws.push(if next() % 9 == 0 { 0.0 } else { 1.0 });
        fs.push(next() % 13 == 0);
    }
    df!("t" => ts, "g" => gs, "x" => xs, "k" => ks, "w" => ws, "f" => fs).unwrap()
}

/// The stream with each key's rows after each close carrying another key,
/// the closes as the rules say them, row by row over every group.
fn renamed(df: &DataFrame, span: Option<f64>, flag: bool) -> DataFrame {
    let t = df.column("t").unwrap().f64().unwrap();
    let g = df.column("g").unwrap().str().unwrap();
    let w = df.column("w").unwrap().f64().unwrap();
    let f = df.column("f").unwrap().bool().unwrap();
    let mut last: BTreeMap<String, f64> = BTreeMap::new();
    let mut epoch: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = Vec::with_capacity(df.height());
    for r in 0..df.height() {
        let key = g.get(r).unwrap().to_string();
        let counted = w.get(r) != Some(0.0);
        if counted && let Some(span) = span {
            let now = t.get(r).unwrap();
            let gone: Vec<String> = last
                .iter()
                .filter(|(_, l)| now - **l > span)
                .map(|(k, _)| k.clone())
                .collect();
            for k in gone {
                last.remove(&k);
                *epoch.entry(k).or_default() += 1;
            }
        }
        out.push(format!("{key}#{}", epoch.get(&key).copied().unwrap_or(0)));
        if counted {
            last.insert(key.clone(), t.get(r).unwrap());
            if flag && f.get(r) == Some(true) {
                last.remove(&key);
                *epoch.entry(key).or_default() += 1;
            }
        }
    }
    let mut d = df.clone();
    d.with_column(Column::new("g".into(), out)).unwrap();
    d
}

/// Each formula's values, as bits, null as `None`.
type Digest = Vec<Vec<Option<u64>>>;

fn digest(out: &DataFrame, names: &[&str]) -> Digest {
    names
        .iter()
        .map(|n| {
            let c = out.column(n).unwrap().cast(&DataType::Float64).unwrap();
            c.f64()
                .unwrap()
                .iter()
                .map(|v| v.map(f64::to_bits))
                .collect()
        })
        .collect()
}

/// The first place two digests differ, as `(column, row, got, want)`.
fn first_diff(got: &Digest, want: &Digest, names: &[&str]) -> Option<String> {
    for (c, (g, w)) in got.iter().zip(want).enumerate() {
        if g.len() != w.len() {
            return Some(format!("{}: {} rows, want {}", names[c], g.len(), w.len()));
        }
        for (r, (a, b)) in g.iter().zip(w).enumerate() {
            if a != b {
                let v = |x: &Option<u64>| x.map(f64::from_bits);
                return Some(format!("{} row {r}: {:?}, want {:?}", names[c], v(a), v(b)));
            }
        }
    }
    None
}

macro_rules! same {
    ($got:expr, $want:expr, $names:expr, $($ctx:tt)*) => {
        if let Some(d) = first_diff(&$got, &$want, $names) {
            panic!("{}: {}", format!($($ctx)*), d);
        }
    };
}

const NAMES: [&str; 6] = ["mean", "diff", "sign", "run", "phase", "high"];

/// `df` through a run of `cfg` in chunks cut at `cuts`, the run saved and
/// loaded at each cut where `reload`: the outputs, and the state at the end.
fn run(cfg: &WindowsConfig, df: &DataFrame, cuts: &[usize], reload: bool) -> (DataFrame, Vec<u8>) {
    let schema = df.schema().clone();
    let mut r = WindowsRun::new(cfg.clone(), &schema).unwrap();
    let mut outs: Vec<DataFrame> = vec![];
    let mut at = 0;
    for &c in cuts.iter().chain(std::iter::once(&df.height())) {
        if c <= at {
            continue;
        }
        outs.push(r.feed(&df.slice(at as i64, c - at), None).unwrap());
        at = c;
        if reload {
            let bytes = r.save_bytes().unwrap();
            r = WindowsRun::load_bytes(&bytes, cfg.clone(), &schema).unwrap();
        }
    }
    let state = r.save_bytes().unwrap();
    outs.push(r.finish().unwrap());
    let mut it = outs.into_iter();
    let mut acc = it.next().unwrap();
    for d in it {
        acc.vstack_mut(&d).unwrap();
    }
    (acc, state)
}

fn every(n: usize) -> Vec<usize> {
    (1..n).collect()
}

fn seeded_cuts(n: usize, seed: u64) -> Vec<usize> {
    let mut s = seed;
    let mut cuts = vec![];
    let mut at = 0;
    loop {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        at += 1 + (s >> 33) as usize % 37;
        if at >= n {
            return cuts;
        }
        cuts.push(at);
    }
}

#[test]
fn an_idle_close_is_a_fresh_key_at_any_chunking() {
    let df = stream(1500, 9, 7);
    for (gap, span) in [(1000.0, 6.0), (1000.0, 14.0), (4.0, 10.0), (10.0, 10.0)] {
        let cfg = idle(gap, span);
        let mut names = NAMES.to_vec();
        if gap <= span {
            names.push("ahead");
        }
        let (want, _) = run(
            &config(gap, json!({}), true),
            &renamed(&df, Some(span), false),
            &[],
            false,
        );
        let want = digest(&want, &names);
        let mut states = vec![];
        let mut whole = None;
        for (cuts, reload) in [
            (vec![], false),
            (every(df.height()), false),
            (resumable(&df, seeded_cuts(df.height(), 3)), true),
            (seeded_cuts(df.height(), 11), false),
        ] {
            let (got, state) = run(&cfg, &df, &cuts, reload);
            same!(
                digest(&got, &names),
                want,
                &names,
                "gap {gap}, idle {span}, reload {reload}, {} cuts",
                cuts.len()
            );
            let ahead = digest(&got, &["ahead"]);
            same!(
                ahead,
                *whole.get_or_insert_with(|| ahead.clone()),
                &["ahead"],
                "gap {gap}, idle {span}"
            );
            // A state saved after a load knows its input by the first row of
            // the input it was loaded on, so it is compared only unloaded.
            if !reload {
                states.push(state);
            }
        }
        // The state is the rows' alone, whatever the chunking.
        assert!(
            states.windows(2).all(|w| w[0] == w[1]),
            "gap {gap}, idle {span}"
        );
    }
}

/// The cuts of `cuts` a saved state resumes at: between two clock values,
/// not inside a run of tied ones.
fn resumable(df: &DataFrame, cuts: Vec<usize>) -> Vec<usize> {
    let t = df.column("t").unwrap().f64().unwrap();
    cuts.into_iter()
        .filter(|&c| t.get(c) != t.get(c - 1))
        .collect()
}

#[test]
fn a_flag_close_is_a_fresh_key_at_any_chunking() {
    let df = stream(1500, 9, 21);
    let cfg = config(
        1000.0,
        json!({"group_close": ["flag"], "group_close_on": "f"}),
        false,
    );
    let (want, _) = run(
        &config(1000.0, json!({}), false),
        &renamed(&df, None, true),
        &[],
        false,
    );
    let want = digest(&want, &NAMES);
    for (cuts, reload) in [
        (vec![], false),
        (every(df.height()), false),
        (resumable(&df, seeded_cuts(df.height(), 5)), true),
    ] {
        same!(
            digest(&run(&cfg, &df, &cuts, reload).0, &NAMES),
            want,
            &NAMES,
            "flag, {} cuts",
            cuts.len()
        );
    }
    // Both rules at once.
    let both = config(
        1000.0,
        json!({"group_close": ["idle", "flag"], "group_idle": 8.0, "group_close_on": "f"}),
        false,
    );
    let (want, _) = run(
        &config(8.0, json!({}), false),
        &renamed(&df, Some(8.0), true),
        &[],
        false,
    );
    let want = digest(&want, &NAMES);
    for cuts in [vec![], every(df.height()), seeded_cuts(df.height(), 9)] {
        same!(
            digest(&run(&both, &df, &cuts, false).0, &NAMES),
            want,
            &NAMES,
            "both, {} cuts",
            cuts.len()
        );
    }
}

/// A flagged group's forward windows end at the flagged row as at a gap
/// past `gap_cap`, so the output does not depend on the chunking either.
#[test]
fn a_flag_close_ends_forward_windows_at_any_chunking() {
    let df = stream(800, 5, 33);
    let cfg = config(
        1000.0,
        json!({"group_close": ["flag"], "group_close_on": "f"}),
        true,
    );
    let names = ["ahead"];
    let (whole, state) = run(&cfg, &df, &[], false);
    for (cuts, reload) in [
        (every(df.height()), false),
        (resumable(&df, seeded_cuts(df.height(), 2)), true),
    ] {
        let (got, s) = run(&cfg, &df, &cuts, reload);
        same!(
            digest(&got, &names),
            digest(&whole, &names),
            &names,
            "{} cuts",
            cuts.len()
        );
        if !reload {
            assert_eq!(s, state);
        }
    }
}

/// A two-key stream: `a` at 0, then `b` at 0 and at `at`, then `a` at `at`.
fn pair(at: f64) -> DataFrame {
    df!(
        "t" => [0.0, 0.0, at, at],
        "g" => ["a", "b", "b", "a"],
        "x" => [1.0, 5.0, 6.0, 3.0],
        "k" => [0.0, 0.0, 0.0, 0.0],
        "w" => [1.0, 1.0, 1.0, 1.0],
        "f" => [false, false, false, false],
    )
    .unwrap()
}

#[test]
fn a_group_closes_past_its_span_and_not_at_it() {
    let cfg = idle(1000.0, 5.0);
    let diff = |df: &DataFrame| {
        let (out, _) = run(&cfg, df, &[], false);
        out.column("diff").unwrap().f64().unwrap().get(3)
    };
    // `a`'s last row is exactly the span behind: not past it.
    assert_eq!(diff(&pair(5.0)), Some(2.0));
    // The next double above: past it, and `a` starts over.
    assert_eq!(diff(&pair(5.0f64.next_up())), None);
    // The same on an integer clock, exactly.
    let int = |at: i64| {
        let mut df = pair(0.0);
        df.with_column(Column::new("t".into(), [0i64, 0, at, at]))
            .unwrap();
        let cfg = config(
            1000.0,
            json!({"group_close": ["idle"], "group_idle": 5}),
            false,
        );
        let (out, _) = run(&cfg, &df, &[], false);
        out.column("diff").unwrap().f64().unwrap().get(3)
    };
    assert_eq!(int(5), Some(2.0));
    assert_eq!(int(6), None);
}

#[test]
fn a_temporal_span_is_read_in_exact_nanoseconds() {
    let at = |ns: i64| {
        let mut df = pair(0.0);
        let t = Int64Chunked::from_slice("t".into(), &[0, 0, ns, ns])
            .into_datetime(TimeUnit::Nanoseconds, None)
            .into_column();
        df.with_column(t).unwrap();
        let cfg: WindowsConfig = serde_json::from_value(json!({
            "formulas": [{"name": "diff", "tree": ["increment", ["col", "x"]]}],
            "clock": "t",
            "gap_cap": "1h",
            "group": "g",
            "group_close": ["idle"],
            "group_idle": "1s",
        }))
        .unwrap();
        let (out, _) = run(&cfg, &df, &[], false);
        out.column("diff").unwrap().f64().unwrap().get(3)
    };
    assert_eq!(at(1_000_000_000), Some(2.0));
    assert_eq!(at(1_000_000_001), None);
}

#[test]
fn a_row_of_weight_zero_closes_nothing_and_reads_a_closed_group_as_none() {
    // `a` at 0, `b` at 10 with weight 0 (no close), `a` at 10: not closed by
    // the row of weight 0, closed by its own row, which is past the span.
    let df = df!(
        "t" => [0.0, 10.0, 10.0, 10.0],
        "g" => ["a", "b", "a", "a"],
        "x" => [1.0, 5.0, 3.0, 4.0],
        "k" => [0.0, 0.0, 0.0, 0.0],
        "w" => [1.0, 0.0, 0.0, 1.0],
        "f" => [true, true, false, false],
    )
    .unwrap();
    let cfg = idle(1000.0, 5.0);
    let (out, _) = run(&cfg, &df, &[], false);
    let diff = out.column("diff").unwrap().f64().unwrap();
    // Row 2 is `a`'s row of weight 0 after the span with no row of weight
    // above 0 between: no close yet, and it reads `a` as it is.
    assert_eq!(diff.get(2), Some(2.0));
    // Row 3 closes `a` and starts it over.
    assert_eq!(diff.get(3), None);
    // A flag on a row of weight 0 closes nothing.
    let flag = config(
        1000.0,
        json!({"group_close": ["flag"], "group_close_on": "f"}),
        false,
    );
    let df = df!(
        "t" => [0.0, 1.0, 2.0],
        "g" => ["a", "a", "a"],
        "x" => [1.0, 5.0, 3.0],
        "k" => [0.0, 0.0, 0.0],
        "w" => [1.0, 0.0, 1.0],
        "f" => [false, true, false],
    )
    .unwrap();
    let (out, _) = run(&flag, &df, &[], false);
    assert_eq!(out.column("diff").unwrap().f64().unwrap().get(2), Some(2.0));
}

/// Each key once, in clock order: without the rule the state holds every
/// key; with it, the keys within the span.
#[test]
fn the_state_holds_no_closed_group() {
    let n = 2000;
    let df = df!(
        "t" => (0..n).map(|i| i as f64).collect::<Vec<_>>(),
        "g" => (0..n).map(|i| format!("key{i}")).collect::<Vec<_>>(),
        "x" => (0..n).map(|i| (i % 7) as f64).collect::<Vec<_>>(),
        "k" => vec![0.0; n],
        "w" => vec![1.0; n],
        "f" => vec![false; n],
    )
    .unwrap();
    let (_, open) = run(&config(1e9, json!({}), true), &df, &[], false);
    let (_, closed) = run(&idle(1e9, 3.0), &df, &every(n), false);
    assert!(
        closed.len() * 50 < open.len(),
        "{} bytes closed, {} open",
        closed.len(),
        open.len()
    );
    let schema = df.schema().clone();
    let mut r = WindowsRun::new(idle(1e9, 3.0), &schema).unwrap();
    r.feed(&df, None).unwrap();
    let after = r.total_bytes();
    let mut r = WindowsRun::new(idle(1e9, 3.0), &schema).unwrap();
    r.feed(&df.slice(0, 10), None).unwrap();
    // The same four keys live, of longer text.
    let early = r.total_bytes();
    assert!(
        after >= early && after - early <= 64,
        "{after} bytes, {early} at the start"
    );
}

#[test]
fn a_call_the_rules_cannot_keep_is_refused() {
    let df = stream(10, 2, 1);
    let schema = df.schema().clone();
    let refuse = |extra: Value, has: &str| {
        let mut c = serde_json::to_value(config(1000.0, json!({}), false)).unwrap();
        for (k, v) in extra.as_object().unwrap() {
            if v.is_null() {
                c.as_object_mut().unwrap().remove(k);
            } else {
                c[k] = v.clone();
            }
        }
        let cfg: WindowsConfig = serde_json::from_value(c).unwrap();
        let e = WindowsRun::new(cfg, &schema)
            .err()
            .expect("refused")
            .to_string();
        assert!(e.contains(has), "{e}");
    };
    refuse(json!({"group_close": ["idle"]}), "group_idle is not set");
    refuse(
        json!({"group_close": ["idle"], "group_idle": 0.0}),
        "positive, finite",
    );
    refuse(json!({"group_idle": 3.0}), "does not name \"idle\"");
    refuse(
        json!({"group_close": ["flag"]}),
        "group_close_on is not set",
    );
    refuse(json!({"group_close_on": "f"}), "does not name \"flag\"");
    refuse(
        json!({"group_close": ["flag"], "group_close_on": "x"}),
        "must be Boolean",
    );
    refuse(
        json!({"group_close": ["flag"], "group_close_on": "nope"}),
        "not in the input",
    );
    refuse(
        json!({"group_close": ["monotone"]}),
        "not a rule with_windows",
    );
    refuse(json!({"group_close": []}), "empty list");
    refuse(
        json!({"group_close": ["idle", "idle"], "group_idle": 3.0}),
        "twice",
    );
    refuse(
        json!({"group_close": ["flag"], "group_close_on": "f", "group": null}),
        "needs a group column",
    );
    refuse(
        json!({"group_close": ["idle"], "group_idle": 3.0, "restart_after_step_back": 5.0}),
        "restart_after_step_back",
    );
    refuse(
        json!({"group_close": ["flag"], "group_close_on": "f", "on_step_back": "skip"}),
        "on_step_back=\"skip\"",
    );
    refuse(
        json!({"group_close": ["idle"], "group_idle": 3.0, "formulas": [
            {"name": "c", "tree": ["cross_mean", ["col", "x"], {}]}
        ]}),
        "cross-group operator",
    );
}

/// A state saved under the rule loads only under it, and the rule's
/// settings name themselves in the refusal of another call.
#[test]
fn a_state_resumes_only_its_own_rules() {
    let df = stream(200, 4, 2);
    let schema = df.schema().clone();
    let cfg = idle(1000.0, 6.0);
    let (_, state) = run(&cfg, &df, &[], false);
    let other = idle(1000.0, 7.0);
    let e = WindowsRun::load_bytes(&state, other, &schema)
        .err()
        .expect("refused")
        .to_string();
    assert!(e.contains("group_idle"), "{e}");
    let e = WindowsRun::load_bytes(&state, config(1000.0, json!({}), true), &schema)
        .err()
        .expect("refused")
        .to_string();
    assert!(e.contains("group_close"), "{e}");
}

/// The plain loop runs block after block between the closes, and stops at
/// each: its rows are those the general loop gives, and the oracle's.
#[test]
fn the_plain_loop_stops_at_each_close() {
    let df = stream(3000, 6, 13);
    let plain = |close: Value, gap: f64| -> WindowsConfig {
        let mut c = serde_json::to_value(config(gap, close, false)).unwrap();
        c["formulas"] = json!([
            {"name": "mean", "tree": ["ewm_mean", ["col", "x"], {"half_life": 4.0, "window_size": 9.0}]},
            {"name": "sum", "tree": ["ewm_sum", ["col", "x"], {"half_life": 4.0}]},
            {"name": "diff", "tree": ["increment", ["col", "x"]]},
        ]);
        serde_json::from_value(c).unwrap()
    };
    let names = ["mean", "sum", "diff"];
    for (close, span, flag) in [
        (
            json!({"group_close": ["idle"], "group_idle": 6.0}),
            Some(6.0),
            false,
        ),
        (
            json!({"group_close": ["flag"], "group_close_on": "f"}),
            None,
            true,
        ),
        (
            json!({"group_close": ["idle", "flag"], "group_idle": 9.0, "group_close_on": "f"}),
            Some(9.0),
            true,
        ),
    ] {
        let cfg = plain(close.clone(), 1000.0);
        let (want, _) = run(
            &plain(json!({}), 1000.0),
            &renamed(&df, span, flag),
            &[],
            false,
        );
        let want = digest(&want, &names);
        for cuts in [vec![], seeded_cuts(df.height(), 4)] {
            for on in [true, false] {
                let schema = df.schema().clone();
                let mut r = WindowsRun::new(cfg.clone(), &schema).unwrap();
                r.set_plain_run(on);
                let mut outs = vec![];
                let mut at = 0;
                for &c in cuts.iter().chain(std::iter::once(&df.height())) {
                    outs.push(r.feed(&df.slice(at as i64, c - at), None).unwrap());
                    at = c;
                }
                outs.push(r.finish().unwrap());
                assert_eq!(r.plain_rows() > 0, on, "{close}");
                let mut it = outs.into_iter();
                let mut got = it.next().unwrap();
                for d in it {
                    got.vstack_mut(&d).unwrap();
                }
                same!(
                    digest(&got, &names),
                    want,
                    &names,
                    "{close}, plain {on}, {} cuts",
                    cuts.len()
                );
            }
        }
    }
}
