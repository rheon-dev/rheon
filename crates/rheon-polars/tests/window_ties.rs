//! `ties` on the window operators (docs/PLAN.md task 675): which rows of a
//! row's own stamp its window holds. `"instant"`, the default, is Polars'
//! `rolling_*_by`: a stamp is read whole, later rows included. `"prefix"`
//! holds the stamp's rows up to and including the row, in frame order, so
//! no row reads a later row of its stamp; looking ahead, the row and the
//! stamp's rows after it.
//!
//! The oracle is the definition: a backward window under `"prefix"` at row
//! `i` is the window the default gives the last row of the input cut after
//! row `i`, since in that input the row's stamp holds exactly the rows up to
//! it; a forward one is the window the default gives the first row of the
//! input that starts at row `i`. The default itself is held to Polars'
//! `rolling_*_by` and `ewm_*_by` elsewhere (`windows.rs`, `test_windows.py`).
//! Each stream has runs of tied stamps, nulls, a gap past the cap and an
//! event of a `since` extremum inside a stamp.
use polars::prelude::*;
use rheon_codec::WindowsFiles;
use rheon_polars::{WindowsConfig, WindowsRun};
use serde_json::{Value, json};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// A stream of `n` rows: a float clock whose stamps repeat in runs (each
/// row a tie with probability `tie`), one gap past the cap, `x` null with
/// probability `null`, and an event column true now and then, at any row of
/// a stamp.
fn stream(n: usize, seed: u64, tie: f64, null: f64) -> DataFrame {
    let mut r = Rng(seed);
    let mut t = 0.0f64;
    let (mut ts, mut x, mut ev) = (vec![], vec![], vec![]);
    for i in 0..n {
        if i > 0 {
            t += if i == n / 2 {
                400.0
            } else if r.next() < tie {
                0.0
            } else {
                // Whole quarters, so a row exactly a window back is met.
                (1.0 + (r.next() * 8.0).floor()) * 0.25
            };
        }
        ts.push(t);
        let v = 100.0 + (r.next() - 0.5) * 10.0;
        x.push((r.next() >= null).then_some(v));
        ev.push(r.next() < 0.08);
    }
    df!("ts" => ts, "x" => x, "ev" => ev).unwrap()
}

fn config(formulas: &[(String, Value)]) -> WindowsConfig {
    let f: Vec<Value> = formulas
        .iter()
        .map(|(name, tree)| json!({"name": name, "tree": tree}))
        .collect();
    serde_json::from_value(json!({"formulas": f, "clock": "ts", "gap_cap": 50.0})).unwrap()
}

/// `params` with `ties` set (or left out for the default).
fn with_ties(params: &Value, ties: Option<&str>) -> Value {
    let mut p = params.clone();
    if let Some(t) = ties {
        p["ties"] = json!(t);
    }
    p
}

/// Every backward operator the window core runs, under each `closed` it
/// takes: `(name, kind, params)`.
fn backward() -> Vec<(String, &'static str, Value)> {
    let mut v = vec![];
    for c in ["right", "left", "both", "none"] {
        let p = |extra: Value| {
            let mut o = json!({"closed": c});
            for (k, x) in extra.as_object().unwrap() {
                o[k] = x.clone();
            }
            o
        };
        v.push((
            format!("mean_{c}"),
            "ewm_mean",
            p(json!({"half_life": 5.0})),
        ));
        v.push((
            format!("mean_w_{c}"),
            "ewm_mean",
            p(json!({"half_life": 5.0, "window_size": 3.0})),
        ));
        v.push((
            format!("point_{c}"),
            "ewm_mean",
            p(json!({"half_life": 5.0, "adjust": true, "window_size": 3.0})),
        ));
        v.push((format!("sum_{c}"), "ewm_sum", p(json!({"half_life": 2.0}))));
        v.push((
            format!("rate_{c}"),
            "ewm_rate",
            p(json!({"half_life": 2.0, "window_size": 3.0})),
        ));
        v.push((
            format!("quant_{c}"),
            "ewm_quantile",
            p(json!({"half_life": 4.0, "quantile": 0.5, "window_size": 3.0})),
        ));
        v.push((format!("var_{c}"), "ewm_var", p(json!({"half_life": 4.0}))));
        v.push((
            format!("std_{c}"),
            "ewm_std",
            p(json!({"half_life": 4.0, "window_size": 3.0, "bias": true})),
        ));
        v.push((
            format!("max_{c}"),
            "rolling_max",
            p(json!({"window_size": 3.0})),
        ));
        v.push((format!("min_{c}"), "rolling_min", p(json!({}))));
        v.push((
            format!("since_{c}"),
            "rolling_max",
            p(json!({"since": ["col", "ev"]})),
        ));
        v.push((
            format!("since_w_{c}"),
            "rolling_min",
            p(json!({"since": ["col", "ev"], "window_size": 3.0})),
        ));
        v.push((
            format!("rq_{c}"),
            "rolling_quantile",
            p(json!({"quantile": 0.4, "window_size": 3.0, "interpolation": "linear"})),
        ));
        v.push((
            format!("profile_{c}"),
            "ewm_profile",
            p(json!({"period": 6.0, "bins": 3, "half_life": 5.0})),
        ));
        if matches!(c, "right" | "both") {
            v.push((
                format!("rank_{c}"),
                "rolling_rank",
                p(json!({"window_size": 3.0})),
            ));
        }
    }
    v.push((
        "skew".into(),
        "ewm_moments",
        json!({"half_life": 5.0, "window_size": 4.0, "powers": [3], "lags": [0.0],
               "kind": "standardized", "bias": true}),
    ));
    v
}

/// Every forward operator, under each `closed`.
fn forward() -> Vec<(String, &'static str, Value)> {
    let mut v = vec![];
    for c in ["right", "left", "both", "none"] {
        let p = |extra: Value| {
            let mut o = json!({"closed": c, "window_size": 3.0});
            for (k, x) in extra.as_object().unwrap() {
                o[k] = x.clone();
            }
            o
        };
        v.push((
            format!("rmean_{c}"),
            "rewm_mean",
            p(json!({"half_life": 5.0})),
        ));
        // A kernel of one mean alone, which a loop of its own runs, needing
        // three rows: a row before it at its stamp counts toward them.
        v.push((
            format!("rcount_{c}"),
            "rewm_mean",
            p(json!({"half_life": 7.0, "min_samples": 3})),
        ));
        v.push((
            format!("rpoint_{c}"),
            "rewm_mean",
            p(json!({"half_life": 5.0, "adjust": true})),
        ));
        v.push((
            format!("rsum_{c}"),
            "rewm_sum",
            p(json!({"half_life": 2.0})),
        ));
        v.push((
            format!("rrate_{c}"),
            "rewm_rate",
            p(json!({"half_life": 2.0})),
        ));
        v.push((
            format!("rquant_{c}"),
            "rewm_quantile",
            p(json!({"half_life": 4.0, "quantile": 0.5})),
        ));
        v.push((format!("rmax_{c}"), "rrolling_max", p(json!({}))));
        v.push((
            format!("rmin_{c}"),
            "rrolling_min",
            p(json!({"min_samples": 2})),
        ));
        v.push((
            format!("rrq_{c}"),
            "rrolling_quantile",
            p(json!({"quantile": 0.4, "interpolation": "nearest"})),
        ));
        if matches!(c, "left" | "both") {
            v.push((format!("rrank_{c}"), "rrolling_rank", p(json!({}))));
        }
    }
    v
}

fn formulas(ops: &[(String, &'static str, Value)], ties: Option<&str>) -> Vec<(String, Value)> {
    ops.iter()
        .map(|(name, kind, params)| {
            let tree = if *kind == "ewm_moments" {
                json!([kind, ["legs", ["col", "x"]], with_ties(params, ties)])
            } else {
                json!([kind, ["col", "x"], with_ties(params, ties)])
            };
            (name.clone(), tree)
        })
        .collect()
}

/// The run's output, fed whole.
fn run(cfg: &WindowsConfig, df: &DataFrame) -> DataFrame {
    let mut r = WindowsRun::new(cfg.clone(), df.schema()).unwrap();
    let a = r.feed(df, None).unwrap();
    let b = r.finish().unwrap();
    a.vstack(&b).unwrap()
}

/// The run's output, fed in chunks of `size` rows, saved and loaded after
/// every third chunk that ends a stamp: a run resumes on a file that starts
/// after the last clock value its state read, under either setting, since a
/// file that begins inside a stamp cannot be told from one that repeats it.
fn run_chunked(cfg: &WindowsConfig, df: &DataFrame, size: usize) -> DataFrame {
    let ts: Vec<f64> = df
        .column("ts")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let mut r = WindowsRun::new(cfg.clone(), df.schema()).unwrap();
    let mut out: Option<DataFrame> = None;
    let mut add = |d: DataFrame| match &mut out {
        Some(o) => {
            o.vstack_mut(&d).unwrap();
        }
        None => out = Some(d),
    };
    let mut at = 0;
    let mut k = 0;
    while at < df.height() {
        let n = size.min(df.height() - at);
        add(r.feed(&df.slice(at as i64, n), None).unwrap());
        at += n;
        k += 1;
        if k % 3 == 0 && ts.get(at).is_some_and(|&t| t != ts[at - 1]) {
            let bytes = r.save_bytes().unwrap();
            r = WindowsRun::load_bytes(&bytes, cfg.clone(), df.schema()).unwrap();
        }
    }
    add(r.finish().unwrap());
    out.unwrap()
}

fn values(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    df.column(name).unwrap().f64().unwrap().iter().collect()
}

fn near(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b || (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
        _ => false,
    }
}

fn bits(v: &[Option<f64>]) -> Vec<Option<u64>> {
    v.iter().map(|x| x.map(f64::to_bits)).collect()
}

/// Under `"prefix"`, a backward window at row `i` is the default's window at
/// the last row of the input cut after `i`: exactly the rows the row's stamp
/// has up to it. And the two settings part somewhere, or the stream would
/// not tell them apart.
#[test]
fn a_backward_prefix_window_is_the_instant_window_of_the_rows_so_far() {
    let df = stream(90, 7, 0.45, 0.2);
    let ops = backward();
    let prefix = run(&config(&formulas(&ops, Some("prefix"))), &df);
    let instant_cfg = config(&formulas(&ops, None));
    let whole = run(&instant_cfg, &df);
    let mut parted = vec![false; ops.len()];
    for i in 0..df.height() {
        let cut = run(&instant_cfg, &df.slice(0, i + 1));
        for (o, (name, ..)) in ops.iter().enumerate() {
            let want = values(&cut, name)[i];
            let got = values(&prefix, name)[i];
            assert!(
                near(got, want),
                "{name} at row {i}: {got:?} where the cut gives {want:?}"
            );
            parted[o] |= !near(got, values(&whole, name)[i]);
        }
    }
    for (o, (name, ..)) in ops.iter().enumerate() {
        // Under "left" and "none" a backward window holds no row of its own
        // stamp, so the two agree, unless an event starts it over inside
        // the stamp. Every other operator here parts on this stream but the
        // minimum of a whole stretch, which no later tied row lowered.
        let apart =
            !(name.ends_with("_left") || name.ends_with("_none")) || name.starts_with("since");
        let parts = apart && !name.starts_with("min_");
        assert!(!parted[o] || apart, "{name}: the settings part");
        if parts {
            assert!(parted[o], "{name}: the settings agree on every row");
        }
    }
}

/// Under `"prefix"`, a forward window at row `i` is the default's window at
/// the first row of the input that starts at `i`: the row and the stamp's
/// rows after it. A row with no value of its own holds the value before it
/// looking ahead, which the cut input does not have, so `x` has no null.
#[test]
fn a_forward_prefix_window_is_the_instant_window_of_the_rows_from_it() {
    let df = stream(80, 11, 0.45, 0.0);
    let ops = forward();
    let prefix = run(&config(&formulas(&ops, Some("prefix"))), &df);
    let instant_cfg = config(&formulas(&ops, None));
    let whole = run(&instant_cfg, &df);
    let mut parted = vec![false; ops.len()];
    for i in 0..df.height() {
        let cut = run(&instant_cfg, &df.slice(i as i64, df.height() - i));
        for (o, (name, ..)) in ops.iter().enumerate() {
            let want = values(&cut, name)[0];
            let got = values(&prefix, name)[i];
            assert!(
                near(got, want),
                "{name} at row {i}: {got:?} where the cut gives {want:?}"
            );
            parted[o] |= !near(got, values(&whole, name)[i]);
        }
    }
    for (o, (name, ..)) in ops.iter().enumerate() {
        // Under "right" and "none" a forward window holds no row of its own
        // stamp. A mean's tied rows hold no interval, so only its count
        // parts them (`rcount`), and a sum, a rate, an extremum, a quantile
        // and a rank part where a row before it at its stamp would count.
        let near_in = name.ends_with("_left") || name.ends_with("_both");
        let moves = !name.starts_with("rmean");
        assert_eq!(
            parted[o],
            near_in && moves,
            "{name}: whether the settings part"
        );
    }
}

/// On a clock that repeats no stamp the two settings are one, to the bit.
#[test]
fn without_a_tie_the_settings_agree_to_the_bit() {
    let df = stream(120, 5, 0.0, 0.2);
    let mut ops = backward();
    ops.extend(forward());
    let prefix = run(&config(&formulas(&ops, Some("prefix"))), &df);
    let instant = run(&config(&formulas(&ops, None)), &df);
    for (name, ..) in &ops {
        assert_eq!(
            bits(&values(&prefix, name)),
            bits(&values(&instant, name)),
            "{name}"
        );
    }
}

/// Fed in chunks of 1, 2, 3, 7 and 50 rows, saved and loaded on the way, so
/// a stamp's rows fall in different chunks: one run's bits, under each
/// setting.
#[test]
fn chunking_and_resuming_change_no_bit_under_either_setting() {
    let df = stream(150, 3, 0.5, 0.2);
    let mut ops = backward();
    ops.extend(forward());
    for ties in [None, Some("prefix")] {
        let cfg = config(&formulas(&ops, ties));
        let whole = run(&cfg, &df);
        for size in [1, 2, 3, 7, 50] {
            let chunked = run_chunked(&cfg, &df, size);
            for (name, ..) in &ops {
                assert_eq!(
                    bits(&values(&chunked, name)),
                    bits(&values(&whole, name)),
                    "{name} under {ties:?} in chunks of {size}"
                );
            }
        }
    }
}

/// Under `"prefix"`, no row's value moves when a later row of its own
/// stamp changes; under the default, a backward window under `"right"` reads
/// it.
#[test]
fn a_later_row_of_the_stamp_moves_no_earlier_row_under_prefix() {
    let df = stream(90, 7, 0.45, 0.0);
    let ts: Vec<f64> = df
        .column("ts")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    // The last row of the first stamp with three rows or more.
    let last = (2..ts.len())
        .find(|&i| ts[i] == ts[i - 2] && ts.get(i + 1) != Some(&ts[i]))
        .unwrap();
    let mut x: Vec<Option<f64>> = df.column("x").unwrap().f64().unwrap().iter().collect();
    x[last] = Some(1e6);
    let mut moved = df.clone();
    moved.with_column(Column::new("x".into(), x)).unwrap();
    let ops = backward();
    for ties in [Some("prefix"), None] {
        let cfg = config(&formulas(&ops, ties));
        let (a, b) = (run(&cfg, &df), run(&cfg, &moved));
        let mut leaked = false;
        for (name, ..) in &ops {
            let (va, vb) = (values(&a, name), values(&b, name));
            for i in 0..last {
                if ties.is_some() {
                    assert_eq!(
                        va[i].map(f64::to_bits),
                        vb[i].map(f64::to_bits),
                        "{name} at {i}"
                    );
                } else {
                    leaked |= va[i].map(f64::to_bits) != vb[i].map(f64::to_bits);
                }
            }
        }
        assert_eq!(leaked, ties.is_none());
    }
}

/// The case that found it: `t = [0, 1, 2, 2, 2, 3]`, `x = [1, 3, null, null,
/// 9, null]` and a half-life of 2. Under the default every row at `t = 2`
/// reads the 9, the null rows before it too: `9 - 6 lam - 2 lam^2` with `lam =
/// 2^(-1/2)`, 3.757. Under `"prefix"` those rows carry the mean before the
/// 9, `1 + 2 (1 - lam)`, Polars' `ewm_mean_by` filled forward.
#[test]
fn a_null_row_carries_the_value_before_the_stamps_later_rows() {
    let df = df!(
        "ts" => [0.0, 1.0, 2.0, 2.0, 2.0, 3.0],
        "x" => [Some(1.0), Some(3.0), None, None, Some(9.0), None],
        "ev" => [false; 6],
    )
    .unwrap();
    let op = |ties: Option<&str>| {
        vec![(
            "m".to_string(),
            json!([
                "ewm_mean",
                ["col", "x"],
                with_ties(&json!({"half_life": 2.0}), ties)
            ]),
        )]
    };
    let lam = 2f64.powf(-0.5);
    let (before, after) = (1.0 + 2.0 * (1.0 - lam), 9.0 - 6.0 * lam - 2.0 * lam * lam);
    let instant = values(&run(&config(&op(None)), &df), "m");
    let prefix = values(&run(&config(&op(Some("prefix"))), &df), "m");
    let close = |v: &[Option<f64>], want: &[f64]| {
        v.iter()
            .zip(want)
            .all(|(a, b)| a.is_some_and(|a| (a - b).abs() < 1e-12))
    };
    assert!((after - 3.757).abs() < 1e-3);
    assert!(
        close(&instant, &[1.0, before, after, after, after, after]),
        "{instant:?}"
    );
    assert!(
        close(&prefix, &[1.0, before, before, before, after, after]),
        "{prefix:?}"
    );
}
