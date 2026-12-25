//! A `prior_from` parent hands its coefficients down where it would itself
//! serve a row by them: once its own noise gate (`max_error_inflation`) is
//! open, beside its `min_weight` and `min_settled_frac`, target by target,
//! and not again while the gate is shut. The oracle is the parent's own
//! output: a group's first row is read from the parent's fit alone, so it is
//! served exactly where the parent serves it.
//! `tests/test_prior_handover.py` checks the values against numpy.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::rheon_core::ClockValue;
use rheon_polars::{Bank, Spec};

const N: usize = 80;

/// A uniform in [-1, 1) from a fixed linear congruential stream.
fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// One row a clock unit: two targets, `y1` on every other row, and weights
/// that are even but for one heavy row, after which the memory's Kish size
/// is near 1 and an open gate shuts again until it has faded, and two of
/// weight 0, one while the first gates are shut and one while they are open.
/// `own` makes each
/// row a group of its own, so that every row is its group's first; `s` holds
/// two rows a group, and `two` every other row.
fn frame() -> DataFrame {
    let mut s = 888;
    let mut u = || uniform(&mut s);
    let (mut x0, mut x1, mut y0, mut y1, mut w) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..N {
        let (a, b) = (2.0 * u(), 2.0 * u());
        x0.push(a);
        x1.push(b);
        y0.push(0.7 + 0.5 * a - 0.8 * b + u());
        y1.push((i % 2 == 0).then(|| -0.2 + 0.3 * a + 0.6 * b + u()));
        let even = 1.0 + 0.5 * u();
        w.push(match i {
            2 | 25 => 0.0,
            36 => 40.0,
            _ => even,
        });
    }
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let known: Vec<f64> = (0..N).map(|i| (i + 1 + i % 4) as f64).collect();
    let own: Vec<i64> = (0..N as i64).collect();
    let sector: Vec<i64> = (0..N as i64).map(|i| i / 2).collect();
    let two: Vec<i64> = (0..N as i64).map(|i| i % 2).collect();
    let up: Vec<i32> = y0.iter().map(|v| i32::from(*v > 0.7)).collect();
    df!("t" => t, "known" => known, "own" => own, "s" => sector, "two" => two, "w" => w,
        "x0" => x0, "x1" => x1, "y0" => y0, "y1" => y1, "up" => up)
    .unwrap()
}

/// A spec on `targets` with `model`'s keys and `more` beside it.
fn spec(name: &str, model: &str, targets: &str, more: &str) -> Spec {
    let text = format!(
        r#"{{"name": "{name}", "model": {{{model}}}, "targets": [{targets}],
            "features": ["x0", "x1"], "clock": "t", "gap_cap": 100.0, "weight": "w"{more}}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

const EVERY_ROW: &str = r#""solve_every": 0.0, "max_rows_between_solves": 1"#;
const HL: &str = r#", "half_life": 16.0"#;

/// An `ewridge` child of `parent`, solved every row.
fn child(name: &str, parent: &str, targets: &str, more: &str) -> Spec {
    let model =
        format!(r#""type": "ewridge", "prior_from": "{parent}", "prior_weight": 5.0, {EVERY_ROW}"#);
    spec(name, &model, targets, &format!("{HL}{more}"))
}

fn field(out: &[Column], name: &str, field: &str) -> Series {
    let s = out.iter().find(|c| c.name() == name).unwrap();
    s.as_materialized_series()
        .struct_()
        .unwrap()
        .field_by_name(field)
        .unwrap()
}

fn pred(out: &[Column], name: &str, target: &str) -> Vec<Option<f64>> {
    let s = field(out, name, &format!("pred_{target}"));
    s.f64().unwrap().iter().collect()
}

/// Each row's coefficients; none where the row carries none.
fn coefs(out: &[Column], name: &str) -> Vec<Option<Vec<f64>>> {
    let s = field(out, name, "coef").cast(&DataType::List(Box::new(DataType::Float64)));
    let s = s.unwrap();
    (0..s.len())
        .map(|i| {
            let row = s.list().unwrap().get_as_series(i)?;
            row.f64().unwrap().iter().collect::<Option<Vec<f64>>>()
        })
        .collect()
}

fn run(specs: &[Spec], df: &DataFrame) -> Vec<Column> {
    Bank::new(specs.to_vec()).unwrap().fit_predict(df).unwrap()
}

/// The child's first rows are null where the parent's are and the parent's
/// own predictions elsewhere. Returns how many rows the parent serves.
fn served_alike(what: &str, parent: &[Option<f64>], child: &[Option<f64>]) -> usize {
    for (i, (p, c)) in parent.iter().zip(child).enumerate() {
        match (p, c) {
            (Some(p), Some(c)) => assert!((p - c).abs() < 1e-9, "{what} row {i}: {p} {c}"),
            _ => assert_eq!(p.is_some(), c.is_some(), "{what} row {i}: {p:?} {c:?}"),
        }
    }
    parent.iter().flatten().count()
}

/// Every kind whose gate reads the fit and not the row, at its default and
/// at a limit of its own; one with the gate off, and kinds without one; and
/// a parent late by an `embargo` or a `label_clock`.
#[test]
fn a_groups_first_row_is_served_where_its_parent_is() {
    let df = frame();
    let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
    let bounded = format!(r#"{ridge}, "coef_min": -0.4, "coef_max": 0.4"#);
    let kalman = r#""type": "kalman", "coef_half_life": 20.0"#;
    let tight = format!(r#"{HL}, "max_error_inflation": 1.2"#);
    let off = format!(r#"{HL}, "max_error_inflation": "inf""#);
    let floor = format!(r#"{HL}, "min_weight": 7.0"#);
    let late = format!(r#"{HL}, "embargo": 3.0"#);
    let labels = format!(r#"{HL}, "label_clock": "known""#);
    // The rows a gate must withhold for the case to test it: where the
    // parent has a fit, and does not serve it.
    let cases: [(&str, &str, &str, &str, bool); 14] = [
        ("ewridge", &ridge, HL, "", true),
        ("ewridge at 1.2", &ridge, &tight, "", true),
        ("ewridge, gate off", &ridge, &off, "", false),
        ("ewridge, a floor", &ridge, &floor, "", true),
        ("ewridge, rare solves", r#""type": "ewridge""#, HL, "", true),
        ("ewridge, bounds", &bounded, HL, "", true),
        ("ewridge, embargo", &ridge, &late, "", true),
        (
            "ewridge, label_clock",
            &ridge,
            &labels,
            r#", "label_clock": "known""#,
            true,
        ),
        ("rls", r#""type": "rls""#, HL, "", true),
        ("rls at 1.2", r#""type": "rls""#, &tight, "", true),
        (
            "lasso",
            r#""type": "lasso", "penalties": [0.01]"#,
            HL,
            "",
            false,
        ),
        (
            "lasso at 1.2",
            r#""type": "lasso", "penalties": [0.01]"#,
            &tight,
            "",
            true,
        ),
        ("kalman", kalman, HL, "", true),
        ("huber", r#""type": "huber""#, HL, "", false),
    ];
    for (what, model, more, theirs, gated) in cases {
        let specs = [
            spec(
                "parent",
                model,
                r#""y0", "y1""#,
                &format!(r#"{more}, "coef_every": 0.0"#),
            ),
            child(
                "child",
                "parent",
                r#""y0", "y1""#,
                &format!(r#", "group": "own"{theirs}"#),
            ),
        ];
        let out = run(&specs, &df);
        let mut served = Vec::new();
        for target in ["y0", "y1"] {
            let (p, c) = (pred(&out, "parent", target), pred(&out, "child", target));
            served.push(served_alike(&format!("{what} {target}"), &p, &c));
        }
        assert!(
            served.iter().all(|&n| n > 5 && n < N),
            "{what}: {served:?} of {N}"
        );
        if gated {
            // The two targets' gates are read apart.
            assert!(
                what.starts_with("rls") || served[1] < served[0],
                "{what}: {served:?}"
            );
            let had = coefs(&out, "parent");
            let p = pred(&out, "parent", "y0");
            assert!(
                (1..N).any(|i| p[i].is_none() && had[i - 1].is_some()),
                "{what}: no fit was withheld"
            );
        }
    }
}

/// `glm`'s gate reads the row, and coefficients belong to none: the handover
/// reads the statistic's mean over the rows learned, and a limit the mean
/// falls to later opens later.
#[test]
fn a_parent_whose_gate_reads_the_row_hands_down_by_its_mean() {
    let df = frame();
    let first = |limit: &str| {
        let specs = [
            spec(
                "parent",
                r#""type": "glm", "family": "binomial""#,
                r#""up""#,
                &format!(r#", "half_life": "inf", "max_error_inflation": {limit}"#),
            ),
            child("child", "parent", r#""up""#, r#", "group": "own""#),
        ];
        let p = pred(&run(&specs, &df), "child", "up");
        p.iter().position(Option::is_some).unwrap()
    };
    let (loose, tight) = (first("1000.0"), first("1.05"));
    assert!(tight > loose, "{tight} against {loose}");
}

/// A learned child follows its parent's gate both ways: toward the parent
/// after a row that leaves the gate open, and its own plain fit after one
/// that leaves it shut, the first rows' and a heavy row's later on. The
/// parent is pooled, or grouped as the child is with a longer memory, whose
/// next row is its group's. A row of weight 0 takes no prior: the group's
/// next row is read by the one its last learned row took.
#[test]
fn a_child_goes_back_to_its_plain_fit_while_its_parent_is_shut() {
    for (more, next) in [("", 1), (r#", "group": "two""#, 2)] {
        goes_back(&format!(r#", "half_life": 24.0{more}"#), next);
    }
}

fn goes_back(theirs: &str, next: usize) {
    let df = frame();
    let w = df.column("w").unwrap().f64().unwrap().clone();
    let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
    let more = format!(r#"{HL}, "group": "two", "max_error_inflation": "inf", "coef_every": 0.0"#);
    let specs = [
        spec("parent", &ridge, r#""y0""#, theirs),
        spec("plain", &ridge, r#""y0""#, &more),
        child(
            "child",
            "parent",
            r#""y0""#,
            r#", "group": "two", "max_error_inflation": "inf", "coef_every": 0.0"#,
        ),
    ];
    let out = run(&specs, &df);
    let parent = pred(&out, "parent", "y0");
    let (plain, child) = (coefs(&out, "plain"), coefs(&out, "child"));
    let (mut open, mut shut) = (Vec::new(), Vec::new());
    for i in 0..N - next {
        // The row whose prior the fit after row i holds.
        let from = if w.get(i) == Some(0.0) { i - 2 } else { i };
        let handed = parent[from + next].is_some();
        let (Some(a), Some(b)) = (&plain[i], &child[i]) else {
            assert!(child[i].is_none() || handed, "row {i}");
            continue;
        };
        let gap = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        let gap = gap.fold(0.0, f64::max);
        if handed {
            open.push(i);
            assert!(gap > 1e-6, "row {i}: no prior");
        } else {
            shut.push(i);
            assert!(gap < 1e-12, "row {i}: {gap}");
        }
    }
    assert!(shut.iter().any(|i| *i > open[0]), "{shut:?} {open:?}");
    assert!(open.iter().any(|i| *i > *shut.last().unwrap()));
}

/// Through a chain, a parent that has learned nothing passes its own
/// parent's coefficients on, and passes none while that one's gate is shut;
/// `predict`, which finds neither group, reads the same. Without the first
/// parent's gate the first rows are served.
#[test]
fn a_chain_waits_for_the_gate_at_its_head() {
    let df = frame();
    let mut firsts = Vec::new();
    for limit in ["\"inf\"", "1.4142135623730951"] {
        let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
        let specs = [
            spec(
                "head",
                &ridge,
                r#""y0""#,
                &format!(r#"{HL}, "max_error_inflation": {limit}"#),
            ),
            child("mid", "head", r#""y0""#, r#", "group": "own""#),
            child("leaf", "mid", r#""y0""#, r#", "group": "own""#),
        ];
        let out = run(&specs, &df);
        let head = pred(&out, "head", "y0");
        served_alike("mid", &head, &pred(&out, "mid", "y0"));
        served_alike("leaf", &head, &pred(&out, "leaf", "y0"));
        let first = head.iter().position(Option::is_some).unwrap();
        firsts.push(first);
        for cut in first - 1..first + 2 {
            let mut bank = Bank::new(specs.to_vec()).unwrap();
            bank.fit_predict(&df.slice(0, cut)).unwrap();
            let got = bank.predict(&df.slice(cut as i64, 1)).unwrap();
            for name in ["mid", "leaf"] {
                let want = pred(&out, name, "y0")[cut];
                assert_eq!(pred(&got, name, "y0")[0], want, "{name} at {cut}");
            }
        }
    }
    assert!(firsts[1] > firsts[0], "{firsts:?}");
}

/// After a gap the parent serves the first row by the fit it held, and hands
/// it down there. Where the gap is past its memory, that row is then all it
/// holds: an `ewridge`'s gate shuts, and a group's first row is withheld by
/// the parent's own reason until it opens again. A group with a longer memory
/// is its plain fit meanwhile, to the bit. A gap within the memory shuts
/// nothing, and an `rls`, whose gate is a start gate, serves through either.
#[test]
fn a_gap_past_the_parents_memory_shuts_the_handover_by_name() {
    const BACK: usize = 50;
    let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
    for (model, gap, shuts) in [
        (ridge.as_str(), 8.0, false),
        (ridge.as_str(), 96.0, true),
        (r#""type": "rls""#, 8.0, false),
        (r#""type": "rls""#, 96.0, false),
    ] {
        let what = format!("{model} over {gap}");
        let mut df = frame();
        // The frame's heavy row would hold the gate shut at the gap.
        let w = df.column("w").unwrap().f64().unwrap().clone();
        let w: Vec<f64> = w.into_no_null_iter().map(|w| w.min(1.5)).collect();
        let t: Vec<f64> = (0..N)
            .map(|i| i as f64 + if i < BACK { 0.0 } else { gap })
            .collect();
        df.with_column(Column::new("w".into(), w)).unwrap();
        df.with_column(Column::new("t".into(), t)).unwrap();
        let long = r#", "half_life": 400.0, "group": "two""#;
        let from = format!(
            r#""type": "ewridge", "prior_from": "parent", "prior_weight": 5.0, {EVERY_ROW}"#
        );
        let specs = [
            spec("parent", model, r#""y0""#, HL),
            child("first", "parent", r#""y0""#, r#", "group": "own""#),
            spec("long", &from, r#""y0""#, long),
            spec("lone", &ridge, r#""y0""#, long),
        ];
        let out = run(&specs, &df);
        let [up, first, child, lone] =
            ["parent", "first", "long", "lone"].map(|n| pred(&out, n, "y0"));
        let [why, theirs] = ["first", "parent"].map(|n| {
            let r = field(&out, n, "withheld_reason");
            r.cast(&DataType::String).unwrap()
        });
        served_alike(&what, &up, &first);
        assert!(up[BACK].is_some(), "{what}: the gap moved the fit");
        assert!(up[N - 1].is_some(), "{what}: the gate stayed shut");
        let (mut shut, mut with, mut without) = (0, 0, 0);
        for i in BACK + 1..N {
            if up[i].is_none() {
                shut += 1;
                let said = Some("above_max_error_inflation");
                assert_eq!(why.str().unwrap().get(i), said, "{what} row {i}");
                assert_eq!(theirs.str().unwrap().get(i), said, "{what} row {i}");
            }
            // The group's prior is the one its last row, two back, left it.
            let same = child[i].map(f64::to_bits) == lone[i].map(f64::to_bits);
            assert!(child[i].is_some(), "{what} row {i}");
            assert_eq!(same, up[i - 1].is_none(), "{what} row {i}");
            without += usize::from(same);
            with += usize::from(!same);
        }
        assert_eq!((shut > 1, without > 1), (shuts, shuts), "{what}: {shut}");
        assert!(with > 5, "{what}: {with}");
    }
}

/// A row the parent cannot take (its own weight column is null there) learns
/// nothing, and hands down what the parent would serve the next row by:
/// nothing while the gate is shut, the coefficients once it is open.
#[test]
fn a_row_the_parent_skips_hands_down_by_the_same_gate() {
    let mut df = frame();
    let w = df.column("w").unwrap().f64().unwrap().clone();
    let skipped = |i: usize| i.is_multiple_of(3);
    let theirs: Vec<_> = (0..N).map(|i| w.get(i).filter(|_| !skipped(i))).collect();
    df.with_column(Column::new("theirs".into(), theirs))
        .unwrap();
    let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
    let parent = |name: &str, more: &str| {
        let mut s = spec(name, &ridge, r#""y0""#, &format!("{HL}{more}"));
        s.weight = Some("theirs".into());
        s
    };
    let specs = [
        parent("parent", ""),
        parent("ungated", r#", "max_error_inflation": "inf""#),
        child("child", "parent", r#""y0""#, r#", "group": "own""#),
    ];
    let out = run(&specs, &df);
    let [parent, ungated, child] = ["parent", "ungated", "child"].map(|n| pred(&out, n, "y0"));
    let (mut shut, mut open) = (0, 0);
    for i in (0..N - 1).filter(|i| skipped(*i)) {
        assert!(parent[i].is_none(), "row {i} was not skipped");
        // The row after is predicted by the fit the skipped row found.
        assert_eq!(child[i].is_some(), parent[i + 1].is_some(), "row {i}");
        open += usize::from(child[i].is_some());
        shut += usize::from(child[i].is_none() && ungated[i + 1].is_some());
    }
    assert!(open > 5 && shut > 1, "{open} {shut}");
}

/// A row a drain releases is learned with the parent's coefficients only
/// where the parent's gate is open.
#[test]
fn a_drained_row_is_learned_by_the_same_gate() {
    let df = frame().slice(0, 20);
    let ridge = format!(r#""type": "ewridge", {EVERY_ROW}"#);
    let own = r#", "group": "two", "embargo": 2.0, "max_error_inflation": "inf""#;
    for (limit, open) in [("1.0001", false), ("1.4142135623730951", true)] {
        let specs = vec![
            spec(
                "parent",
                &ridge,
                r#""y0""#,
                &format!(r#"{HL}, "embargo": 2.0, "max_error_inflation": {limit}"#),
            ),
            spec("plain", &ridge, r#""y0""#, &format!("{HL}{own}")),
            child("child", "parent", r#""y0""#, own),
        ];
        let mut bank = Bank::new(specs).unwrap();
        bank.fit_predict(&df).unwrap();
        assert!(bank.drain_to(ClockValue::F64(30.0)).unwrap() > 0);
        let read = |si: usize| bank.coef(si, None).unwrap()[0].coef.clone().unwrap();
        let (plain, child) = (read(1), read(2));
        let gap = plain.iter().zip(&child).map(|(a, b)| (a - b).abs());
        let gap = gap.fold(0.0, f64::max);
        assert_eq!(gap > 1e-6, open, "{limit}: {gap}");
    }
}

/// The rows around the handover, and around the gate's later closing, are
/// the same in chunks of any size and across a save.
#[test]
fn the_handover_is_the_same_in_chunks_and_across_a_save() {
    let df = frame();
    let specs = vec![
        spec("parent", r#""type": "ewridge""#, r#""y0", "y1""#, HL),
        spec(
            "child",
            r#""type": "ewridge", "prior_from": "parent", "prior_weight": 5.0"#,
            r#""y0", "y1""#,
            &format!(r#"{HL}, "group": "s", "coef_every": 0.0"#),
        ),
        child("steady", "parent", r#""y0", "y1""#, r#", "group": "two""#),
    ];
    // Every value the three specs write of rows `from..`, to the bit.
    let read = |out: &[Column], from: usize| {
        let mut all = Vec::new();
        for name in ["parent", "child", "steady"] {
            for target in ["y0", "y1"] {
                let p = pred(out, name, target);
                all.push(p[from..].iter().map(|v| v.map(f64::to_bits)).collect());
            }
        }
        let c = coefs(out, "child");
        for j in 0..6 {
            let of = |v: &Option<Vec<f64>>| v.as_ref().map(|v| v[j].to_bits());
            all.push(c[from..].iter().map(of).collect::<Vec<_>>());
        }
        all
    };
    let mut whole = Bank::new(specs.clone()).unwrap();
    let want = whole.fit_predict(&df).unwrap();
    let saved = whole.save_bytes().unwrap();
    for chunk in [1, 7] {
        let mut bank = Bank::new(specs.clone()).unwrap();
        let mut got: Vec<Vec<Option<u64>>> = vec![Vec::new(); 12];
        for from in (0..N).step_by(chunk) {
            let out = bank.fit_predict(&df.slice(from as i64, chunk)).unwrap();
            for (all, part) in got.iter_mut().zip(read(&out, 0)) {
                all.extend(part);
            }
        }
        assert_eq!(got, read(&want, 0), "chunk {chunk}");
        assert_eq!(bank.save_bytes().unwrap(), saved, "chunk {chunk}");
    }
    for cut in 1..N {
        let mut bank = Bank::new(specs.clone()).unwrap();
        bank.fit_predict(&df.slice(0, cut)).unwrap();
        let mut bank = Bank::load_bytes(&bank.save_bytes().unwrap(), Some(&specs)).unwrap();
        let out = bank.fit_predict(&df.slice(cut as i64, N - cut)).unwrap();
        assert_eq!(read(&out, 0), read(&want, cut), "saved at {cut}");
        assert_eq!(bank.save_bytes().unwrap(), saved, "saved at {cut}");
    }
}
