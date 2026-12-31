//! `outlier_threshold` in the row loop, held to the rule applied by hand:
//! each row's factor from [`rheon_core::outlier`]'s own ranges, and the row
//! then handed, alone and at its reduced weight, to a bank without the
//! option.
//!
//! The prediction a row is judged by is the one no gate withholds, so it is
//! read from a second bank without the option, whose gates are off and which
//! learns the same rows at the same weights. What the option's bank writes
//! must be what the first bank writes, on every row and to the bit.
//!
//! The streams reach what a row loop can get wrong: rows of weight 0, null
//! targets, gaps past the cap, a restart of the clock, labels that come late
//! and out of order, and far values in a target and in a feature.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_core::Decay;
use rheon_core::outlier::{FeatureRanges, TargetScale, Threshold, reduced_weight};
use rheon_polars::{Bank, Spec};
use serde_json::{Value, json};

const TARGETS: [&str; 2] = ["y", "z"];
const FEATURES: [&str; 2] = ["a", "b"];
const HALF_LIFE: f64 = 40.0;
const THRESHOLD: f64 = 3.0;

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

/// `n` rows on an uneven clock with gaps of 30, two targets linear in two
/// features, weights 0, 0.25, 1 and 3, a hole in a target now and then, and
/// from row 12 on a value 1000 away in a target or in a feature on about one
/// row in twelve. `k` is the time each row's label is known: at once, or up
/// to 25 after it.
fn stream(n: usize, seed: u64) -> DataFrame {
    let mut r = lcg(seed);
    let (mut t, mut k, mut w) = (vec![], vec![], vec![]);
    let (mut a, mut b) = (vec![], vec![]);
    let (mut y, mut z) = (vec![], vec![]);
    let mut clock = 0.0;
    for i in 0..n {
        clock += if r() < 0.04 {
            30.0
        } else {
            [0.5, 1.0, 2.0][(3.0 * r()) as usize]
        };
        t.push(clock);
        k.push(clock + if r() < 0.3 { 25.0 * r() } else { 0.0 });
        w.push([0.0, 0.25, 1.0, 1.0, 3.0][(5.0 * r()) as usize]);
        let (u, v) = (2.0 * r() - 1.0, 2.0 * r() - 1.0);
        let far = if i >= 12 { 36.0 * r() } else { 36.0 };
        let off = |at: f64| {
            if (at..at + 1.0).contains(&far) {
                1000.0
            } else {
                0.0
            }
        };
        let (gone_y, gone_z) = (r() < 0.06, r() < 0.06);
        y.push((!gone_y).then(|| 0.5 + 2.0 * u - v + 0.2 * (r() - 0.5) + off(0.0)));
        z.push((!gone_z).then(|| 1.0 - u + 0.4 * (r() - 0.5) - off(1.0)));
        a.push(u);
        b.push(v + off(2.0));
    }
    df!("t" => t, "k" => k, "w" => w, "a" => a, "b" => b, "y" => y, "z" => z).unwrap()
}

fn spec(model: &Value, more: &Value) -> Spec {
    let mut v = json!({
        "name": "m", "model": model, "targets": TARGETS, "features": FEATURES,
        "clock": "t", "weight": "w", "half_life": HALF_LIFE, "gap_cap": 5.0, "coef_every": 0,
    });
    for (key, value) in more.as_object().unwrap() {
        v[key] = value.clone();
    }
    serde_json::from_value(v.clone()).unwrap_or_else(|e| panic!("{v}: {e}"))
}

fn merged(a: &Value, b: &Value) -> Value {
    let mut out = a.clone();
    for (key, value) in b.as_object().unwrap() {
        out[key] = value.clone();
    }
    out
}

/// A bank's output, a column a field.
fn fields(out: Vec<Column>) -> DataFrame {
    let height = out[0].len();
    DataFrame::new(height, out)
        .unwrap()
        .unnest(["m"], None)
        .unwrap()
}

fn numbers(df: &DataFrame, name: &str) -> Vec<Option<f64>> {
    let c = df.column(name).unwrap().cast(&DataType::Float64).unwrap();
    c.f64()
        .unwrap()
        .iter()
        .map(|v| v.filter(|v| !v.is_nan()))
        .collect()
}

/// One row's number.
fn number(row: &DataFrame, name: &str) -> Option<f64> {
    numbers(row, name)[0]
}

/// What a part of the option has taken out.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Taken {
    rows: u64,
    weight: f64,
}

impl Taken {
    fn add(&mut self, w: f64, factor: f64) {
        if factor < 1.0 {
            self.rows += 1;
            self.weight += w * (1.0 - factor);
        }
    }
}

/// The rule by hand, over a fit of the bank's own.
struct Hand {
    /// The spec without the option, and the same with every gate off.
    plain: Bank,
    free: Bank,
    decay: Decay,
    features: FeatureRanges,
    targets: Vec<TargetScale>,
    by_feature: Taken,
    by_target: Taken,
}

impl Hand {
    /// `ranges` is the half-life the ranges age at.
    fn new(plain: &Spec, free: &Spec, ranges: f64) -> Self {
        Hand {
            plain: Bank::new(vec![plain.clone()]).unwrap(),
            free: Bank::new(vec![free.clone()]).unwrap(),
            decay: Decay::Halflife(ranges),
            features: FeatureRanges::new(FEATURES.len()),
            targets: vec![TargetScale::default(); TARGETS.len()],
            by_feature: Taken::default(),
            by_target: Taken::default(),
        }
    }

    /// The factor a row is learned at: `d` is the clock from the row learned
    /// before it, `age` how much later than the row that one is.
    fn judge(&mut self, row: &DataFrame, d: f64, age: Option<f64>) -> (f64, f64) {
        let c = Threshold::new(THRESHOLD).unwrap();
        let w = number(row, "w").unwrap();
        let aged = age.map_or(w, |a| w * self.decay.factor(a));
        let lam = self.decay.factor(d);
        let xs = FEATURES.map(|x| number(row, x).unwrap());
        let read = fields(self.free.predict(row).unwrap());
        let g = self.features.learn(c, &xs, aged, lam);
        let mut f = 1.0_f64;
        for (name, scale) in TARGETS.iter().zip(&mut self.targets) {
            let y = number(row, name).unwrap_or(f64::NAN);
            let p = number(&read, &format!("pred_{name}")).unwrap_or(f64::NAN);
            f = f.min(scale.learn(c, y, p, aged, lam));
        }
        self.by_feature.add(w, g);
        self.by_target.add(w * g, f);
        (g, f)
    }

    /// The row as a copy of the bank with the spec's gates writes it, learned
    /// at the weight it was given.
    fn at_the_weight_given(&self, row: &DataFrame) -> DataFrame {
        let mut copy = Bank::load_bytes(&self.plain.save_bytes().unwrap(), None).unwrap();
        fields(copy.fit_predict(row).unwrap())
    }

    /// The row as the banks without the option learn it, and what the one
    /// with the spec's gates writes.
    fn learn(&mut self, row: &DataFrame) -> DataFrame {
        self.free.fit_predict(row).unwrap();
        fields(self.plain.fit_predict(row).unwrap())
    }
}

/// `row` with `values` in place of its own.
fn with(row: &DataFrame, values: &[(&str, f64)]) -> DataFrame {
    let mut row = row.clone();
    for &(name, v) in values {
        row.with_column(Column::new(name.into(), [v])).unwrap();
    }
    row
}

/// `got` and `want` agree on `names`, nulls included.
fn assert_same(got: &DataFrame, want: &[Vec<Option<f64>>], names: &[&str], what: &str) {
    for (name, want) in names.iter().zip(want) {
        let got = numbers(got, name);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.map(f64::to_bits),
                w.map(f64::to_bits),
                "{what}: {name} at row {i}: {g:?}, by hand {w:?}"
            );
        }
    }
}

/// The two parts' counts of a bank of the option.
fn taken(bank: &Bank) -> (Taken, Taken) {
    let s = bank.summary(0, None).unwrap();
    let part = |name: &str| Taken {
        rows: number(&s, &format!("outlier_rows_{name}")).unwrap() as u64,
        weight: number(&s, &format!("outlier_weight_{name}")).unwrap(),
    };
    (part("feature"), part("target"))
}

fn assert_taken(bank: &Bank, by_feature: Taken, by_target: Taken, what: &str) {
    let got = taken(bank);
    for (got, want) in [(got.0, by_feature), (got.1, by_target)] {
        assert_eq!(got.rows, want.rows, "{what}");
        let gap = (got.weight - want.weight).abs();
        assert!(gap <= 1e-12 * want.weight, "{what}: {got:?} {want:?}");
    }
}

/// The model, its other settings, the settings that open its gates, the
/// half-life its ranges age at, the fields compared, and those of the row
/// at the weight it was given.
struct Case {
    model: Value,
    more: Value,
    open: Value,
    ranges: f64,
    fields: &'static [&'static str],
    given: &'static [&'static str],
}

/// The gates off: what the option judges a row by.
fn open() -> Value {
    json!({"min_weight": 0.0, "max_error_inflation": "inf"})
}

/// A stream learned in its order, with a clock that starts over, against the
/// rule by hand, a row a call.
fn check_in_order(case: &Case, df: &DataFrame, what: &str) {
    let plain = spec(&case.model, &case.more);
    let free = spec(&case.model, &merged(&case.more, &case.open));
    let mut judged = plain.clone();
    judged.outlier_threshold = Some(THRESHOLD);
    let mut hand = Hand::new(&plain, &free, case.ranges);
    let mut want: Vec<Vec<Option<f64>>> = vec![vec![]; case.fields.len()];
    let mut want_given: Vec<Vec<Option<f64>>> = vec![vec![]; case.given.len()];
    let (mut last, mut below) = (None::<f64>, 0);
    for i in 0..df.height() {
        let row = df.slice(i as i64, 1);
        let (t, w) = (number(&row, "t").unwrap(), number(&row, "w").unwrap());
        if last.is_some_and(|last| t < last) {
            let counts = (hand.by_feature, hand.by_target);
            hand = Hand::new(&plain, &free, case.ranges);
            (hand.by_feature, hand.by_target) = counts;
            last = None;
        }
        let read = hand.at_the_weight_given(&row);
        for (out, name) in want_given.iter_mut().zip(case.given) {
            out.push(number(&read, name));
        }
        let mut learned = w;
        if w > 0.0 {
            let d = last.map_or(0.0, |last| (t - last).min(5.0));
            let (g, f) = hand.judge(&row, d, None);
            learned = reduced_weight(w, g, f);
            last = Some(t);
            let withheld = number(&read, "pred_y").is_none();
            below += usize::from(f < 1.0 && withheld);
        }
        let row = hand.learn(&with(&row, &[("w", learned)]));
        for (out, name) in want.iter_mut().zip(case.fields) {
            out.push(number(&row, name));
        }
    }
    for size in [df.height(), 7] {
        let mut bank = Bank::new(vec![judged.clone()]).unwrap();
        let mut got: Option<DataFrame> = None;
        for start in (0..df.height()).step_by(size) {
            let part = df.slice(start as i64, size.min(df.height() - start));
            let out = fields(bank.fit_predict(&part).unwrap());
            match got.as_mut() {
                None => got = Some(out),
                Some(all) => drop(all.vstack_mut(&out).unwrap()),
            }
        }
        let (got, what) = (got.unwrap(), format!("{what}, chunks of {size}"));
        assert_same(&got, &want, case.fields, &what);
        assert_same(&got, &want_given, case.given, &what);
        assert_taken(&bank, hand.by_feature, hand.by_target, &what);
    }
    // The stream reaches the rule: both parts take rows out, and the target
    // part takes some whose prediction a gate withholds.
    assert!(
        hand.by_feature.rows > 5 && hand.by_target.rows > 5,
        "{what}"
    );
    assert!(below > 0, "{what}: no far target under a gate");
}

/// Two streams end to end, the second's clock starting over.
fn restarted(n: usize) -> DataFrame {
    let mut df = stream(n, 3);
    df.vstack_mut(&stream(n, 8)).unwrap();
    df.align_chunks();
    df
}

#[test]
fn a_ridge_learns_each_row_at_the_weight_the_rule_leaves_it() {
    let case = Case {
        model: json!({"type": "ewridge"}),
        more: json!({"min_weight": 45.0, "restart_after_step_back": 0.0}),
        open: open(),
        ranges: HALF_LIFE,
        fields: &["pred_y", "pred_z", "weight_sum"],
        given: &[],
    };
    check_in_order(&case, &restarted(260), "ewridge");
}

/// `kalman`'s log-likelihood and distance of a row are of the row at the
/// weight it was given, whatever it is learned at.
#[test]
fn kalmans_own_diagnostics_are_of_the_weight_given() {
    let case = Case {
        model: json!({"type": "kalman", "coef_half_life": 80.0,
                      "emit_loglik": true, "emit_mahal": true}),
        more: json!({"min_weight": 30.0, "restart_after_step_back": 0.0}),
        open: open(),
        ranges: HALF_LIFE,
        fields: &["pred_y", "pred_z", "weight_sum"],
        given: &["loglik_y", "loglik_z", "mahal_y", "mahal_z"],
    };
    check_in_order(&case, &restarted(260), "kalman");
}

/// Labels that come late and out of order: a row is judged and learned when
/// its label is known, by the fit of the rows learned by then, and one
/// learned after a later row counts, in the fit and in the ranges, for its
/// weight at its age.
#[test]
fn a_label_that_comes_late_is_judged_when_it_is_learned() {
    let df = stream(400, 5);
    // No step capped, so an age is a difference of two clocks.
    let more = json!({"min_weight": 45.0, "gap_cap": 1e6});
    let plain = spec(&json!({"type": "ewridge"}), &more);
    let free = spec(&json!({"type": "ewridge"}), &merged(&more, &open()));
    let option = json!({"label_clock": "k", "outlier_threshold": THRESHOLD});
    let judged = spec(&json!({"type": "ewridge"}), &merged(&more, &option));
    let mut hand = Hand::new(&plain, &free, HALF_LIFE);
    let names = ["pred_y", "pred_z"];
    let mut want: Vec<Vec<Option<f64>>> = vec![vec![]; names.len()];
    let (mut held, mut newest) = (Vec::<(f64, usize)>::new(), None::<f64>);
    let (mut late, mut late_far) = (0, 0);
    for i in 0..df.height() {
        let row = df.slice(i as i64, 1);
        let (t, w) = (number(&row, "t").unwrap(), number(&row, "w").unwrap());
        if w > 0.0 {
            // By label time, ties in the order of arrival.
            held.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let due = held.partition_point(|&(k, _)| k <= t);
            for (_, r) in held.drain(..due) {
                let row = df.slice(r as i64, 1);
                let (at, w) = (number(&row, "t").unwrap(), number(&row, "w").unwrap());
                let (d, age) = match newest {
                    Some(n) if at < n => (0.0, Some(n - at)),
                    Some(n) => (at - n, None),
                    None => (0.0, None),
                };
                let (g, f) = hand.judge(&row, d, age);
                late += usize::from(age.is_some());
                late_far += usize::from(age.is_some() && g * f < 1.0);
                let aged = age.map_or(w, |a| w * Decay::Halflife(HALF_LIFE).factor(a));
                let now = newest.map_or(at, |n| n.max(at));
                newest = Some(now);
                hand.learn(&with(
                    &row,
                    &[("w", reduced_weight(aged, g, f)), ("t", now)],
                ));
            }
            held.push((number(&row, "k").unwrap(), i));
        }
        let read = fields(hand.plain.predict(&row).unwrap());
        for (out, name) in want.iter_mut().zip(names) {
            out.push(number(&read, name));
        }
    }
    let mut bank = Bank::new(vec![judged]).unwrap();
    let got = fields(bank.fit_predict(&df).unwrap());
    assert_same(&got, &want, &names, "label_clock");
    assert_taken(&bank, hand.by_feature, hand.by_target, "label_clock");
    assert!(late > 20 && late_far > 2, "{late} {late_far}");
}

/// A bank whose stream holds no `ungated_spread`, as one saved before schema
/// 64: its spread folds the residuals of served predictions alone.
fn gated_spread(spec: &Spec) -> Bank {
    fn strip(v: &mut rmpv::Value, found: &mut usize) {
        match v {
            rmpv::Value::Map(m) => {
                let before = m.len();
                m.retain(|(k, _)| k.as_str() != Some("ungated_spread"));
                *found += before - m.len();
                m.iter_mut().for_each(|(_, v)| strip(v, found));
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(|v| strip(v, found)),
            _ => {}
        }
    }
    let mut fresh = Bank::new(vec![spec.clone()]).unwrap();
    let none = df!("t" => [0.0f64; 0], "a" => [0.0f64; 0], "y" => [0.0f64; 0]).unwrap();
    fresh.fit_predict(&none).unwrap();
    let bytes = fresh.save_bytes().unwrap();
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut found = 0;
    strip(&mut v, &mut found);
    assert_eq!(found, 1);
    let mut old = Vec::new();
    rmpv::encode::write_value(&mut old, &v).unwrap();
    // Edited on purpose, so sealed again (schema 71's checksum).
    let old = rheon_polars::reseal(&old);
    Bank::load_bytes(&old, Some(std::slice::from_ref(spec))).unwrap()
}

/// Under a window of clock units the rows a read is of are settled at the
/// row's stamp, after the weight before the row is read: a gap that leaves
/// the window fewer rows than `min_weight` withholds a prediction the weight
/// did not say would be withheld, and the row is still judged by it, when it
/// comes and when it is held for an `embargo`, and in a stream whose spread
/// does not read that prediction first.
#[test]
fn a_gap_that_empties_part_of_a_window_leaves_its_row_judged() {
    let n = 60;
    let mut r = lcg(11);
    let mut a: Vec<f64> = (0..n).map(|_| 2.0 * r() - 1.0).collect();
    // Row `far` comes 25 after the one before it, with 5 rows left in the
    // window, and between two of them, so that `isotonic` reads it. The last
    // row, of no target, releases it.
    let far = n - 2;
    a[far] = 0.5 * (a[far - 1] + a[far - 2]);
    let mut y: Vec<Option<f64>> = a
        .iter()
        .map(|a| Some(1.0 + 2.0 * a + 0.2 * (r() - 0.5)))
        .collect();
    y[far] = Some(1000.0);
    y[n - 1] = None;
    let t: Vec<f64> = (0..n)
        .map(|i| i as f64 + if i < far { 0.0 } else { 24.0 })
        .collect();
    let df = df!("t" => t, "a" => a, "y" => y).unwrap();
    for model in ["expectile", "isotonic", "knn_regressor", "krls"] {
        for (embargo, old) in [(None, false), (None, true), (Some(0.5), false)] {
            let what = format!("{model}, embargo {embargo:?}, old state {old}");
            let mut v = json!({
                "name": "m", "model": {"type": model, "window_size": 30.0}, "targets": ["y"],
                "features": ["a"], "clock": "t", "gap_cap": 100.0, "half_life": "inf",
                "min_weight": 10.0, "outlier_threshold": THRESHOLD, "outlier_features": false,
            });
            if model == "expectile" {
                v["model"]["expectile"] = json!(0.5);
            }
            if let Some(d) = embargo {
                v["embargo"] = json!(d);
            }
            let spec: Spec = serde_json::from_value(v).unwrap();
            let mut bank = if old {
                gated_spread(&spec)
            } else {
                Bank::new(vec![spec]).unwrap()
            };
            let far_rows =
                |bank: &Bank| number(&bank.summary(0, None).unwrap(), "outlier_rows_target");
            bank.fit_predict(&df.slice(0, far)).unwrap();
            assert_eq!(far_rows(&bank), Some(0.0), "{what}");
            let out = fields(bank.fit_predict(&df.slice(far as i64, 2)).unwrap());
            let served = number(&out.slice(0, 1), "pred_y");
            assert_eq!(served, None, "{what}");
            assert_eq!(far_rows(&bank), Some(1.0), "{what}");
        }
    }
}

/// A window whose snapshots have all left it is read as empty, though its
/// newest row has not left: it predicts nothing, not even what its prior
/// says, so the row is not judged by the prior.
#[test]
fn an_emptied_windows_prior_judges_no_row() {
    // Snapshots 8 apart in a window of 10, and rows a unit apart.
    let n = 60;
    let mut r = lcg(13);
    let a: Vec<f64> = (0..n).map(|_| 2.0 * r() - 1.0).collect();
    let y: Vec<f64> = a
        .iter()
        .map(|a| 1.0 + 2.0 * a + 0.2 * (r() - 0.5))
        .collect();
    let spec: Spec = serde_json::from_value(json!({
        "name": "m", "targets": ["y"], "features": ["a"], "clock": "t", "gap_cap": 100.0,
        "model": {"type": "ewridge", "window_size": 10.0, "snapshot_every": 8.0,
                  "coef_prior": "prior", "prior_weight": 5.0},
        "half_life": "inf", "min_weight": 0.0, "max_error_inflation": "inf",
        "outlier_threshold": THRESHOLD, "outlier_features": false,
    }))
    .unwrap();
    let mut emptied = 0;
    for last in 40..n {
        let mut t: Vec<f64> = (0..=last).map(|i| i as f64).collect();
        t[last] = t[last - 1] + 8.0;
        let mut y = y[..=last].to_vec();
        y[last] += 1000.0;
        let mut df = df!("t" => t, "a" => &a[..=last], "y" => y).unwrap();
        let said = Series::new("".into(), [1.0, 2.0]);
        df.with_column(Column::new("prior".into(), vec![said; last + 1]))
            .unwrap();
        let mut bank = Bank::new(vec![spec.clone()]).unwrap();
        let out = fields(bank.fit_predict(&df).unwrap()).slice(last as i64, 1);
        let read = number(&out, "pred_y").is_some();
        let far = number(&bank.summary(0, None).unwrap(), "outlier_rows_target");
        emptied += usize::from(!read);
        assert_eq!(
            far,
            Some(if read { 1.0 } else { 0.0 }),
            "last row {last}: {out:?}"
        );
    }
    assert!(emptied > 0, "no window emptied before its newest row left");
}

/// A label so late that its row's weight at its age is 0 teaches the fit
/// nothing, so it teaches the ranges nothing and nothing is taken from it,
/// though a window of a count of rows ages its ranges by the row.
#[test]
fn a_label_too_late_to_weigh_anything_is_not_judged() {
    let n = 80;
    let mut r = lcg(17);
    let a: Vec<f64> = (0..n).map(|_| 2.0 * r() - 1.0).collect();
    let mut y: Vec<f64> = a
        .iter()
        .map(|a| 1.0 + 2.0 * a + 0.2 * (r() - 0.5))
        .collect();
    // The first row's label comes 1200 half-lives after it.
    y[0] = 1000.0;
    let t: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                1200.0 + 0.01 * i as f64
            }
        })
        .collect();
    let mut k = t.clone();
    k[0] = 1200.7;
    let df = df!("t" => t, "k" => k, "a" => a, "y" => y).unwrap();
    for model in ["isotonic", "knn_regressor"] {
        let spec: Spec = serde_json::from_value(json!({
            "name": "m", "model": {"type": model, "window_rows": 50}, "targets": ["y"],
            "features": ["a"], "clock": "t", "label_clock": "k", "gap_cap": 1e6,
            "half_life": 1.0, "min_weight": 0.0, "outlier_threshold": THRESHOLD,
            "outlier_features": false,
        }))
        .unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        bank.fit_predict(&df).unwrap();
        let far = number(&bank.summary(0, None).unwrap(), "outlier_rows_target");
        assert_eq!(far, Some(0.0), "{model}");
    }
}
