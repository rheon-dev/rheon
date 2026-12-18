//! `kalman`'s fixed-lag smoother through the bank: `smooth_lag` builds it,
//! its fields carry what the model emitted (`smoothed_coef`,
//! `smoothed_se_coef`, each target's `smoothed_for`), the predictions are
//! the filter's to the bit, the output does not move with the chunking or
//! a save and load, the `min_weight` gate withholds the value describing a
//! row it withheld, the embargo places a released row's value on the row
//! that released it, and the settings are refused where they cannot hold.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::rheon_core::{ClockValue, Kalman, OnlineModel};
use rheon_polars::{AnyModel, Bank, Spec, build_models, output_index};

fn spec(model_rest: &str, rest: &str) -> Spec {
    let rest = if rest.contains("min_weight") {
        rest.to_string()
    } else {
        format!(r#", "min_weight": 0.0{rest}"#)
    };
    let rest = if rest.contains("clock") {
        format!(r#"{rest}, "gap_cap": 10"#)
    } else {
        rest
    };
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "kalman", "coef_half_life": 40{model_rest}}},
            "targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 200,
            "weight": "w"{rest}}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// SplitMix64 in `[0, 1)`.
fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` rows: two features, a drifting truth for `y` and `z`, a weight of 0
/// on about one row in ten and each target null on about one in ten, and
/// a clock `t` one unit a row with gaps of 2 and 3.
fn frame(n: usize, seed: u64) -> DataFrame {
    let mut r = rng(seed);
    let (mut b0, mut b1) = (1.0, -0.5);
    let mut t = 0.0;
    let mut cols: [Vec<Option<f64>>; 6] = Default::default();
    for _ in 0..n {
        b0 += 0.02 * (r() - 0.5);
        b1 += 0.02 * (r() - 0.5);
        t += [1.0, 1.0, 2.0, 1.0, 3.0][(r() * 5.0) as usize];
        let (x0, x1) = (r() * 2.0 - 1.0, r() * 3.0);
        let w = if r() < 0.1 { 0.0 } else { 0.5 + r() };
        let y = (r() > 0.1).then(|| b0 * x0 + b1 * x1 + 0.3 * (r() - 0.5));
        let z = (r() > 0.1).then(|| 2.0 - b1 * x0 + 0.3 * (r() - 0.5));
        for (c, v) in cols
            .iter_mut()
            .zip([Some(t), Some(x0), Some(x1), Some(w), y, z])
        {
            c.push(v);
        }
    }
    let [t, x0, x1, w, y, z] = cols;
    df!("t" => t, "x0" => x0, "x1" => x1, "w" => w, "y" => y, "z" => z).unwrap()
}

fn feed(bank: &mut Bank, df: &DataFrame, size: usize) -> DataFrame {
    let mut out: Option<DataFrame> = None;
    let mut start = 0;
    while start < df.height() {
        let piece = df.slice(start as i64, size);
        let got = DataFrame::new(piece.height(), bank.fit_predict(&piece).unwrap()).unwrap();
        match out.as_mut() {
            None => out = Some(got),
            Some(o) => {
                o.vstack_mut(&got).unwrap();
            }
        }
        start += size;
    }
    out.unwrap()
}

fn run(spec: &Spec, df: &DataFrame, size: usize) -> DataFrame {
    feed(&mut Bank::new(vec![spec.clone()]).unwrap(), df, size)
}

fn field(out: &DataFrame, name: &str) -> Series {
    out.column("m")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name(name)
        .unwrap()
}

fn lists(out: &DataFrame, name: &str) -> Vec<Option<Vec<f64>>> {
    let col = field(out, name);
    let list = col.list().unwrap();
    list.amortized_iter()
        .map(|v| v.map(|s| s.as_ref().f64().unwrap().into_no_null_iter().collect()))
        .collect()
}

fn bits(v: &[Option<Vec<f64>>]) -> Vec<Option<Vec<u64>>> {
    v.iter()
        .map(|o| o.as_ref().map(|l| l.iter().map(|x| x.to_bits()).collect()))
        .collect()
}

/// The fields come after `coef` and its standard errors, each target's
/// `smoothed_for` in the clock column's type; none without `smooth_lag`.
#[test]
fn the_fields_are_laid_out_after_coef() {
    let names = |s: &Spec| {
        output_index(s)
            .into_iter()
            .map(|f| f.field)
            .collect::<Vec<_>>()
    };
    let plain = names(&spec("", ""));
    assert!(!plain.iter().any(|n| n.starts_with("smoothed")));
    let s = spec(
        r#", "smooth_lag": 5, "emit_smoothed_se": true"#,
        r#", "emit_se_coef": true"#,
    );
    let got = names(&s);
    let at = got.iter().position(|n| n == "coef").unwrap();
    assert_eq!(
        got[at + 1..at + 6],
        [
            "se_coef",
            "smoothed_coef",
            "smoothed_se_coef",
            "smoothed_for_y",
            "smoothed_for_z"
        ]
    );
    let idx = output_index(&s);
    let f = idx.iter().find(|f| f.field == "smoothed_for_z").unwrap();
    assert_eq!(
        (f.dtype.as_str(), f.kind.as_str()),
        ("clock", "smoothed_for")
    );
    assert_eq!(f.target.as_deref(), Some("z"));
}

/// Every prediction and coefficient is the filter's to the bit with the
/// smoother on; the smoothed fields are the same in chunks of 1, 7, 333
/// and the whole frame; each row's value describes the target's
/// observation `L` before it, by the row's clock.
#[test]
fn the_smoother_rides_beside_the_filter_whatever_the_chunks() {
    let df = frame(1000, 496);
    let lag = 6;
    let on = spec(
        &format!(r#", "smooth_lag": {lag}, "emit_smoothed_se": true"#),
        r#", "clock": "t""#,
    );
    let off = spec("", r#", "clock": "t""#);
    let whole = run(&on, &df, 1000);
    let plain = run(&off, &df, 1000);
    for name in ["pred_y", "pred_z", "resid_y", "weight_sum"] {
        assert!(
            field(&whole, name).equals_missing(&field(&plain, name)),
            "{name}"
        );
    }
    assert_eq!(bits(&lists(&whole, "coef")), bits(&lists(&plain, "coef")));
    for size in [1, 7, 333] {
        let got = run(&on, &df, size);
        for name in ["smoothed_coef", "smoothed_se_coef"] {
            assert_eq!(
                bits(&lists(&got, name)),
                bits(&lists(&whole, name)),
                "{name} {size}"
            );
        }
        for t in ["y", "z"] {
            let name = format!("smoothed_for_{t}");
            assert!(
                field(&got, &name).equals_missing(&field(&whole, &name)),
                "{name} {size}"
            );
        }
    }
    // Each target's observations: rows of positive weight where it is present.
    let w: Vec<f64> = df
        .column("w")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let clock: Vec<f64> = df
        .column("t")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    for t in ["y", "z"] {
        let y = df.column(t).unwrap().f64().unwrap();
        let obs: Vec<usize> = (0..df.height())
            .filter(|&i| w[i] > 0.0 && y.get(i).is_some())
            .collect();
        let described = field(&whole, &format!("smoothed_for_{t}"));
        let described = described.f64().unwrap();
        for (n, &row) in obs.iter().enumerate() {
            let want = n.checked_sub(lag).map(|s| clock[obs[s]]);
            assert_eq!(described.get(row), want, "{t} row {row}");
        }
        let emitting: usize = described.iter().flatten().count();
        assert_eq!(emitting, obs.len() - lag);
    }
}

/// The bank's values are the model's, stepped by hand on the same rows
/// with the same labels (the row's index with no clock column).
#[test]
fn the_fields_are_what_the_model_emitted() {
    let df = frame(300, 4961);
    let s = spec(r#", "smooth_lag": 4, "emit_smoothed_se": true"#, "");
    let out = run(&s, &df, 300);
    let AnyModel::Kalman(model) = build_models(&s).unwrap().remove(0).1 else {
        panic!("a kalman")
    };
    let mut model: Kalman = *model;
    let col =
        |n: &str| -> Vec<Option<f64>> { df.column(n).unwrap().f64().unwrap().iter().collect() };
    let (x0, x1, w, y, z) = (col("x0"), col("x1"), col("w"), col("y"), col("z"));
    let got = lists(&out, "smoothed_coef");
    let got_se = lists(&out, "smoothed_se_coef");
    let mut emitted = 0;
    // A row of weight 0 the bank only scores, and with no clock column it
    // counts in no clock: the next row is one step on.
    let mut first = true;
    for i in 0..df.height() {
        if w[i] == Some(0.0) {
            assert!(got[i].is_none());
            continue;
        }
        let d = if first { 0.0 } else { 1.0 };
        first = false;
        model.label_next(ClockValue::F64(i as f64));
        model.step(
            &[x0[i].unwrap(), x1[i].unwrap()],
            &[y[i], z[i]],
            d,
            w[i].unwrap(),
        );
        let s = model.smoothed().unwrap();
        if !s.emitted.iter().any(|e| *e) {
            assert!(got[i].is_none(), "row {i}");
            continue;
        }
        emitted += 1;
        let row = got[i].as_ref().unwrap();
        let se = got_se[i].as_ref().unwrap();
        for (j, e) in s.emitted.iter().enumerate() {
            for c in 0..3 {
                let (want, at) = (s.coef[j * 3 + c], j * 3 + c);
                if *e {
                    assert_eq!(row[at].to_bits(), want.to_bits(), "row {i}");
                    let v = s.var[at];
                    assert!(v.is_nan() && se[at].is_nan() || se[at] == v.max(0.0).sqrt());
                } else {
                    assert!(row[at].is_nan());
                }
            }
        }
    }
    assert!(emitted > 200);
}

/// A bank saved mid-stream and loaded goes on to the same fields, to the
/// bit.
#[test]
fn a_bank_saved_mid_ring_goes_on_to_the_bit() {
    let df = frame(600, 4962);
    let s = spec(
        r#", "smooth_lag": 20, "emit_smoothed_se": true"#,
        r#", "clock": "t""#,
    );
    let whole = run(&s, &df, 600);
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    let first = feed(&mut bank, &df.slice(0, 257), 257);
    let bytes = bank.save_bytes().unwrap();
    let mut loaded = Bank::load_bytes(&bytes, Some(std::slice::from_ref(&s))).unwrap();
    let mut joined = first;
    joined
        .vstack_mut(&feed(&mut loaded, &df.slice(257, 343), 343))
        .unwrap();
    for name in ["smoothed_coef", "smoothed_se_coef"] {
        assert_eq!(
            bits(&lists(&joined, name)),
            bits(&lists(&whole, name)),
            "{name}"
        );
    }
    assert!(field(&joined, "smoothed_for_y").equals_missing(&field(&whole, "smoothed_for_y")));
}

/// `min_weight` withholds the early rows, and the smoothed values that
/// describe them are null in the list when their lags complete.
#[test]
fn the_min_weight_gate_withholds_the_value_describing_a_row_it_withheld() {
    let df = frame(200, 4963);
    let s = spec(
        r#", "smooth_lag": 3"#,
        r#", "clock": "t", "min_weight": 15.0"#,
    );
    let out = run(&s, &df, 200);
    let pred = field(&out, "pred_y");
    let described = field(&out, "smoothed_for_y");
    let clock = df.column("t").unwrap().f64().unwrap();
    let got = lists(&out, "smoothed_coef");
    let (mut held, mut stood) = (0, 0);
    for (i, d) in described.f64().unwrap().iter().enumerate() {
        let Some(d) = d else { continue };
        let row = (0..df.height()).find(|&r| clock.get(r) == Some(d)).unwrap();
        let withheld = pred.f64().unwrap().get(row).is_none();
        let ys = &got[i].as_ref().unwrap()[..3];
        assert_eq!(
            ys.iter().all(|v| v.is_nan()),
            withheld,
            "row {i} describes {row}"
        );
        if withheld {
            held += 1;
        } else {
            stood += 1;
        }
    }
    assert!(held > 0 && stood > 0, "{held} held, {stood} stood");
}

/// Under `embargo`, `smooth_lag` emits parallel list-typed smoothed fields
/// (`List(List(Float64))` for `smoothed_coef`/`smoothed_se_coef` and
/// `List(<clock>)` for each `smoothed_for_<t>`), holding every release's
/// emission on the releasing row (null when zero released rows emitted);
/// `label_clock` remains refused by `label_clock`'s own model rule.
#[test]
fn the_smoother_emits_list_columns_under_the_embargo() {
    let mut s = spec(
        r#", "smooth_lag": 4, "emit_smoothed_se": true"#,
        r#", "clock": "t", "embargo": 3"#,
    );
    s.check().unwrap();
    let idx = output_index(&s);
    let sc = idx.iter().find(|f| f.field == "smoothed_coef").unwrap();
    assert_eq!(sc.dtype, "list[list[f64]]");
    let sf = idx.iter().find(|f| f.field == "smoothed_for_y").unwrap();
    assert_eq!(
        (sf.dtype.as_str(), sf.kind.as_str()),
        ("list[clock]", "smoothed_for")
    );
    let out = run(&s, &frame(120, 4964), 120);
    let col = field(&out, "smoothed_for_y");
    assert_eq!(col.dtype(), &DataType::List(Box::new(DataType::Float64)));
    assert_eq!(
        field(&out, "smoothed_coef").dtype(),
        &DataType::List(Box::new(DataType::List(Box::new(DataType::Float64))))
    );
    let exploded: Vec<f64> = col
        .list()
        .unwrap()
        .explode(ExplodeOptions {
            empty_as_null: false,
            keep_nulls: false,
        })
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert!(exploded.len() > 50, "got {}", exploded.len());

    // `label_clock` is still refused by `check_label_clock`, not `check_smoother`.
    let mut s = spec(
        r#", "smooth_lag": 4"#,
        r#", "clock": "t", "label_clock": "lt""#,
    );
    let e = s.check().unwrap_err();
    assert!(e.contains("label_clock does not work with kalman"), "{e}");
    assert!(!e.contains("smooth_lag cannot be used with"), "{e}");
}

/// The settings are refused where they cannot hold, each saying why.
#[test]
fn the_smoothers_settings_are_refused_where_they_cannot_hold() {
    let refused = |model_rest: &str| {
        let mut s = spec(model_rest, "");
        s.check().unwrap_err()
    };
    let e = refused(r#", "smooth_lag": 0"#);
    assert!(e.contains("smooth_lag must be at least 1"), "{e}");
    let e = refused(r#", "emit_smoothed_se": true"#);
    assert!(
        e.contains("emit_smoothed_se is set, but neither smooth_lag nor smooth_span is"),
        "{e}"
    );
    let e = refused(r#", "max_state_bytes": 1000"#);
    assert!(
        e.contains("max_state_bytes is set, but neither smooth_lag nor smooth_span is"),
        "{e}"
    );
    let e = refused(r#", "smooth_lag": 3, "covariance_form": "square_root""#);
    assert!(e.contains("needs covariance_form=\"covariance\""), "{e}");
    let e = refused(r#", "smooth_lag": 3, "max_state_bytes": 0"#);
    assert!(e.contains("max_state_bytes must be above 0"), "{e}");
    // Two targets, three coefficients, the variances: about 1.2 KB a slot.
    let big = r#", "smooth_lag": 500, "emit_smoothed_se": true"#;
    let e = refused(big);
    let bytes = spec(big, "").smoother_bytes();
    assert!(bytes > 256 * 1024, "{bytes}");
    assert!(
        e.contains(&format!(
            "smooth_lag = 500 holds up to {bytes} bytes a group"
        )),
        "{e}"
    );
    assert!(e.contains("past max_state_bytes of 262144"), "{e}");
    let mut raised = spec(
        r#", "smooth_lag": 500, "emit_smoothed_se": true, "max_state_bytes": 2000000"#,
        "",
    );
    raised.check().unwrap();
}

/// The bank reads each group's last `L` observations from the state, the
/// ones whose lag no row has completed: per target, oldest first, the
/// newest the stream's last observation, by its clock; refused for a spec
/// without a smoother.
#[test]
fn the_bank_reads_the_last_observations_from_the_state() {
    let df = frame(300, 4965);
    let lag = 5;
    let s = spec(
        &format!(r#", "smooth_lag": {lag}, "emit_smoothed_se": true"#),
        r#", "clock": "t""#,
    );
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    feed(&mut bank, &df, 300);
    let tail = bank.smoothed_tail(0, None).unwrap();
    assert_eq!(tail.height(), 2 * lag);
    let names: Vec<&str> = tail.get_column_names().iter().map(|n| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "spec",
            "group",
            "instance",
            "half_life",
            "lam",
            "target",
            "smoothed_for",
            "withheld_reason",
            "smoothed_coef",
            "smoothed_se_coef"
        ]
    );
    let w: Vec<f64> = df
        .column("w")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let clock: Vec<f64> = df
        .column("t")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let targets = tail.column("target").unwrap().str().unwrap();
    let labels = tail.column("smoothed_for").unwrap().f64().unwrap();
    for t in ["y", "z"] {
        let y = df.column(t).unwrap().f64().unwrap();
        let obs: Vec<f64> = (0..df.height())
            .filter(|&i| w[i] > 0.0 && y.get(i).is_some())
            .map(|i| clock[i])
            .collect();
        let got: Vec<f64> = (0..tail.height())
            .filter(|&i| targets.get(i) == Some(t))
            .map(|i| labels.get(i).unwrap())
            .collect();
        assert_eq!(got, obs[obs.len() - lag..], "{t}");
    }
    let mut plain = Bank::new(vec![spec("", r#", "clock": "t""#)]).unwrap();
    feed(&mut plain, &df, 300);
    let e = plain.smoothed_tail(0, None).unwrap_err();
    assert!(e.contains("it has no fixed-lag smoother"), "{e}");
}

/// Review 584, P5-6: a loaded `kalman`'s smoother is held to the spec's
/// shape: a file whose spec says one lag, or no variances, and whose model
/// keeps another (a file edited and sealed again, or written by a build
/// whose spec-to-model mapping differed) is refused as damaged, where it
/// ran at the file's lag, or panicked at the first row that completed one.
#[test]
fn a_loaded_smoother_of_another_shape_is_refused() {
    let s = spec(r#", "smooth_lag": 4, "emit_smoothed_se": true"#, "");
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame(60, 9)).unwrap();
    let bytes = bank.save_bytes().unwrap();
    type Pairs = Vec<(rmpv::Value, rmpv::Value)>;
    let edited = |edit: &dyn Fn(&mut Pairs)| {
        let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let rmpv::Value::Map(top) = &mut v else {
            panic!("a map")
        };
        let (_, specs) = top
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("specs"))
            .expect("the specs");
        let rmpv::Value::Array(specs) = specs else {
            panic!("a list")
        };
        let rmpv::Value::Map(spec) = &mut specs[0] else {
            panic!("a map")
        };
        let (_, model) = spec
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("model"))
            .expect("the model");
        let rmpv::Value::Map(model) = model else {
            panic!("a map")
        };
        edit(model);
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        rheon_polars::reseal(&out)
    };
    // Loaded as saved: fine.
    Bank::load_bytes(&bytes, None).unwrap();
    let lag5 = edited(&|m| {
        for (k, v) in m.iter_mut() {
            if k.as_str() == Some("smooth_lag") {
                *v = rmpv::Value::from(5u64);
            }
        }
    });
    let no_se = edited(&|m| m.retain(|(k, _)| k.as_str() != Some("emit_smoothed_se")));
    for (what, file) in [("another lag", lag5), ("no variances", no_se)] {
        let e = Bank::load_bytes(&file, None)
            .err()
            .unwrap_or_else(|| panic!("{what}: loaded"));
        assert!(e.contains("does not have this spec's shape"), "{what}: {e}");
    }
}

/// Tiers 2–4 (`§6.7.4`): flat CSR buffers, split backward pass, and direct
/// `sp.closed` push stay bit-identical across single- and multi-target
/// `kalman` (`share_p`, `emit_smoothed_se`, `standardize`, gaps closing
/// `count > 1` observations) and `hmm` (`smooth_span` with/without `tvtp`),
/// both single-group (`ordered == true`) and interleaved multi-group
/// (`ordered == false`), and across chunking and `save_bytes`/`load_bytes`.
#[test]
fn smooth_span_multi_target_gaps_and_interleaved_groups_are_bit_identical() {
    let mut r = rng(4242);
    let n = 240usize;
    let mut g_col = Vec::with_capacity(n);
    let mut t_col = Vec::with_capacity(n);
    let mut x0 = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut tg = [0.0f64; 3];
    for row in 0..n {
        let gi = row % 3;
        // Inject periodic large gaps (6.0 > span 3.5, and 12.0 > gap_cap 10.0)
        // so a single row closes multiple open observations (`count > 1`) both
        // within a session and across a `clear_lags` gap.
        let step = if (row / 3) % 23 == 19 {
            12.0
        } else if (row / 3) % 11 == 9 {
            6.0
        } else {
            1.0
        };
        tg[gi] += step;
        g_col.push(match gi {
            0 => "g0",
            1 => "g1",
            _ => "g2",
        });
        t_col.push(tg[gi]);
        let a = r() * 2.0 - 1.0;
        let b = r() * 2.0 - 1.0;
        x0.push(a);
        x1.push(b);
        w.push(if row % 17 == 5 { 0.0 } else { 1.0 });
        y.push(if row % 19 == 7 {
            None
        } else {
            Some((gi as f64 + 1.0) * a - 0.5 * b + 0.1 * (r() - 0.5))
        });
        z.push(if row % 23 == 3 {
            None
        } else {
            Some(-0.4 * a + (gi as f64 + 0.5) * b + 0.1 * (r() - 0.5))
        });
    }
    let df = df!(
        "g" => g_col, "t" => t_col, "x0" => x0, "x1" => x1, "w" => w, "y" => y, "z" => z
    )
    .unwrap();

    let specs = vec![
        // Multi-target Kalman share_p=true, se=true, standardize=true
        serde_json::from_str::<Spec>(
            r#"{"name": "k_shared_std", "model": {"type": "kalman", "coef_half_life": 30,
                "share_p": true, "standardize": true, "smooth_span": 3.5, "emit_smoothed_se": true},
                "targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 50,
                "clock": "t", "gap_cap": 10, "weight": "w", "group": "g", "min_weight": 0.0, "coef_every": 1}"#,
        )
        .unwrap(),
        // Multi-target Kalman share_p=false, se=true, with embargo
        serde_json::from_str::<Spec>(
            r#"{"name": "k_sep_emb", "model": {"type": "kalman", "coef_half_life": 30,
                "share_p": false, "smooth_span": 3.5, "emit_smoothed_se": true},
                "targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 50,
                "clock": "t", "gap_cap": 10, "weight": "w", "group": "g", "embargo": 1.5,
                "min_weight": 0.0, "coef_every": 1}"#,
        )
        .unwrap(),
        // HMM smooth_span (no tvtp)
        serde_json::from_str::<Spec>(
            r#"{"name": "hmm_span", "model": {"type": "hmm", "n_components": 3, "precision_prior": 0.1,
                "smooth_span": 3.5, "seed": 7, "warm_rows": 12},
                "features": ["x0", "x1"], "half_life": 50, "clock": "t", "gap_cap": 10, "weight": "w",
                "group": "g", "min_weight": 0.0, "coef_every": 1}"#,
        )
        .unwrap(),
        // HMM smooth_span with tvtp
        serde_json::from_str::<Spec>(
            r#"{"name": "hmm_tvtp", "model": {"type": "hmm", "n_components": 3, "precision_prior": 0.1,
                "smooth_span": 3.5, "seed": 7, "warm_rows": 12, "exog_tvtp": "x0",
                "tvtp_coef": [[0,0,0,0,0,0,0,0,0],[0.2,-0.1,-0.1,-0.1,0.2,-0.1,-0.1,-0.1,0.2]]},
                "features": ["x0", "x1"], "half_life": 50, "clock": "t", "gap_cap": 10, "weight": "w",
                "group": "g", "min_weight": 0.0, "coef_every": 1}"#,
        )
        .unwrap(),
    ];

    // 1. Whole chunk vs small chunks (17 rows) + save/load mid-stream.
    let mut b_whole = Bank::new(specs.clone()).unwrap();
    let out_whole = DataFrame::new(df.height(), b_whole.fit_predict(&df).unwrap()).unwrap();
    let bytes_whole = b_whole.save_bytes().unwrap();

    let mut b_chunked = Bank::new(specs.clone()).unwrap();
    let mut parts: Vec<DataFrame> = Vec::new();
    let mut pos = 0usize;
    while pos < df.height() {
        let piece = df.slice(pos as i64, 17);
        let got = DataFrame::new(piece.height(), b_chunked.fit_predict(&piece).unwrap()).unwrap();
        parts.push(got);
        if pos == 102 {
            let saved = b_chunked.save_bytes().unwrap();
            b_chunked = Bank::load_bytes(&saved, None).unwrap();
        }
        pos += 17;
    }
    let mut out_chunked = parts[0].clone();
    for p in &parts[1..] {
        out_chunked.vstack_mut(p).unwrap();
    }
    out_chunked.rechunk_mut_par();

    for s in &specs {
        let a = out_whole.column(&s.name).unwrap();
        let b = out_chunked.column(&s.name).unwrap();
        if !a.equals_missing(b) {
            let sa = a.struct_().unwrap();
            let sb = b.struct_().unwrap();
            for (fa, fb) in sa
                .fields_as_series()
                .iter()
                .zip(sb.fields_as_series().iter())
            {
                if !fa.equals_missing(fb) {
                    panic!(
                        "spec {} field {} differs:\nwhole: {:?}\nchunked: {:?}",
                        s.name,
                        fa.name(),
                        fa.head(Some(25)),
                        fb.head(Some(25))
                    );
                }
            }
        }
    }
    assert!(
        out_whole.equals_missing(&out_chunked),
        "interleaved multi-group smooth_span must be bit-identical across chunking + save/load"
    );
    assert_eq!(
        bytes_whole,
        b_chunked.save_bytes().unwrap(),
        "saved state bytes must be bit-identical across chunking + save/load"
    );

    // 2. Interleaved multi-group output (`ordered == false`) matches single-group
    // runs (`ordered == true`) row-for-row to the bit, including `last_row`.
    let g_series = df.column("g").unwrap().str().unwrap();
    for gname in ["g0", "g1", "g2"] {
        let mask: BooleanChunked = g_series.iter().map(|v| v == Some(gname)).collect();
        let sub = df.filter(&mask).unwrap();
        let mut b_single = Bank::new(specs.clone()).unwrap();
        let out_single = DataFrame::new(sub.height(), b_single.fit_predict(&sub).unwrap()).unwrap();
        let out_from_multi = out_whole.filter(&mask).unwrap();
        assert!(
            out_single.equals_missing(&out_from_multi),
            "group {gname}: interleaved multi-group output must match single-group run to the bit"
        );
        // Reload and verify `last_row` round-trips cleanly through `LastRow::to_chunk`.
        let reloaded = Bank::load_bytes(&b_single.save_bytes().unwrap(), None).unwrap();
        for (si, s) in specs.iter().enumerate() {
            let (_keys, lr_col) = reloaded.last_row(si, None).unwrap();
            assert_eq!(
                lr_col.len(),
                1,
                "group {gname}, spec {}: last_row len",
                s.name
            );
            let single_last = out_single.slice((out_single.height() - 1) as i64, 1);
            assert!(
                single_last.column(&s.name).unwrap().equals_missing(&lr_col),
                "group {gname}, spec {}: last_row must match final output row to the bit",
                s.name
            );
        }
    }
}
