//! Both sides of each line the plain columns draw: a missing value by mask
//! or by `NaN`, a mask of every row or of some, lengths that agree or not,
//! offsets that fit or not, a zone that is one or not, a clock's integer
//! width kept or changed, and the spec JSON's infinities, bare or quoted.

mod common;

use common::{Owned, Table, assert_outputs, lcg};
use rheon_bank::arrow::{ArrowBank, ArrowChunk, ArrowCol, Float64Array};
use rheon_bank::{Bank, Batch, Column, Data, ErrorKind, GroupKey, Spec, TimeUnit};
use rheon_codec::BankFiles;

fn spec(json: &str) -> Spec {
    Spec::from_json(json).unwrap()
}

fn frame_spec(json: &str) -> rheon_polars::Spec {
    serde_json::from_str(json).unwrap()
}

const AUDIT: &str =
    r#"{"name": "a", "model": {"type": "audit"}, "targets": ["y"], "features": ["x"]}"#;
const RIDGE: &str = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "half_life": 30.0, "min_weight": 2.0}"#;

/// `n` rows of `x` and `y`, with every seventh `x` missing: as `NaN`s with
/// no mask (`nan`), or as nulls under a mask.
fn missing_x(n: usize, nan: bool) -> Table {
    let mut r = lcg(3);
    let gone = |i: usize| i % 7 == 3;
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let v = r();
            if gone(i) && nan { f64::NAN } else { v }
        })
        .collect();
    let y: Vec<f64> = x.iter().map(|x| 2.0 * x.min(1.0) + 0.1 * r()).collect();
    let mask = (!nan).then(|| (0..n).map(|i| !gone(i)).collect());
    let mut t = Table::default();
    t.push("x", Owned::F64(x), mask)
        .push("y", Owned::F64(y), None);
    t
}

/// A missing value by mask is the frame's null, by `NaN` the frame's `NaN`:
/// each gives the frame path's state and outputs, and the two differ only
/// where an `audit` counts nulls and `NaN`s apart.
#[test]
fn a_mask_is_a_null_and_a_nan_is_a_nan() {
    let mut states = Vec::new();
    let mut preds = Vec::new();
    for nan in [true, false] {
        let t = missing_x(200, nan);
        let mut facade = Bank::new(vec![spec(AUDIT), spec(RIDGE)]).unwrap();
        let mut frame =
            rheon_polars::Bank::new(vec![frame_spec(AUDIT), frame_spec(RIDGE)]).unwrap();
        let got = facade.fit_predict(&t.batch()).unwrap();
        let want = frame.fit_predict(&t.frame()).unwrap();
        assert_outputs(&got, &want, &format!("nan {nan}"));
        let bytes = facade.save_bytes().unwrap();
        assert_eq!(bytes, frame.save_bytes().unwrap(), "nan {nan}");
        states.push(bytes);
        preds.push(got[1].clone());
    }
    assert_ne!(
        states[0], states[1],
        "the audit counts a null and a NaN apart"
    );
    assert_eq!(preds[0], preds[1], "every model takes either as missing");
}

/// A mask that marks every row present is no mask.
#[test]
fn a_mask_of_every_row_is_no_mask() {
    let x = [0.5, 1.5, 2.5];
    let all = [true; 3];
    let a = Batch::new(&[Column::f64("x", &x), Column::f64("y", &x)]).unwrap();
    let b = Batch::new(&[Column::f64("x", &x).with_valid(&all), Column::f64("y", &x)]).unwrap();
    let mut one = Bank::new(vec![spec(AUDIT)]).unwrap();
    let mut two = Bank::new(vec![spec(AUDIT)]).unwrap();
    assert_eq!(one.fit_predict(&a).unwrap(), two.fit_predict(&b).unwrap());
    assert_eq!(one.save_bytes().unwrap(), two.save_bytes().unwrap());
}

#[test]
fn lengths_that_disagree_are_refused_and_lengths_that_agree_are_not() {
    let x = [1.0, 2.0, 3.0];
    assert!(Batch::new(&[Column::f64("x", &x), Column::f64("y", &x)]).is_ok());
    let e = Batch::new(&[Column::f64("x", &x), Column::f64("y", &x[..2])]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Shape, "{e}");
    assert!(e.message().contains("\"y\" has 2 rows"), "{e}");
    let e = Batch::new(&[Column::f64("x", &x).with_valid(&[true, false])]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Shape, "{e}");
    assert!(e.message().contains("its mask has 2"), "{e}");
    let e = Batch::new(&[Column::f64("x", &x), Column::f64("x", &x)]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Duplicate, "{e}");
    assert_eq!(Batch::new(&[]).unwrap().height(), 0, "no columns, no rows");
}

#[test]
fn list_offsets_must_rise_from_zero_to_the_values() {
    let values = [1.0, 2.0, 3.0];
    let list = |offsets: &'static [usize]| {
        Batch::new(&[Column::new(
            "p",
            Data::ListF64 {
                offsets,
                values: &values,
            },
        )])
    };
    assert_eq!(
        list(&[0, 2, 2, 3]).unwrap().height(),
        3,
        "an empty list is a row"
    );
    let none = Batch::new(&[Column::new(
        "p",
        Data::ListF64 {
            offsets: &[0],
            values: &[],
        },
    )]);
    assert_eq!(none.unwrap().height(), 0, "no rows is the one offset 0");
    for bad in [
        &[][..],
        &[0][..],
        &[1, 2, 3][..],
        &[0, 2, 1, 3][..],
        &[0, 2][..],
        &[0, 4][..],
    ] {
        let e = list(bad).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Shape, "{bad:?}: {e}");
    }
}

#[test]
fn a_zone_must_be_a_time_zones_name() {
    let t = [0_i64, 1_000_000];
    for (tz, ok) in [
        (None, true),
        (Some("UTC"), true),
        (Some("Asia/Tokyo"), true),
        (Some("Mars/Base"), false),
    ] {
        let got = Batch::new(&[Column::datetime("t", &t, TimeUnit::Microseconds, tz)]);
        assert_eq!(got.is_ok(), ok, "{tz:?}");
        if let Err(e) = got {
            assert_eq!(e.kind(), ErrorKind::WrongType, "{e}");
        }
    }
}

const INT_CLOCK: &str = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "clock": "k", "gap_cap": 10.0, "half_life": 20.0, "emit_clocks": true}"#;

/// An integer clock keeps its width: the same width goes on, another is
/// refused, through the facade as through the frame path, with one message.
#[test]
fn an_integer_clock_keeps_its_width() {
    let x = [0.1, 0.2, 0.3];
    let k32 = [1_i32, 2, 3];
    let k32_next = [4_i32, 5, 6];
    let k64 = [4_i64, 5, 6];
    let mut facade = Bank::new(vec![spec(INT_CLOCK)]).unwrap();
    let mut frame = rheon_polars::Bank::new(vec![frame_spec(INT_CLOCK)]).unwrap();
    let mut t = Table::default();
    t.push("k", Owned::I32(k32.to_vec()), None)
        .push("x", Owned::F64(x.to_vec()), None)
        .push("y", Owned::F64(x.to_vec()), None);
    let out = facade.fit_predict(&t.batch()).unwrap();
    assert_outputs(&out, &frame.fit_predict(&t.frame()).unwrap(), "Int32");
    assert!(
        out[0]
            .fields()
            .iter()
            .any(|f| f.dtype == rheon_bank::DType::Int32)
    );

    let mut wide = t.clone();
    wide.cols[0].1 = Owned::I64(k64.to_vec());
    let e = facade.fit_predict(&wide.batch()).unwrap_err();
    let want = frame.fit_predict(&wide.frame()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused);
    assert_eq!(e.message(), want.to_string());

    let mut same = t.clone();
    same.cols[0].1 = Owned::I32(k32_next.to_vec());
    let out = facade.fit_predict(&same.batch()).unwrap();
    assert_outputs(
        &out,
        &frame.fit_predict(&same.frame()).unwrap(),
        "Int32 again",
    );
    assert_eq!(facade.save_bytes().unwrap(), frame.save_bytes().unwrap());
}

#[test]
fn a_bare_infinity_reads_as_the_word_inf_and_a_nan_is_refused() {
    let quoted = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
        "features": ["Infinity"], "half_life": "inf"}"#;
    let bare = quoted.replace("\"inf\"", "Infinity");
    assert_ne!(bare, quoted);
    let a = spec(quoted);
    let b = spec(&bare);
    assert_eq!(a, b);
    assert_eq!(b.output_fields(), a.output_fields());
    // The column named "Infinity" is that name still.
    assert!(
        b.to_json().contains(r#""features":["Infinity"]"#),
        "{}",
        b.to_json()
    );
    let nan = quoted.replace("\"inf\"", "NaN");
    assert_eq!(Spec::from_json(&nan).unwrap_err().kind(), ErrorKind::Spec);
    // A list, or one spec alone.
    assert_eq!(
        Spec::list_from_json(&format!("[{bare}, {AUDIT}]"))
            .unwrap()
            .len(),
        2
    );
    assert_eq!(Spec::list_from_json(&bare).unwrap(), vec![b]);
}

#[test]
fn a_spec_error_names_the_field_and_a_refused_parameter_names_the_spec() {
    let e = Spec::from_json(r#"{"name": "m", "model": {"type": "ewridge"}, "targets": "y"}"#)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Spec);
    assert!(e.message().starts_with("invalid spec: targets: "), "{e}");
    let e = Spec::from_json(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "half_life": -1.0}"#,
    )
    .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Spec);
    assert!(e.message().contains("\"m\""), "{e}");
}

/// Each refusal of a call is the frame path's, in kind and message.
#[test]
fn a_refused_call_says_what_the_frame_path_says() {
    let x = [1.0, 2.0];
    let words = ["a", "b"];
    let mut facade = Bank::new(vec![spec(RIDGE)]).unwrap();
    let e = facade
        .fit_predict(&Batch::new(&[Column::f64("x", &x)]).unwrap())
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::ColumnNotFound);
    assert!(
        e.message().starts_with("spec \"m\": target column \"y\""),
        "{e}"
    );
    let e = facade
        .fit_predict(&Batch::new(&[Column::str("x", &words), Column::f64("y", &x)]).unwrap())
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::WrongType, "{e}");
    let e = facade
        .fit_predict(
            &Batch::new(&[
                Column::f64("x", &x),
                Column::f64("y", &x),
                Column::f64("m", &x),
            ])
            .unwrap(),
        )
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Duplicate, "{e}");
    assert_eq!(
        facade.rows_fed(),
        0,
        "a refused batch leaves the bank as it was"
    );
    // And the bank goes on.
    facade
        .fit_predict(&Batch::new(&[Column::f64("x", &x), Column::f64("y", &x)]).unwrap())
        .unwrap();
    assert_eq!(facade.rows_fed(), 2);
}

#[test]
fn arguments_out_of_range_are_refused() {
    let mut bank = Bank::new(vec![spec(RIDGE)]).unwrap();
    assert_eq!(
        bank.set_threads(Some(0)).unwrap_err().kind(),
        ErrorKind::Argument
    );
    bank.set_threads(Some(1)).unwrap();
    assert_eq!(
        bank.drop_groups(&[], Some(1)).unwrap_err().kind(),
        ErrorKind::Argument
    );
    assert_eq!(bank.drop_groups(&[], Some(0)).unwrap(), 0);
    assert_eq!(Bank::new(vec![]).unwrap_err().kind(), ErrorKind::Spec);
    let bytes = bank.save_bytes().unwrap();
    let other = spec(AUDIT);
    let e = Bank::load_bytes(&bytes, Some(&[other])).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::State, "{e}");
    assert!(Bank::load_bytes(&bytes, Some(&bank.specs())).is_ok());
    assert_eq!(
        Bank::load_bytes(b"not a bank", None).unwrap_err().kind(),
        ErrorKind::State
    );
}

const GROUPED: &str = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "half_life": 30.0, "group": "g"}"#;

/// Dropping a group forgets it in both paths alike, and it starts cold.
#[test]
fn a_dropped_group_is_gone_and_starts_cold() {
    let mut r = lcg(5);
    let n = 60;
    let mut t = Table::default();
    let x: Vec<f64> = (0..n).map(|_| r()).collect();
    t.push(
        "g",
        Owned::I64((0..n as i64).map(|i| i % 3).collect()),
        None,
    )
    .push("x", Owned::F64(x.clone()), None)
    .push("y", Owned::F64(x.iter().map(|x| 1.0 + x).collect()), None);
    let mut facade = Bank::new(vec![spec(GROUPED)]).unwrap();
    let mut frame = rheon_polars::Bank::new(vec![frame_spec(GROUPED)]).unwrap();
    facade.fit_predict(&t.batch()).unwrap();
    frame.fit_predict(&t.frame()).unwrap();
    let keys: Vec<_> = facade.groups()[0].iter().map(|g| g.key.clone()).collect();
    assert_eq!(keys, ["0", "1", "2"].map(GroupKey::new));
    assert_eq!(facade.groups()[0][0].rows, 20);
    assert_eq!(facade.drop_groups(&[GroupKey::new("1")], None).unwrap(), 1);
    frame
        .drop_groups(&[rheon_polars::GroupKey(Some("1".into()))], None)
        .unwrap();
    assert_eq!(facade.groups()[0].len(), 2);
    assert_eq!(facade.save_bytes().unwrap(), frame.save_bytes().unwrap());
    let got = facade.fit_predict(&t.batch()).unwrap();
    assert_outputs(
        &got,
        &frame.fit_predict(&t.frame()).unwrap(),
        "after the drop",
    );
}

/// The Arrow calls give the plain calls' values: from the chunk a batch
/// makes, and from a chunk of arrays built by hand.
#[test]
fn the_arrow_calls_give_the_plain_calls_bits() {
    let t = missing_x(120, true);
    let mut plain = Bank::new(vec![spec(RIDGE), spec(AUDIT)]).unwrap();
    let mut arrow = Bank::new(vec![spec(RIDGE), spec(AUDIT)]).unwrap();
    let mut by_hand = Bank::new(vec![spec(RIDGE), spec(AUDIT)]).unwrap();
    let batch = t.batch();
    let want = plain.fit_predict(&batch).unwrap();
    let chunk = arrow.chunk(&batch).unwrap();
    assert_eq!(chunk.height(), 120);
    let got = arrow.fit_predict_arrow(&chunk).unwrap();
    let got: Vec<_> = got
        .iter()
        .zip(["m", "a"])
        .map(|(st, name)| rheon_bank::arrow::output(name, st).unwrap())
        .collect();
    assert_eq!(got, want);
    let (Owned::F64(x), Owned::F64(y)) = (&t.cols[0].1, &t.cols[1].1) else {
        unreachable!()
    };
    let chunk = ArrowChunk::new(
        x.len(),
        vec![
            ("x", ArrowCol::F64(Float64Array::from_vec(x.clone()))),
            ("y", ArrowCol::F64(Float64Array::from_vec(y.clone()))),
        ],
        vec!["x", "y"],
    )
    .unwrap();
    let got: Vec<_> = by_hand
        .fit_predict_arrow(&chunk)
        .unwrap()
        .iter()
        .zip(["m", "a"])
        .map(|(st, name)| rheon_bank::arrow::output(name, st).unwrap())
        .collect();
    assert_eq!(got, want);
    assert_eq!(plain.save_bytes().unwrap(), by_hand.save_bytes().unwrap());
    assert_eq!(plain.save_bytes().unwrap(), arrow.save_bytes().unwrap());
    let scored = arrow.predict_arrow(&chunk).unwrap();
    let scored = rheon_bank::arrow::output("m", &scored[0]).unwrap();
    assert_eq!(scored, plain.predict(&batch).unwrap()[0]);
    let e = ArrowChunk::new(
        3,
        vec![("x", ArrowCol::F64(Float64Array::from_vec(vec![1.0])))],
        vec!["x"],
    )
    .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Shape, "{e}");
}

const NANOS_CLOCK: &str = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "clock": "t", "gap_cap": "1h", "half_life": "10m", "emit_clocks": true}"#;

/// A chunk of raw Arrow arrays whose clock is `ArrowCol::Nanos`.
fn nanos_chunk(t: &[i64], x: &[f64]) -> ArrowChunk {
    use rheon_bank::arrow::Int64Array;
    ArrowChunk::new(
        t.len(),
        vec![
            ("t", ArrowCol::Nanos(Int64Array::from_vec(t.to_vec()))),
            ("x", ArrowCol::F64(Float64Array::from_vec(x.to_vec()))),
            (
                "y",
                ArrowCol::F64(Float64Array::from_vec(x.iter().map(|v| 2.0 * v).collect())),
            ),
        ],
        vec!["t", "x", "y"],
    )
    .unwrap()
}

/// A raw nanosecond clock is a naive `Datetime("ns")`: a bank fed only such
/// chunks writes its clock fields as those instants, the fields and the
/// state a `Batch` of a `Datetime("ns")` column gives. A bank that keeps
/// another clock type -- fed a `Batch` first, or loaded from a state --
/// writes them in that type still, as before.
#[test]
fn a_raw_nanosecond_clock_writes_its_clock_fields_as_instants() {
    let t: Vec<i64> = (0..6)
        .map(|i| 1_700_000_000_000_000_000 + i * 60_000_000_000)
        .collect();
    let x = [0.1, 0.4, 0.2, 0.9, 0.5, 0.3];
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
    let (first, then) = ((&t[..3], &x[..3]), (&t[3..], &x[3..]));

    // Raw chunks only.
    let mut raw = Bank::new(vec![spec(NANOS_CLOCK)]).unwrap();
    let a = rheon_bank::arrow::output(
        "m",
        &raw.fit_predict_arrow(&nanos_chunk(first.0, first.1))
            .unwrap()[0],
    )
    .unwrap();
    let b = rheon_bank::arrow::output(
        "m",
        &raw.fit_predict_arrow(&nanos_chunk(then.0, then.1)).unwrap()[0],
    )
    .unwrap();
    let scored = a.field("scored_clock").unwrap();
    assert_eq!(
        scored.dtype,
        rheon_bank::DType::Datetime {
            unit: TimeUnit::Nanoseconds,
            tz: None
        }
    );
    assert_eq!(scored.values, rheon_bank::Values::I64(t[..3].to_vec()));
    assert_eq!(scored.valid, None, "every row's clock is written");

    // The same rows as batches of a Datetime("ns") column.
    let batch = |lo: usize, hi: usize| {
        Batch::new(&[
            Column::datetime("t", &t[lo..hi], TimeUnit::Nanoseconds, None),
            Column::f64("x", &x[lo..hi]),
            Column::f64("y", &y[lo..hi]),
        ])
        .unwrap()
    };
    let mut plain = Bank::new(vec![spec(NANOS_CLOCK)]).unwrap();
    assert_eq!(plain.fit_predict(&batch(0, 3)).unwrap()[0], a);
    assert_eq!(plain.fit_predict(&batch(3, 6)).unwrap()[0], b);
    assert_eq!(raw.save_bytes().unwrap(), plain.save_bytes().unwrap());

    // A bank that keeps a microsecond, zoned clock keeps writing it so.
    let mut us = Bank::new(vec![spec(NANOS_CLOCK)]).unwrap();
    let t_us: Vec<i64> = t.iter().map(|v| v / 1_000).collect();
    us.fit_predict(
        &Batch::new(&[
            Column::datetime("t", &t_us[..3], TimeUnit::Microseconds, Some("UTC")),
            Column::f64("x", &x[..3]),
            Column::f64("y", &y[..3]),
        ])
        .unwrap(),
    )
    .unwrap();
    let mut loaded = Bank::load_bytes(&us.save_bytes().unwrap(), None).unwrap();
    let want = rheon_bank::DType::Datetime {
        unit: TimeUnit::Microseconds,
        tz: Some("UTC".into()),
    };
    for bank in [&mut us, &mut loaded] {
        let out = bank
            .fit_predict_arrow(&nanos_chunk(then.0, then.1))
            .unwrap();
        let out = rheon_bank::arrow::output("m", &out[0]).unwrap();
        let scored = out.field("scored_clock").unwrap();
        assert_eq!(scored.dtype, want);
        assert_eq!(scored.values, rheon_bank::Values::I64(t_us[3..].to_vec()));
    }
}

/// Review 584, P5-3: a raw Arrow chunk meets the clock rules a frame
/// meets, which live with the bank: plain-number clock parameters beside a
/// nanosecond clock, durations beside a number clock, and a bank that kept
/// a float clock then fed a nanosecond one are each refused, where they ran
/// with a half-life in seconds or in whatever the numbers were.
#[test]
fn a_raw_chunks_clock_meets_the_spec_s_clock_parameters() {
    let chunk = |clock: ArrowCol| {
        ArrowChunk::new(
            3,
            vec![
                ("t", clock),
                (
                    "x",
                    ArrowCol::F64(Float64Array::from_vec(vec![0.1, 0.2, 0.3])),
                ),
                (
                    "y",
                    ArrowCol::F64(Float64Array::from_vec(vec![1.0, 2.0, 3.0])),
                ),
            ],
            vec!["t", "x", "y"],
        )
        .unwrap()
    };
    let nanos = || {
        ArrowCol::Nanos(rheon_bank::arrow::Int64Array::from_vec(vec![
            0, 1_000, 2_000,
        ]))
    };
    let floats = || ArrowCol::F64(Float64Array::from_vec(vec![0.0, 1.0, 2.0]));
    let ints = || ArrowCol::I64(rheon_bank::arrow::Int64Array::from_vec(vec![0, 1, 2]));
    let with = |half_life: &str| {
        let gap_cap = if half_life.starts_with('"') {
            r#""1d""#
        } else {
            "1e9"
        };
        spec(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "half_life": {half_life},
                "gap_cap": {gap_cap}}}"#
        ))
    };
    let e = Bank::new(vec![with("20.0")])
        .unwrap()
        .fit_predict_arrow(&chunk(nanos()))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("a temporal clock, but half_life is a plain number"),
        "{e}"
    );
    for c in [floats(), ints()] {
        let e = Bank::new(vec![with(r#""10m""#)])
            .unwrap()
            .fit_predict_arrow(&chunk(c))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("half_life is a duration, but clock column"),
            "{e}"
        );
    }
    // Each is taken where the kinds agree.
    Bank::new(vec![with(r#""10m""#)])
        .unwrap()
        .fit_predict_arrow(&chunk(nanos()))
        .unwrap();
    // A bank that kept a float clock is refused a nanosecond one.
    let mut kept = Bank::new(vec![with("20.0")]).unwrap();
    kept.fit_predict_arrow(&chunk(floats())).unwrap();
    let e = kept
        .fit_predict_arrow(&chunk(nanos()))
        .unwrap_err()
        .to_string();
    assert!(e.contains("a temporal clock"), "{e}");
}

/// Review 584, P5-5: the crate writes a state to a path atomically, reads
/// it back, and reads and writes a pipeline checkpoint, whose bank stage
/// continues as the bank it was saved from.
#[test]
fn a_state_and_a_checkpoint_go_to_a_path_and_back() {
    let dir = std::env::temp_dir().join(format!("rheon-bank-p5-5-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let t = missing_x(120, true);
    let mut bank = Bank::new(vec![spec(RIDGE)]).unwrap();
    bank.fit_predict(&t.batch()).unwrap();
    let path = dir.join("state.rheon");
    bank.save(&path).unwrap();
    let loaded = Bank::load(&path, None).unwrap();
    assert_eq!(loaded.save_bytes().unwrap(), bank.save_bytes().unwrap());
    let state = bank.save_bytes().unwrap();
    let ck = dir.join("run.checkpoint");
    rheon_bank::checkpoint::save(&ck, &[("bank", &state)]).unwrap();
    let stages = rheon_bank::checkpoint::load(&std::fs::read(&ck).unwrap()).unwrap();
    assert_eq!(stages.len(), 1);
    assert_eq!(stages[0].name, "bank");
    let resumed = Bank::load_bytes(&stages[0].state, None).unwrap();
    assert_eq!(resumed.save_bytes().unwrap(), state);
    let e = Bank::load(&dir.join("missing"), None).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Io, "{e:?}");
    let e = Bank::load_bytes(&std::fs::read(&ck).unwrap(), None).unwrap_err();
    assert!(
        e.to_string().contains("rheon_bank::checkpoint::load"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
