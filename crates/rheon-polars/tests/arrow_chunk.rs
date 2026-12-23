//! The bank fed as Arrow (docs/PLAN.md task 86).
//!
//! The point of the Arrow entry points is that a caller holding Arrow arrays
//! can feed the bank without building a `DataFrame` first. The golden suites
//! reach `fit_predict_arrow` only through the polars pair, which proves the
//! delegation but not the claim: these build a chunk by hand, from arrays
//! nothing in polars ever touched, and hold the result to what the same data
//! as a frame produces.

use polars::prelude::*;
use polars_arrow::array::{
    Float64Array, Int64Array, MutableBinaryViewArray, UInt64Array, Utf8ViewArray,
};
use rheon_codec::BankFiles;
use rheon_polars::{ArrowChunk, ArrowCol, Bank, Spec, chunk_from_frame};

fn spec() -> Spec {
    serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "ewridge", "ridge": 1e-6, "max_rows_between_solves": 1},
            "targets": ["y"],
            "features": ["x0", "x1"],
            "clock": "t",
            "half_life": 60.0,
            "gap_cap": 30.0,
            "weight": "w",
            "group": "g",
            "min_weight": 5.0
        }"#,
    )
    .unwrap()
}

/// The same numbers, held once, so the frame and the chunk cannot drift.
struct Data {
    g: Vec<&'static str>,
    t: Vec<f64>,
    x0: Vec<Option<f64>>,
    x1: Vec<f64>,
    y: Vec<Option<f64>>,
    w: Vec<f64>,
}

/// Two groups, nulls in a feature and in the target, a clock that advances
/// per group -- the shape the bank tests use elsewhere.
fn data(n: usize) -> Data {
    let mut s = 1234u64;
    let mut lcg = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut d = Data {
        g: Vec::new(),
        t: Vec::new(),
        x0: Vec::new(),
        x1: Vec::new(),
        y: Vec::new(),
        w: Vec::new(),
    };
    let mut clocks = [0.0f64, 0.0];
    for i in 0..n {
        let g = i % 2;
        d.g.push(if g == 0 { "g0" } else { "g1" });
        clocks[g] += 1.0 + lcg().abs() * 5.0;
        d.t.push(clocks[g]);
        let (a, b) = (lcg(), lcg());
        d.x0.push((i % 17 != 5).then_some(a));
        d.x1.push(b);
        d.y.push((i % 23 != 7).then_some(if g == 0 { 2.0 * a - b } else { -a } + 0.01 * lcg()));
        d.w.push(0.5 + lcg().abs());
    }
    d
}

fn frame(d: &Data) -> DataFrame {
    df!(
        "g" => d.g.clone(),
        "t" => d.t.clone(),
        "x0" => d.x0.clone(),
        "x1" => d.x1.clone(),
        "y" => d.y.clone(),
        "w" => d.w.clone(),
    )
    .unwrap()
}

fn text(vals: &[&str]) -> Utf8ViewArray {
    let mut b = MutableBinaryViewArray::<str>::with_capacity(vals.len());
    for v in vals {
        b.push(Some(*v));
    }
    b.into()
}

fn nums(vals: &[f64]) -> Float64Array {
    Float64Array::from_iter(vals.iter().map(|v| Some(*v)))
}

fn opt_nums(vals: &[Option<f64>]) -> Float64Array {
    Float64Array::from_iter(vals.iter().copied())
}

/// The chunk built by hand: no frame, no dtype inference, no cast.
fn chunk(d: &Data) -> ArrowChunk {
    let names: Vec<PlSmallStr> = ["g", "t", "x0", "x1", "y", "w"]
        .iter()
        .map(|s| (*s).into())
        .collect();
    let cols: Vec<(PlSmallStr, ArrowCol)> = vec![
        ("g".into(), ArrowCol::Str(text(&d.g))),
        ("t".into(), ArrowCol::F64(nums(&d.t))),
        ("x0".into(), ArrowCol::F64(opt_nums(&d.x0))),
        ("x1".into(), ArrowCol::F64(nums(&d.x1))),
        ("y".into(), ArrowCol::F64(opt_nums(&d.y))),
        ("w".into(), ArrowCol::F64(nums(&d.w))),
    ];
    ArrowChunk::new(d.t.len(), cols, names).unwrap()
}

/// Every struct array equals the struct column the frame path produced,
/// nulls included.
fn same(from_frame: &[Column], from_arrow: Vec<rheon_polars::StructArray>) {
    assert_eq!(from_frame.len(), from_arrow.len());
    assert!(!from_arrow.is_empty(), "the bank returned nothing");
    for (c, st) in from_frame.iter().zip(from_arrow) {
        let s = Series::from_arrow(c.name().clone(), Box::new(st)).unwrap();
        let want = c.as_materialized_series();
        assert_eq!(want.len(), s.len());
        assert!(
            want.equals_missing(&s),
            "the Arrow path and the frame path disagree on {:?}",
            c.name()
        );
    }
}

#[test]
fn a_hand_built_arrow_chunk_learns_what_the_same_frame_does() {
    let d = data(500);
    let mut by_frame = Bank::new(vec![spec()]).unwrap();
    let mut by_arrow = Bank::new(vec![spec()]).unwrap();
    let want = by_frame.fit_predict(&frame(&d)).unwrap();
    let got = by_arrow.fit_predict_arrow(&chunk(&d)).unwrap();
    same(&want, got);
}

#[test]
fn the_frame_path_is_the_arrow_path_behind_the_adapter() {
    let d = data(300);
    let df = frame(&d);
    let specs = vec![spec()];
    let mut direct = Bank::new(vec![spec()]).unwrap();
    let mut adapted = Bank::new(vec![spec()]).unwrap();
    let want = direct.fit_predict(&df).unwrap();
    let got = adapted
        .fit_predict_arrow(&chunk_from_frame(&df, &specs).unwrap())
        .unwrap();
    same(&want, got);
}

#[test]
fn predict_arrow_scores_what_predict_does() {
    let d = data(400);
    let df = frame(&d);
    // Two banks taught identically, then scored down the two paths.
    let mut by_frame = Bank::new(vec![spec()]).unwrap();
    let mut by_arrow = Bank::new(vec![spec()]).unwrap();
    by_frame.fit_predict(&df).unwrap();
    by_arrow.fit_predict_arrow(&chunk(&d)).unwrap();
    let want = by_frame.predict(&df).unwrap();
    let got = by_arrow.predict_arrow(&chunk(&d)).unwrap();
    same(&want, got);
}

/// A chunk whose columns disagree about how many rows there are is refused
/// when it is built, not read half-way through.
#[test]
fn a_ragged_chunk_is_refused() {
    let d = data(20);
    let cols: Vec<(PlSmallStr, ArrowCol)> = vec![
        ("t".into(), ArrowCol::F64(nums(&d.t))),
        ("x0".into(), ArrowCol::F64(nums(&d.x1[..5]))),
    ];
    let names: Vec<PlSmallStr> = ["t", "x0"].iter().map(|s| (*s).into()).collect();
    let err = ArrowChunk::new(d.t.len(), cols, names).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("x0"), "{text}");
    assert!(text.contains("rows"), "{text}");
}

/// A column that is given must be listed: `names` is what decides whether a
/// column a scoring call may leave out is absent, so one left out of it would
/// silently score as missing (review 2026-09-17, B1).
#[test]
fn a_column_given_but_unlisted_is_refused() {
    let cols = vec![("y", ArrowCol::F64(nums(&[1.0, 2.0])))];
    let err = ArrowChunk::new(2, cols, Vec::<&str>::new()).unwrap_err();
    assert!(err.to_string().contains("not listed in names"), "{err}");
}

/// `has` answers for every column the source listed, read or not, and for
/// no other: it is what decides that a column a scoring call may leave out
/// is absent.
#[test]
fn has_knows_every_listed_column_and_no_other() {
    let cols = vec![("y", ArrowCol::F64(nums(&[1.0, 2.0])))];
    let chunk = ArrowChunk::new(2, cols, vec!["y", "unread"]).unwrap();
    assert!(chunk.has("y"));
    assert!(
        chunk.has("unread"),
        "listed, though no array was given for it"
    );
    assert!(!chunk.has("absent"));
}

/// The same name twice in the same form is a caller's mistake, and the first
/// winning silently is the worst outcome of it (review 2026-09-17, B2).
#[test]
fn a_name_given_twice_in_one_form_is_refused() {
    let cols = vec![
        ("x0", ArrowCol::F64(nums(&[1.0, 2.0]))),
        ("x0", ArrowCol::F64(nums(&[9.0, 9.0]))),
    ];
    let err = ArrowChunk::new(2, cols, vec!["x0"]).unwrap_err();
    assert!(err.to_string().contains("given twice as a number"), "{err}");
}

/// ... but one name in two forms is the design: one spec's feature is
/// another's group key, and each reads the form it wants.
#[test]
fn a_name_may_appear_as_a_number_and_as_a_key() {
    let cols = vec![
        ("k", ArrowCol::F64(nums(&[1.0, 2.0]))),
        (
            "k",
            ArrowCol::I64(Int64Array::from_iter([Some(1i64), Some(2)])),
        ),
    ];
    let chunk = ArrowChunk::new(2, cols, vec!["k"]).unwrap();
    assert!(chunk.f64(&spec(), "feature", "k").is_ok());
    assert!(chunk.key(&spec(), "group", "k").unwrap().is_integer());
}

/// A column present in a form the role does not read is named as such, not
/// reported "not found" beside a list that includes it (review 2026-09-17, B3).
/// A clock given as text: an integer array is an integer clock since task
/// 200 (`an_integer_array_is_an_integer_clock`).
#[test]
fn a_column_in_the_wrong_form_is_named_as_such() {
    let d = data(20);
    let t: Vec<String> = d.t.iter().map(|v| v.to_string()).collect();
    let t: Vec<&str> = t.iter().map(String::as_str).collect();
    let cols = vec![
        ("g", ArrowCol::Str(text(&d.g))),
        ("t", ArrowCol::Str(text(&t))),
        ("x0", ArrowCol::F64(opt_nums(&d.x0))),
        ("x1", ArrowCol::F64(nums(&d.x1))),
        ("y", ArrowCol::F64(opt_nums(&d.y))),
        ("w", ArrowCol::F64(nums(&d.w))),
    ];
    let chunk = ArrowChunk::new(d.t.len(), cols, vec!["g", "t", "x0", "x1", "y", "w"]).unwrap();
    let err = Bank::new(vec![spec()])
        .unwrap()
        .fit_predict_arrow(&chunk)
        .unwrap_err();
    // A column of the wrong type, by its kind (task 355).
    assert!(rheon_polars::is_wrong_type(&err), "{err}");
    let err = err.to_string();
    assert!(err.contains("clock column \"t\" is given as text"), "{err}");
    assert!(err.contains("read as a number"), "{err}");
    assert!(!err.contains("not found"), "{err}");
}

/// Task 200: a clock given as an integer array is an integer clock, held
/// as its integers: a hand-built chunk of epoch nanoseconds near 1.79e18,
/// where a double resolves 256, learns what the same frame with an `Int64`
/// clock does, and the clock fields come out as `Int64`, exact. An
/// unsigned array is one too, its values past an `i64` refused by row.
#[test]
fn an_integer_array_is_an_integer_clock() {
    const T0: i64 = 1_790_000_000_000_000_000;
    let d = data(300);
    let ticks: Vec<i64> = d.t.iter().map(|v| T0 + (*v * 7.0) as i64).collect();
    let mut df = frame(&d);
    df.with_column(Series::new("t".into(), ticks.clone()).into())
        .unwrap();
    let names = vec!["g", "t", "x0", "x1", "y", "w"];
    let cols = |t: ArrowCol| {
        vec![
            ("g", ArrowCol::Str(text(&d.g))),
            ("t", t),
            ("x0", ArrowCol::F64(opt_nums(&d.x0))),
            ("x1", ArrowCol::F64(nums(&d.x1))),
            ("y", ArrowCol::F64(opt_nums(&d.y))),
            ("w", ArrowCol::F64(nums(&d.w))),
        ]
    };
    let signed = ArrowChunk::new(
        d.t.len(),
        cols(ArrowCol::I64(Int64Array::from_iter(
            ticks.iter().map(|v| Some(*v)),
        ))),
        names.clone(),
    )
    .unwrap();
    let spec = |emit: bool| {
        let mut s = spec();
        s.emit_clocks = emit;
        s
    };
    let want = Bank::new(vec![spec(true)])
        .unwrap()
        .fit_predict(&df)
        .unwrap();
    let got = Bank::new(vec![spec(true)])
        .unwrap()
        .fit_predict_arrow(&signed)
        .unwrap();
    let scored = got[0].values()[got[0]
        .fields()
        .iter()
        .position(|f| f.name == "scored_clock")
        .unwrap()]
    .clone();
    assert_eq!(
        scored.dtype(),
        &polars_arrow::datatypes::ArrowDataType::Int64
    );
    same(&want, got);
    let unsigned = |v: Vec<u64>| {
        ArrowChunk::new(
            v.len(),
            cols(ArrowCol::U64(UInt64Array::from_iter(
                v.into_iter().map(Some),
            ))),
            names.clone(),
        )
        .unwrap()
    };
    let fine: Vec<u64> = ticks.iter().map(|v| *v as u64).collect();
    let got = Bank::new(vec![spec(false)])
        .unwrap()
        .fit_predict_arrow(&unsigned(fine.clone()))
        .unwrap();
    let want = Bank::new(vec![spec(false)])
        .unwrap()
        .fit_predict(&df)
        .unwrap();
    same(&want, got);
    let mut past = fine;
    past[5] = 1 << 63;
    let err = Bank::new(vec![spec(false)])
        .unwrap()
        .fit_predict_arrow(&unsigned(past))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("clock column \"t\" has the value 9223372036854775808 at row 5"),
        "{err}"
    );
}

/// The chunk with the group key in a given form; everything else as `chunk`.
fn chunk_keyed(d: &Data, key: ArrowCol) -> ArrowChunk {
    let cols = vec![
        ("g", key),
        ("t", ArrowCol::F64(nums(&d.t))),
        ("x0", ArrowCol::F64(opt_nums(&d.x0))),
        ("x1", ArrowCol::F64(nums(&d.x1))),
        ("y", ArrowCol::F64(opt_nums(&d.y))),
        ("w", ArrowCol::F64(nums(&d.w))),
    ];
    ArrowChunk::new(d.t.len(), cols, vec!["g", "t", "x0", "x1", "y", "w"]).unwrap()
}

/// An integer key built by hand takes the `I64` arm of `group_indices`, which
/// the polars path reaches only through the adapter's cast; the two must bucket
/// and order alike (review 2026-09-17, T7).
#[test]
fn an_i64_key_built_by_hand_matches_the_frame_path() {
    let d = data(300);
    let ints: Vec<i64> = d.g.iter().map(|g| i64::from(*g != "g0")).collect();
    let mut df = frame(&d);
    df.with_column(Column::new("g".into(), ints.clone()))
        .unwrap();
    let want = Bank::new(vec![spec()]).unwrap().fit_predict(&df).unwrap();
    let key = ArrowCol::I64(Int64Array::from_iter(ints.iter().map(|v| Some(*v))));
    let got = Bank::new(vec![spec()])
        .unwrap()
        .fit_predict_arrow(&chunk_keyed(&d, key))
        .unwrap();
    same(&want, got);
}

#[test]
fn a_u64_key_built_by_hand_matches_the_frame_path() {
    let d = data(300);
    let ints: Vec<u64> = d.g.iter().map(|g| u64::from(*g != "g0")).collect();
    let mut df = frame(&d);
    df.with_column(Column::new("g".into(), ints.clone()))
        .unwrap();
    let want = Bank::new(vec![spec()]).unwrap().fit_predict(&df).unwrap();
    let key = ArrowCol::U64(UInt64Array::from_iter(ints.iter().map(|v| Some(*v))));
    let got = Bank::new(vec![spec()])
        .unwrap()
        .fit_predict_arrow(&chunk_keyed(&d, key))
        .unwrap();
    same(&want, got);
}

/// Task 257 (c): a feature column only features read is kept in the type
/// the frame holds it in -- here `Float32` with nulls and `Int32` -- and
/// widened as each run is copied into rows; one another role reads too (a
/// `Float32` weight that is also a feature) is cast once to `Float64` and
/// shared. Either way the bank learns, to the bit, what it learns from the
/// same frame cast to `Float64` first, and a role other than a feature that
/// meets the kept form names it.
#[test]
fn a_feature_in_its_own_type_learns_what_its_cast_does() {
    let spec: Spec = {
        let mut v: serde_json::Value = serde_json::to_value(spec()).unwrap();
        v["features"] = serde_json::json!(["x0", "x1", "w"]);
        serde_json::from_value(v).unwrap()
    };
    let d = data(600);
    let native = frame(&d)
        .lazy()
        .with_columns([
            col("x0").cast(DataType::Float32),
            (col("x1") * lit(1000.0)).cast(DataType::Int32).alias("x1"),
            col("w").cast(DataType::Float32),
        ])
        .collect()
        .unwrap();
    let widened = native
        .clone()
        .lazy()
        .with_columns([
            col("x0").cast(DataType::Float64),
            col("x1").cast(DataType::Float64),
            col("w").cast(DataType::Float64),
        ])
        .collect()
        .unwrap();
    let specs = vec![spec.clone()];
    let chunk = chunk_from_frame(&native, &specs).unwrap();
    assert!(chunk.feature(&spec, "x0").is_ok() && chunk.feature(&spec, "w").is_ok());
    assert!(
        chunk.f64(&spec, "weight", "w").is_ok(),
        "the shared column is Float64"
    );
    let err = chunk.f64(&spec, "target", "x0").unwrap_err();
    assert!(rheon_polars::is_wrong_type(&err), "{err}");
    let err = err.to_string();
    assert!(
        err.contains("is given as Float32 numbers, which only a feature reads"),
        "{err}"
    );
    let err = chunk.f64(&spec, "target", "x1").unwrap_err().to_string();
    assert!(err.contains("given as Int32 numbers"), "{err}");
    for chunk_rows in [600, 97] {
        let mut a = Bank::new(vec![spec.clone()]).unwrap();
        let mut b = Bank::new(vec![spec.clone()]).unwrap();
        for off in (0..600).step_by(chunk_rows) {
            let want = b
                .fit_predict(&widened.slice(off as i64, chunk_rows))
                .unwrap();
            let got = a
                .fit_predict(&native.slice(off as i64, chunk_rows))
                .unwrap();
            assert_eq!(want.len(), got.len());
            for (w, g) in want.iter().zip(&got) {
                assert!(
                    w.as_materialized_series()
                        .equals_missing(g.as_materialized_series()),
                    "{:?} differs",
                    w.name()
                );
            }
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }
}

/// A bank a refused chunk broke says so first at the Arrow entry points,
/// as the frame pair does, whatever else is wrong with the next chunk: here
/// a clock of another number type, which a sound bank refuses by name
/// (review 2026-11-23, BANK-10 (1)). The bank breaks as `window_budget`
/// refuses part-way through a chunk it has begun to learn: a drift reset
/// leaves the window's prepass short of the ring it fills.
#[test]
fn a_broken_bank_says_so_first_at_the_arrow_entry_points() {
    let spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "ewridge", "window_size": 50.0, "snapshot_every": 1,
                      "window_budget": {"refuse": 0.001}},
            "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 10.0,
            "half_life": 1e9, "min_weight": 0.0,
            "emit_drift": true, "drift_threshold": 5.0, "drift_action": "reset"
        }"#,
    )
    .unwrap();
    let n = 300;
    let x: Vec<f64> = (0..n)
        .map(|i| ((i * 37) % 101) as f64 / 50.0 - 1.0)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| 2.0 * x + 0.1 * (((i * 13) % 7) as f64 - 3.0))
        .collect();
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let df = df!("t" => &t, "x0" => &x, "y" => &y).unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    bank.fit_predict(&df.head(Some(1))).unwrap();
    let e = bank
        .fit_predict(&df.slice(1, n - 1))
        .unwrap_err()
        .to_string();
    assert!(e.contains("window_budget"), "{e}");
    // the next chunk's clock an integer, where the bank kept a float
    let ints: Vec<i64> = (0..4).map(|i| 1000 + i).collect();
    let next = df!("t" => &ints, "x0" => &x[..4], "y" => &y[..4]).unwrap();
    let chunk = chunk_from_frame(&next, bank.specs()).unwrap();
    for (what, got) in [
        (
            "fit_predict_arrow",
            bank.fit_predict_arrow(&chunk).map(|_| ()),
        ),
        ("predict_arrow", bank.predict_arrow(&chunk).map(|_| ())),
        ("fit_predict", bank.fit_predict(&next).map(|_| ())),
        ("predict", bank.predict(&next).map(|_| ())),
    ] {
        let e = got.unwrap_err().to_string();
        assert!(e.contains("cannot go on"), "{what}: {e}");
    }
}

/// Review 2026-11-23, BANK-12: `ArrowCol::Num` (`Float32` / integer arrays)
/// must be recognized by `ArrowCol::is(Form::Number)` and `ArrowChunk::series`
/// so `Bank::fit_predict_arrow` works when a formula target reads a `Float32`
/// or integer column held in `ArrowCol::Num`.
#[test]
fn a_num_column_in_an_arrow_chunk_feeds_a_formula_target() {
    use polars_arrow::array::{Float32Array, Int32Array};
    use rheon_polars::NumArray;

    let spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": [{
                "name": "ahead",
                "formula": ["rewm_mean", ["col", "p"], {"half_life": 2.0, "window_size": 2.0}]
            }],
            "features": ["p", "k"],
            "clock": "t",
            "gap_cap": 10.0,
            "embargo": 2.0,
            "half_life": 10.0,
            "min_weight": 1.0
        }"#,
    )
    .unwrap();
    let t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let p_f32 = [10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0];
    let k_i32 = [1i32, 2, 3, 4, 5, 6];
    let df = df!(
        "t" => &t,
        "p" => &p_f32,
        "k" => &k_i32,
    )
    .unwrap();
    let chunk = ArrowChunk::new(
        t.len(),
        vec![
            ("t", ArrowCol::F64(nums(&t))),
            (
                "p",
                ArrowCol::Num(NumArray::F32(Float32Array::from_slice(p_f32))),
            ),
            (
                "k",
                ArrowCol::Num(NumArray::I32(Int32Array::from_slice(k_i32))),
            ),
        ],
        vec!["t", "p", "k"],
    )
    .unwrap();
    let want = Bank::new(vec![spec.clone()])
        .unwrap()
        .fit_predict(&df)
        .unwrap();
    let got = Bank::new(vec![spec])
        .unwrap()
        .fit_predict_arrow(&chunk)
        .unwrap();
    same(&want, got);
}

/// The type each Arrow clock form stands for, where the chunk names no
/// dtype: nanoseconds a naive `Datetime("ns")`, integers their width, a
/// float none; and a dtype the chunk names wins over the form (PLAN 591:
/// the nanoseconds were `None`, so a bank fed only Arrow chunks wrote a
/// temporal clock's fields as nulls).
#[test]
fn an_arrow_clock_form_names_its_type() {
    let ns = || ArrowCol::Nanos(Int64Array::from_vec(vec![1, 2]));
    let one = |col: ArrowCol| ArrowChunk::new(2, vec![("t", col)], vec!["t"]).unwrap();
    assert_eq!(
        one(ns()).clock_dtype("t"),
        Some(DataType::Datetime(TimeUnit::Nanoseconds, None))
    );
    assert_eq!(
        one(ArrowCol::I64(Int64Array::from_vec(vec![1, 2]))).clock_dtype("t"),
        Some(DataType::Int64)
    );
    assert_eq!(
        one(ArrowCol::U64(UInt64Array::from_vec(vec![1, 2]))).clock_dtype("t"),
        Some(DataType::UInt64)
    );
    assert_eq!(one(ArrowCol::F64(nums(&[1.0, 2.0]))).clock_dtype("t"), None);
    assert_eq!(
        one(ns()).clock_dtype("x"),
        None,
        "a column the chunk has not got"
    );
    let named = one(ns()).with_clock_dtypes(vec![(
        "t".into(),
        DataType::Datetime(TimeUnit::Microseconds, None),
    )]);
    assert_eq!(
        named.clock_dtype("t"),
        Some(DataType::Datetime(TimeUnit::Microseconds, None))
    );
}

/// A `tobit`'s limit columns beside a bracket, in a frame whose columns are
/// in several chunks and of another number type, and in groups that come
/// interleaved: the rows learned and the output are the one-chunk
/// `Float64` frame's. The bracket's fill asked for the limits as one
/// `Float64` array, where the adapter holds a column a row carries in the
/// source's chunks and type, and refused both frames. A limit column the
/// frame has not got is still named by its own role.
#[test]
fn a_brackets_limit_columns_are_read_in_the_form_the_frame_holds_them() {
    let spec: Spec = serde_json::from_str(
        r#"{
            "name": "m",
            "model": {"type": "tobit", "left_column": "lo_lim", "right_column": "hi_lim"},
            "targets": [{"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
            "features": ["x"],
            "group": "g",
            "half_life": 100.0,
            "min_weight": 2.0
        }"#,
    )
    .unwrap();
    let n = 240;
    let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.7).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + x[i as usize] + (f64::from(i) * 1.9).cos())
        .collect();
    let lo: Vec<f64> = y.iter().map(|v| v.floor()).collect();
    let hi: Vec<f64> = lo.iter().map(|v| v + 1.0).collect();
    // Each row's own limits, some of them crossed and some null.
    let left: Vec<Option<f32>> = (0..n)
        .map(|i| (i % 11 != 3).then(|| [-1.0, 0.0, 1.0, 5.0][i as usize % 4]))
        .collect();
    let right: Vec<i32> = (0..n).map(|i| 2 + i % 3).collect();
    let g: Vec<i64> = (0..n).map(|i| i64::from(i % 5 % 2)).collect();
    let held = df!(
        "x" => &x, "lo" => &lo, "hi" => &hi, "lo_lim" => &left, "hi_lim" => &right, "g" => &g
    )
    .unwrap();
    let mut whole = held.clone();
    for c in ["lo_lim", "hi_lim"] {
        let s = held.column(c).unwrap().cast(&DataType::Float64).unwrap();
        whole.with_column(s).unwrap();
    }
    let run = |df: &DataFrame| {
        let mut bank = Bank::new(vec![spec.clone()]).unwrap();
        let out = bank.fit_predict(df).unwrap();
        (out[0].as_materialized_series().rechunk(), bank)
    };
    let cut = |df: &DataFrame| {
        let mut out = df.slice(0, 7);
        for at in (7..df.height()).step_by(7) {
            out.vstack_mut(&df.slice(at as i64, 7)).unwrap();
        }
        assert!(out.column("lo_lim").unwrap().n_chunks() > 30);
        out
    };
    let (want, bank) = run(&whole);
    let pred = want.struct_().unwrap().field_by_name("pred_y").unwrap();
    assert!(pred.len() - pred.null_count() >= 100, "{pred:?}");
    let want_rows = bank.summary(0, None).unwrap();
    for df in [held.clone(), cut(&held), cut(&whole)] {
        let (got, bank) = run(&df);
        assert!(want.equals_missing(&got));
        assert_eq!(
            format!("{want_rows:?}"),
            format!("{:?}", bank.summary(0, None).unwrap())
        );
    }
    let why = Bank::new(vec![spec.clone()])
        .unwrap()
        .fit_predict(&held.drop("lo_lim").unwrap())
        .unwrap_err()
        .to_string();
    assert!(why.contains("left_column column \"lo_lim\""), "{why}");
}
