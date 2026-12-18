//! Every frozen bank state continues the same through the plain columns.
//!
//! `rheon-polars` freezes a bank's state for each family of models and
//! settings -- windows, formula targets, label clocks, held rows under an
//! embargo, closed groups, classifiers, change detectors, smoothers -- with
//! the input that follows it (`crates/rheon-polars/tests/state_fixtures/`,
//! the bytes and the input as hex). Each is loaded twice here, by the
//! facade and by the frame path; the input is scored and then learned
//! through both, and every output and the state saved after are held equal.
//! The fixtures are realistic states, part-way through a stream, of many
//! more kinds than one test could build, so this is also the test that the
//! facade reads every type of output field the bank writes.

mod common;

use rheon_codec::BankFiles;
use std::io::Cursor;
use std::path::PathBuf;

use common::{Owned, Table, assert_outputs};
use polars::prelude::{DataFrame, DataType, IpcReader, SerReader};
use rheon_bank::{Bank, TimeUnit};

fn unhex(text: &str) -> Vec<u8> {
    let clean: Vec<u8> = text.bytes().filter(u8::is_ascii_hexdigit).collect();
    clean
        .chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

/// The hex text of the string field `key` of a generated fixture file:
/// `key: "\` then lines of hex, each ending in `\`, then `"`.
fn hex_field(source: &str, key: &str) -> Option<Vec<u8>> {
    let at = source.find(&format!("\n    {key}: \""))?;
    let rest = &source[at..];
    let open = rest.find('"')? + 1;
    let close = open + rest[open..].find('"')?;
    Some(unhex(&rest[open..close].replace("\\\n", "")))
}

/// The current set of bank fixtures, by name: the bytes and the input.
fn fixtures() -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../rheon-polars/tests/state_fixtures");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("rheon-polars' fixtures") {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        if !path.is_file() || !name.starts_with("bank") {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let state = hex_field(&source, "state").expect("a state");
        let input = hex_field(&source, "input").expect("an input");
        out.push((name, state, input));
    }
    out.sort();
    out
}

fn unit(u: &polars::prelude::TimeUnit) -> TimeUnit {
    match u {
        polars::prelude::TimeUnit::Milliseconds => TimeUnit::Milliseconds,
        polars::prelude::TimeUnit::Microseconds => TimeUnit::Microseconds,
        polars::prelude::TimeUnit::Nanoseconds => TimeUnit::Nanoseconds,
    }
}

/// A frame's columns as owned plain columns, or the first dtype the plain
/// columns have no form for.
fn table(df: &DataFrame) -> Result<Table, String> {
    let mut t = Table::default();
    for c in df.columns() {
        let s = c.as_materialized_series().rechunk();
        let valid: Vec<bool> = s.is_not_null().iter().map(|v| v == Some(true)).collect();
        let mask = valid.iter().any(|v| !v).then_some(valid);
        macro_rules! prim {
            ($get:ident, $variant:ident, $zero:expr) => {
                Owned::$variant(
                    s.$get()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or($zero))
                        .collect(),
                )
            };
        }
        let data = match s.dtype() {
            DataType::Float64 => prim!(f64, F64, 0.0),
            DataType::Float32 => prim!(f32, F32, 0.0),
            DataType::Int64 => prim!(i64, I64, 0),
            DataType::Int32 => prim!(i32, I32, 0),
            DataType::Int16 => prim!(i16, I16, 0),
            DataType::Int8 => prim!(i8, I8, 0),
            DataType::UInt64 => prim!(u64, U64, 0),
            DataType::UInt32 => prim!(u32, U32, 0),
            DataType::UInt16 => prim!(u16, U16, 0),
            DataType::UInt8 => prim!(u8, U8, 0),
            DataType::Boolean => prim!(bool, Bool, false),
            DataType::String | DataType::Categorical(..) | DataType::Enum(..) => {
                let text = s.cast(&DataType::String).unwrap();
                Owned::Str(
                    text.str()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or("").to_string())
                        .collect(),
                )
            }
            DataType::Datetime(u, tz) => {
                let ints = s.to_physical_repr().into_owned();
                let v = ints.i64().unwrap().iter().map(|v| v.unwrap_or(0)).collect();
                Owned::Datetime(v, unit(u), tz.as_ref().map(|z| z.to_string()))
            }
            DataType::Date => {
                let ints = s.to_physical_repr().into_owned();
                Owned::Date(ints.i32().unwrap().iter().map(|v| v.unwrap_or(0)).collect())
            }
            DataType::Duration(u) => {
                let ints = s.to_physical_repr().into_owned();
                Owned::Duration(
                    ints.i64().unwrap().iter().map(|v| v.unwrap_or(0)).collect(),
                    unit(u),
                )
            }
            DataType::List(inner) if **inner == DataType::Float64 => {
                let l = s.list().unwrap();
                let (mut offsets, mut values) = (vec![0], Vec::new());
                for i in 0..s.len() {
                    if let Some(row) = l.get_as_series(i) {
                        values.extend(row.f64().unwrap().iter().map(|v| v.unwrap_or(f64::NAN)));
                    }
                    offsets.push(values.len());
                }
                Owned::ListF64(offsets, values)
            }
            other => return Err(format!("{}: {other:?}", s.name())),
        };
        t.push(s.name().as_str(), data, mask);
    }
    Ok(t)
}

#[test]
fn every_bank_fixture_continues_the_same_through_the_plain_columns() {
    let all = fixtures();
    assert!(all.len() >= 30, "found {} bank fixtures", all.len());
    let mut skipped = Vec::new();
    for (name, state, input) in &all {
        let df = IpcReader::new(Cursor::new(input.clone())).finish().unwrap();
        let t = match table(&df) {
            Ok(t) => t,
            Err(why) => {
                skipped.push(format!("{name} ({why})"));
                continue;
            }
        };
        let batch = t.batch();
        let mut facade = Bank::load_bytes(state, None).unwrap();
        let mut frame = rheon_polars::Bank::load_bytes(state, None).unwrap();

        // Scoring may be refused where learning is not (a formula target's
        // window that a scoring call cannot close): then both refuse.
        match (facade.predict(&batch), frame.predict(&df)) {
            (Ok(got), Ok(want)) => assert_outputs(&got, &want, &format!("{name}, predict")),
            (Err(a), Err(b)) => assert_eq!(a.message(), b.to_string(), "{name}, predict"),
            (a, b) => panic!("{name}, predict: {:?} against {:?}", a.err(), b.err()),
        }
        let got = facade.fit_predict(&batch).unwrap();
        let want = frame.fit_predict(&df).unwrap();
        assert_outputs(&got, &want, &format!("{name}, fit_predict"));
        assert_eq!(
            facade.save_bytes().unwrap(),
            frame.save_bytes().unwrap(),
            "{name}: the saved states"
        );
        assert_eq!(
            facade.take_notices(),
            frame.take_notices(),
            "{name}: notices"
        );
    }
    // A fixture whose input holds a column of a type no plain column has
    // (a struct, a column of nulls with no type) is passed over, and named
    // here: none today. A fixture added with such a column fails until it
    // is named, so the parity is never given up in silence (review 584,
    // P5-11).
    const PASSED_OVER: &[&str] = &[];
    assert_eq!(
        skipped,
        PASSED_OVER,
        "fixtures passed over ({} of {}); name each here with its reason",
        skipped.len(),
        all.len()
    );
}
