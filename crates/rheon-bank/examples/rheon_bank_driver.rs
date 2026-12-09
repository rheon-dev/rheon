//! A Rust program that drives a bank through the plain columns, for the
//! Python tests that hold the two languages to the same bank
//! (`tests/test_rust_bank.py`): it reads a request as JSON, runs it, and
//! writes what each call returned and the state it ended with.
//!
//! ```text
//! cargo run -p rheon-bank --example rheon_bank_driver -- request.json
//! ```
//!
//! The request names the specs (the JSON Python's `json.dumps` writes of the
//! builders' dicts) or a state file to load, the calls to make, each with
//! its columns, and where to write the state and the outputs. A number goes
//! each way as its 64 bits, an unsigned integer, so every value, a `NaN`'s
//! payload included, crosses exactly; a missing value is `null`.
//!
//! A request may also name transforms run on each batch before the bank
//! sees it: `windows`, the configuration `with_windows` writes, whose run
//! each step feeds (or, with `windows_end`, finishes or settles) and whose
//! state is written to `windows_state`; and `ops`, the Fourier terms added
//! to each batch after it. Each step then reports the batch it fed the
//! bank, and a step whose batch has no rows calls the bank with none.

use std::path::PathBuf;

use rheon_bank::ops::{self, Period};
use rheon_bank::{Bank, Batch, Column, Data, Field, Spec, TimeUnit, Values, Windows};
use serde_json::{Value, json};

fn unit(text: &str) -> TimeUnit {
    match text {
        "ms" => TimeUnit::Milliseconds,
        "us" => TimeUnit::Microseconds,
        "ns" => TimeUnit::Nanoseconds,
        other => panic!("no time unit {other:?}"),
    }
}

/// One column's owned values, decoded from the request.
enum Owned {
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    Datetime(Vec<i64>, TimeUnit, Option<String>),
}

/// The values of `col`, a missing one decoded as 0 (or `""`) under the
/// mask it is given.
fn decode(col: &Value) -> (String, Owned, Option<Vec<bool>>) {
    let name = col["name"].as_str().unwrap().to_string();
    let raw = col["values"].as_array().unwrap();
    let valid: Vec<bool> = raw.iter().map(|v| !v.is_null()).collect();
    let mask = valid.iter().any(|v| !v).then_some(valid);
    let ints = || raw.iter().map(|v| v.as_i64().unwrap_or(0));
    let data = match col["type"].as_str().unwrap() {
        "f64" => Owned::F64(
            raw.iter()
                .map(|v| f64::from_bits(v.as_u64().unwrap_or(0)))
                .collect(),
        ),
        "i64" => Owned::I64(ints().collect()),
        "i32" => Owned::I32(ints().map(|v| i32::try_from(v).unwrap()).collect()),
        "bool" => Owned::Bool(raw.iter().map(|v| v.as_bool().unwrap_or(false)).collect()),
        "str" => Owned::Str(
            raw.iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect(),
        ),
        "datetime" => Owned::Datetime(
            ints().collect(),
            unit(col["unit"].as_str().unwrap()),
            col["tz"].as_str().map(str::to_string),
        ),
        other => panic!("no column type {other:?}"),
    };
    (name, data, mask)
}

fn batch(columns: &[Value], row_base: usize) -> Batch {
    let owned: Vec<_> = columns.iter().map(decode).collect();
    let strs: Vec<Vec<&str>> = owned
        .iter()
        .map(|(_, d, _)| match d {
            Owned::Str(v) => v.iter().map(String::as_str).collect(),
            _ => Vec::new(),
        })
        .collect();
    let cols: Vec<Column<'_>> = owned
        .iter()
        .zip(&strs)
        .map(|((name, d, mask), s)| {
            let data = match d {
                Owned::F64(v) => Data::F64(v),
                Owned::I64(v) => Data::I64(v),
                Owned::I32(v) => Data::I32(v),
                Owned::Bool(v) => Data::Bool(v),
                Owned::Str(_) => Data::Str(s),
                Owned::Datetime(v, u, tz) => Data::Datetime {
                    values: v,
                    unit: *u,
                    tz: tz.as_deref(),
                },
            };
            let c = Column::new(name, data);
            match mask {
                Some(m) => c.with_valid(m),
                None => c,
            }
        })
        .collect();
    Batch::new(&cols)
        .expect("the request's columns are a batch")
        .with_row_base(row_base)
}

/// Rows `lo..hi` of `f`, each `null` where it has no value: a number as its
/// bits, an integer as itself, a word as its text, a list as a list.
fn encode(f: &Field, lo: usize, hi: usize) -> Vec<Value> {
    (lo..hi)
        .map(|i| {
            if !f.is_valid(i) {
                return Value::Null;
            }
            match &f.values {
                Values::F64(v) => json!(v[i].to_bits()),
                Values::I64(v) => json!(v[i]),
                Values::U64(v) => json!(v[i]),
                Values::Bool(v) => json!(v[i]),
                Values::Str(_) | Values::Codes(_) => json!(f.text_at(i)),
                Values::List { offsets, items } => {
                    Value::Array(encode(items, offsets[i], offsets[i + 1]))
                }
                other => panic!("values {other:?}"),
            }
        })
        .collect()
}

/// `b` with the Fourier terms `op` names added: `{"op": "fourier", "clock",
/// "units" or "duration", "harmonics", "origin", "prefix"}` or `{"op":
/// "calendar_fourier", "clock", "every", "harmonics", "prefix"}`.
fn transform(b: &Batch, op: &Value) -> Batch {
    let clock = op["clock"].as_str().unwrap();
    let harmonics = op["harmonics"].as_u64().unwrap() as usize;
    let prefix = op["prefix"].as_str();
    match op["op"].as_str().unwrap() {
        "fourier" => {
            let period = match op["units"].as_i64() {
                Some(p) => Period::Units(p),
                None => Period::Duration(op["duration"].as_str().unwrap()),
            };
            ops::fourier(b, clock, period, harmonics, op["origin"].as_i64(), prefix).unwrap()
        }
        "calendar_fourier" => {
            ops::calendar_fourier(b, clock, op["every"].as_str().unwrap(), harmonics, prefix)
                .unwrap()
        }
        other => panic!("no op {other:?}"),
    }
}

fn main() {
    let path = PathBuf::from(std::env::args().nth(1).expect("a request file"));
    let request: Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).expect("a JSON request");
    let mut bank = match (&request["specs"], &request["state"]) {
        (Value::String(json), Value::Null) => {
            Bank::new(Spec::list_from_json(json).expect("the specs")).expect("a bank")
        }
        (Value::Null, Value::String(state)) => {
            Bank::load_bytes(&std::fs::read(state).unwrap(), None).expect("the state loads")
        }
        _ => panic!("a request names its specs or its state, not both"),
    };
    if let Some(n) = request["threads"].as_u64() {
        bank.set_threads(Some(n as usize)).unwrap();
    }
    let mut steps = Vec::new();
    let mut fed = Vec::new();
    let mut windows: Option<Windows> = None;
    let transforms = !request["windows"].is_null() || !request["ops"].is_null();
    for step in request["steps"].as_array().map_or(&[][..], Vec::as_slice) {
        let mut b = match step["windows_end"].as_str() {
            Some("finish") => windows.as_mut().unwrap().finish().unwrap(),
            Some("settle") => windows.as_mut().unwrap().settle().unwrap(),
            Some(other) => panic!("no windows_end {other:?}"),
            None => batch(
                step["columns"].as_array().unwrap(),
                step["row_base"].as_u64().unwrap_or(0) as usize,
            ),
        };
        if let (Some(config), None) = (request["windows"].as_str(), step["windows_end"].as_str()) {
            let w = windows.get_or_insert_with(|| Windows::new(config, &b).unwrap());
            b = w.feed(&b).unwrap();
        }
        for op in request["ops"].as_array().map_or(&[][..], Vec::as_slice) {
            b = transform(&b, op);
        }
        if transforms {
            let fields: Vec<Value> = b
                .fields()
                .unwrap()
                .iter()
                .map(|f| json!({"name": f.name, "values": encode(f, 0, f.len())}))
                .collect();
            fed.push(Value::Array(fields));
            if b.height() == 0 {
                steps.push(Value::Array(Vec::new()));
                continue;
            }
        }
        let out = match step["call"].as_str().unwrap() {
            "fit_predict" => bank.fit_predict(&b).unwrap(),
            "predict" => bank.predict(&b).unwrap(),
            "fit" => {
                bank.fit(&b).unwrap();
                Vec::new()
            }
            other => panic!("no call {other:?}"),
        };
        let specs: Vec<Value> = out
            .iter()
            .map(|o| {
                let fields: Vec<Value> = o
                    .fields()
                    .iter()
                    .map(|f| json!({"name": f.name, "values": encode(f, 0, f.len())}))
                    .collect();
                json!({"spec": o.spec(), "fields": fields})
            })
            .collect();
        steps.push(Value::Array(specs));
    }
    let fields: serde_json::Map<String, Value> = bank
        .specs()
        .iter()
        .map(|s| (s.name().to_string(), json!(s.output_fields())))
        .collect();
    if let Some(out_state) = request["out_state"].as_str() {
        std::fs::write(out_state, bank.save_bytes().unwrap()).unwrap();
    }
    if let (Some(path), Some(w)) = (request["windows_state"].as_str(), &windows) {
        std::fs::write(path, w.save_bytes().unwrap()).unwrap();
    }
    let report = json!({
        "steps": steps,
        "fed": fed,
        "output_fields": fields,
        "rows_fed": bank.rows_fed(),
    });
    std::fs::write(request["out"].as_str().unwrap(), report.to_string()).unwrap();
}
