//! What the plain columns cost a call, against the Arrow calls, on one
//! thread: twelve banks, each fed 50 to 200 rows a call, as a live runner
//! polling a feed feeds them.
//!
//! ```text
//! cargo run --release -p rheon-bank --example facade_overhead [polls]
//! ```
//!
//! Each poll feeds the twelve banks one batch each, three ways, to three
//! copies of the banks, which stay equal (checked as it runs):
//!
//! - **plain**: a `Batch` built from the runner's `Vec`s, `fit_predict`,
//!   the output as plain vectors;
//! - **arrow from Vecs**: Arrow arrays built from the same `Vec`s, an
//!   `ArrowChunk`, `fit_predict_arrow`, the struct arrays as they come;
//! - **arrow prebuilt**: the arrays built before the clock starts, as a
//!   program that holds Arrow already has them.
//!
//! Each poll's time is the twelve calls'; the report is the median and the
//! 90th percentile over the polls, and the work the plain columns add to a
//! call: the batch, the chunk the bank reads built from it, and the output
//! read into plain vectors.

use std::time::{Duration, Instant};

use rheon_bank::arrow::{
    ArrowBank, ArrowChunk, ArrowCol, Float64Array, Int64Array, StructArray, Utf8ViewArray,
};
use rheon_bank::{Bank, Batch, Column, Spec, TimeUnit};

const BANKS: usize = 12;

/// A runner's bank: a few features, its groups keyed by a trip's id, a
/// `Datetime` clock, an embargo, a weight.
fn spec(i: usize) -> Spec {
    let features: Vec<String> = (0..2 + i % 4).map(|j| format!("\"x{j}\"")).collect();
    Spec::from_json(&format!(
        r#"{{"name": "b{i}", "model": {{"type": "{}"}}, "targets": ["y"],
            "features": [{}], "clock": "t", "half_life": "{}m", "gap_cap": "2h",
            "group": "trip", "embargo": "1m", "weight": "w", "min_weight": 3.0,
            "emit_sigma": true}}"#,
        if i % 3 == 2 { "rls" } else { "ewridge" },
        features.join(", "),
        5 + 5 * (i % 3),
    ))
    .unwrap()
}

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One poll's rows for one bank, as a runner holds them.
struct Rows {
    t: Vec<i64>,
    trip: Vec<String>,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    w: Vec<f64>,
}

fn rows(r: &mut impl FnMut() -> f64, poll: usize, n: usize) -> Rows {
    // Twenty seconds a poll, in nanoseconds; rows spread within it.
    let base = 1_700_000_000_000_000_000_i64 + poll as i64 * 20_000_000_000;
    let mut t: Vec<i64> = (0..n).map(|_| base + (r() * 2e10) as i64).collect();
    t.sort_unstable();
    let trip = (0..n)
        .map(|_| format!("trip-{}", (r() * 60.0) as u32))
        .collect();
    let x: Vec<Vec<f64>> = (0..5)
        .map(|_| (0..n).map(|_| r() * 2.0 - 1.0).collect())
        .collect();
    let y = (0..n)
        .map(|i| 1.0 + x[0][i] - 0.5 * x[1][i] + 0.2 * (r() - 0.5))
        .collect();
    let w = (0..n).map(|_| 0.5 + r()).collect();
    Rows { t, trip, x, y, w }
}

fn batch(rows: &Rows) -> Batch {
    let trip: Vec<&str> = rows.trip.iter().map(String::as_str).collect();
    let names: Vec<String> = (0..rows.x.len()).map(|j| format!("x{j}")).collect();
    let mut cols = vec![
        Column::datetime("t", &rows.t, TimeUnit::Nanoseconds, Some("UTC")),
        Column::str("trip", &trip),
        Column::f64("y", &rows.y),
        Column::f64("w", &rows.w),
    ];
    for (name, x) in names.iter().zip(&rows.x) {
        cols.push(Column::f64(name, x));
    }
    Batch::new(&cols).unwrap()
}

fn chunk(rows: &Rows) -> ArrowChunk {
    let mut cols = vec![
        (
            "t".to_string(),
            ArrowCol::Nanos(Int64Array::from_vec(rows.t.clone())),
        ),
        (
            "trip".to_string(),
            ArrowCol::Str(Utf8ViewArray::from_slice_values(&rows.trip)),
        ),
        (
            "y".to_string(),
            ArrowCol::F64(Float64Array::from_vec(rows.y.clone())),
        ),
        (
            "w".to_string(),
            ArrowCol::F64(Float64Array::from_vec(rows.w.clone())),
        ),
    ];
    for (j, x) in rows.x.iter().enumerate() {
        cols.push((
            format!("x{j}"),
            ArrowCol::F64(Float64Array::from_vec(x.clone())),
        ));
    }
    let names: Vec<String> = cols.iter().map(|(n, _)| n.clone()).collect();
    ArrowChunk::new(rows.t.len(), cols, names).unwrap()
}

fn quantile(v: &mut [Duration], q: f64) -> Duration {
    v.sort_unstable();
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn banks() -> Vec<Bank> {
    (0..BANKS)
        .map(|i| {
            let mut b = Bank::new(vec![spec(i)]).unwrap();
            b.set_threads(Some(1)).unwrap();
            b
        })
        .collect()
}

fn values(out: &[StructArray]) -> Vec<rheon_bank::Output> {
    out.iter()
        .map(|st| rheon_bank::arrow::output("", st).unwrap())
        .collect()
}

fn main() {
    let polls: usize = std::env::args()
        .nth(1)
        .map_or(400, |n| n.parse().expect("a count of polls"));
    let (mut plain, mut from_vecs, mut prebuilt) = (banks(), banks(), banks());
    let mut r = lcg(17);
    let (mut t_plain, mut t_vecs, mut t_pre) = (Vec::new(), Vec::new(), Vec::new());
    let (mut t_batch, mut t_chunk, mut t_out) = (vec![], vec![], vec![]);
    let mut total_rows = 0;
    for poll in 0..polls {
        let feeds: Vec<Rows> = (0..BANKS)
            .map(|_| {
                let n = 50 + (r() * 151.0) as usize;
                total_rows += n;
                rows(&mut r, poll, n)
            })
            .collect();
        let ready: Vec<ArrowChunk> = feeds.iter().map(chunk).collect();

        // The three paths in turn, each poll starting from another, so no
        // path is always the one that meets the poll's data first.
        let mut got_plain = Vec::with_capacity(BANKS);
        let mut got_vecs = Vec::with_capacity(BANKS);
        for path in (0..3).map(|k| (k + poll) % 3) {
            let start = Instant::now();
            match path {
                0 => {
                    for (bank, rows) in plain.iter_mut().zip(&feeds) {
                        got_plain.push(bank.fit_predict(&batch(rows)).unwrap());
                    }
                    t_plain.push(start.elapsed());
                }
                1 => {
                    for (bank, rows) in from_vecs.iter_mut().zip(&feeds) {
                        got_vecs.push(bank.fit_predict_arrow(&chunk(rows)).unwrap());
                    }
                    t_vecs.push(start.elapsed());
                }
                _ => {
                    for (bank, c) in prebuilt.iter_mut().zip(&ready) {
                        std::hint::black_box(bank.fit_predict_arrow(c).unwrap());
                    }
                    t_pre.push(start.elapsed());
                }
            }
        }

        // The plain call's parts, on a scratch copy of the first bank's
        // state, so the measured banks stay in step.
        if poll % 10 == 0 {
            let mut scratch = Bank::load_bytes(&plain[0].save_bytes().unwrap(), None).unwrap();
            scratch.set_threads(Some(1)).unwrap();
            let rows = rows(&mut lcg(poll as u64), poll + polls, 120);
            let s = Instant::now();
            let b = batch(&rows);
            t_batch.push(s.elapsed());
            let s = Instant::now();
            let c = scratch.chunk(&b).unwrap();
            t_chunk.push(s.elapsed());
            let out = scratch.fit_predict_arrow(&c).unwrap();
            let s = Instant::now();
            std::hint::black_box(values(&out));
            t_out.push(s.elapsed());
        }

        for (p, v) in got_plain.iter().zip(&got_vecs) {
            let v = values(v);
            for (a, b) in p.iter().zip(&v) {
                assert_eq!(a.fields(), b.fields(), "poll {poll}: the paths agree");
            }
        }
    }
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    let rows_per_call = total_rows as f64 / (polls * BANKS) as f64;
    println!(
        "{polls} polls of {BANKS} banks, {rows_per_call:.0} rows a call on average, one thread"
    );
    println!("per poll (12 calls), median / p90 in microseconds:");
    for (name, v) in [
        ("plain columns", &mut t_plain),
        ("arrow from Vecs", &mut t_vecs),
        ("arrow prebuilt", &mut t_pre),
    ] {
        let (m, p) = (quantile(v, 0.5), quantile(v, 0.9));
        println!("  {name:<16} {:>8.0} {:>8.0}", us(m), us(p));
    }
    let (m_plain, m_pre) = (quantile(&mut t_plain, 0.5), quantile(&mut t_pre, 0.5));
    println!(
        "plain over prebuilt arrow: {:.1} us a call ({:.0}%)",
        (us(m_plain) - us(m_pre)) / BANKS as f64,
        100.0 * (us(m_plain) / us(m_pre) - 1.0)
    );
    println!("the plain columns' own work in a call of 120 rows, median in microseconds:");
    for (name, v) in [
        ("batch", &mut t_batch),
        ("chunk", &mut t_chunk),
        ("output", &mut t_out),
    ] {
        println!("  {name:<16} {:>8.1}", us(quantile(v, 0.5)));
    }
}
