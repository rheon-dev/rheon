//! A live runner's poll through `rheon-bank` (docs/PLAN.md task 591): twelve
//! banks of one spec each, every one fed 50 to 200 rows a call on one
//! thread, through the plain columns (`poll_plain_12`) and through Arrow
//! arrays built before the count (`poll_arrow_12`). The two cases feed the
//! same rows to banks in the same state, so the difference between their
//! counts is what the plain columns add to a call: the batch built from
//! the runner's vectors, the chunk the bank reads built from it, and the
//! output read into plain vectors. The banks' specs and rows are those of
//! the crate's `facade_overhead` example.

use rheon_bank::arrow::{
    ArrowBank, ArrowChunk, ArrowCol, Float64Array, Int64Array, StructArray, Utf8ViewArray,
};
use rheon_bank::{Bank, Batch, Column, Output, Spec, TimeUnit};

/// The two poll cases.
pub const POLL_CASES: &[&str] = &["poll_plain_12", "poll_arrow_12"];

/// The banks a poll feeds.
pub const BANKS: usize = 12;

/// Polls of warm-up before the counted block, outside the count: past
/// `min_weight` and the first solves of the busiest groups.
pub const WARM_POLLS: usize = 20;

/// Polls in the counted block.
pub const POLLS: usize = 2;

/// Bank `i`'s spec: `ewridge` or `rls` on 2 to 5 features, its groups keyed
/// by a trip's id, a `Datetime` clock, an embargo, a weight.
pub fn poll_spec(i: usize) -> Spec {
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
    .expect("a poll spec")
}

/// One bank's rows of one poll, as a runner holds them.
pub struct PollRows {
    pub t: Vec<i64>,
    pub trip: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub w: Vec<f64>,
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

/// Every bank's rows of `polls` polls, from a fixed seed: 50 to 200 rows a
/// bank a poll, twenty seconds of a clock a poll, sixty trips.
pub fn poll_rows(polls: usize) -> Vec<Vec<PollRows>> {
    let mut r = lcg(17);
    (0..polls)
        .map(|poll| {
            (0..BANKS)
                .map(|_| {
                    let n = 50 + (r() * 151.0) as usize;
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
                    PollRows { t, trip, x, y, w }
                })
                .collect()
        })
        .collect()
}

/// The rows as a batch of plain columns: what a plain-column call builds.
pub fn poll_batch(rows: &PollRows) -> Batch {
    let trip: Vec<&str> = rows.trip.iter().map(String::as_str).collect();
    let names: Vec<String> = (0..rows.x.len()).map(|j| format!("x{j}")).collect();
    let mut cols = vec![
        Column::datetime("t", &rows.t, TimeUnit::Nanoseconds, None),
        Column::str("trip", &trip),
        Column::f64("y", &rows.y),
        Column::f64("w", &rows.w),
    ];
    for (name, x) in names.iter().zip(&rows.x) {
        cols.push(Column::f64(name, x));
    }
    Batch::new(&cols).expect("a poll batch")
}

/// The rows as Arrow arrays, the clock as nanoseconds.
pub fn poll_chunk(rows: &PollRows) -> ArrowChunk {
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
    ArrowChunk::new(rows.t.len(), cols, names).expect("a poll chunk")
}

/// A poll case, warmed up: the banks, and the counted block's rows in the
/// form the case feeds them.
pub struct PollRun {
    pub banks: Vec<Bank>,
    plain: bool,
    rows: Vec<Vec<PollRows>>,
    chunks: Vec<Vec<ArrowChunk>>,
}

/// What a counted block returns, so its drop falls outside the count.
pub enum PollOut {
    Plain(Vec<Vec<Output>>),
    Arrow(Vec<Vec<StructArray>>),
}

/// The setup of a poll case: the twelve banks on a pool of one thread, the
/// process default's when that has one thread, as under the bench, fed
/// [`WARM_POLLS`] polls through the plain columns.
pub fn poll_setup(id: &str) -> PollRun {
    assert!(POLL_CASES.contains(&id), "no poll case {id:?}");
    rheon_polars::pool().unwrap_or_else(|e| panic!("{id}: {e}"));
    let mut rows = poll_rows(WARM_POLLS + POLLS);
    let block = rows.split_off(WARM_POLLS);
    let mut banks: Vec<Bank> = (0..BANKS)
        .map(|i| {
            let mut b = Bank::new(vec![poll_spec(i)]).unwrap_or_else(|e| panic!("{id}: {e}"));
            b.set_threads(Some(1))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            b
        })
        .collect();
    for poll in &rows {
        for (bank, r) in banks.iter_mut().zip(poll) {
            bank.fit_predict(&poll_batch(r))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
        }
    }
    let plain = id == "poll_plain_12";
    let chunks = if plain {
        Vec::new()
    } else {
        block
            .iter()
            .map(|poll| poll.iter().map(poll_chunk).collect())
            .collect()
    };
    PollRun {
        banks,
        plain,
        rows: block,
        chunks,
    }
}

/// The counted block of a poll case: [`POLLS`] polls of the twelve banks,
/// each call a plain-column `fit_predict` from the runner's vectors, or a
/// `fit_predict_arrow` of arrays built before the count.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn rheon_budget_poll_rows(run: &mut PollRun) -> PollOut {
    if run.plain {
        PollOut::Plain(
            run.rows
                .iter()
                .map(|poll| {
                    run.banks
                        .iter_mut()
                        .zip(poll)
                        .flat_map(|(bank, r)| {
                            bank.fit_predict(&poll_batch(r))
                                .unwrap_or_else(|e| panic!("{e}"))
                        })
                        .collect()
                })
                .collect(),
        )
    } else {
        PollOut::Arrow(
            run.chunks
                .iter()
                .map(|poll| {
                    run.banks
                        .iter_mut()
                        .zip(poll)
                        .flat_map(|(bank, c)| {
                            bank.fit_predict_arrow(c).unwrap_or_else(|e| panic!("{e}"))
                        })
                        .collect()
                })
                .collect(),
        )
    }
}
