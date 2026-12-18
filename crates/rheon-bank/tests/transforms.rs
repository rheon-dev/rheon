//! The transforms through the plain columns: `Windows` (the Python
//! package's `with_windows`) against the frame path the Python call runs,
//! to the bit and to the byte, with a bank fed its columns; and the Fourier
//! terms (`ops::fourier`, `ops::calendar_fourier`) against their definitions.
//! `tests/test_rust_bank.py` holds both against the Python package itself.

mod common;

use common::{Owned, Table, assert_field, assert_outputs, lcg};
use rheon_bank::ops::{self, Period};
use rheon_bank::{Bank, Batch, Column, Data, ErrorKind, Spec, TimeUnit, Windows};
use rheon_codec::{BankFiles, WindowsFiles};

/// The formulas, as the Python package writes their trees: a mean looking
/// back, one looking ahead, a daily profile and the deviation from the
/// mean across the groups at each stamp.
const CONFIG: &str = r#"{"formulas": [
  {"name": "m", "tree": ["ewm_mean", ["col", "x"], {"closed": "right", "half_life": "10m", "min_samples": 1}]},
  {"name": "fwd", "tree": ["rewm_mean", ["col", "x"], {"closed": "right", "half_life": "5m", "min_samples": 1, "window_size": "20m"}]},
  {"name": "prof", "tree": ["ewm_profile", ["col", "x"], {"closed": "right", "half_life": "7d", "harmonics": 2, "min_samples": 1, "period": "1d", "stat": "mean"}]},
  {"name": "dev", "tree": ["-", ["col", "x"], ["cross_mean", ["col", "x"], {"closed": "right"}]]}
 ], "clock": "t", "group": "g", "gap_cap": "1h"}"#;

/// A bank on the windows' columns.
const SPEC: &str = r#"{"name": "ridge", "model": {"type": "ewridge", "ridge": 1e-6},
  "targets": ["fwd"], "features": ["m", "prof", "dev"], "clock": "t", "group": "g",
  "half_life": "1h", "gap_cap": "2h", "min_weight": 3.0}"#;

/// `n` rows of four groups on a New York clock in microseconds, from
/// 2024-03-09 (a day before the clocks went forward), each stamp shared by
/// one to four groups, with a daily season and nulls in `x`.
fn stream(n: usize, seed: u64) -> Table {
    let mut r = lcg(seed);
    let mut t = 1_709_960_400_000_000_i64;
    let (mut ts, mut g, mut x, mut ok) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut i = 0;
    while ts.len() < n {
        t += [30, 60, 90, 180][(r() * 4.0) as usize] * 1_000_000;
        let k = 1 + (r() * 4.0) as usize;
        for s in ["a", "b", "c", "d"].iter().take(k) {
            let hour = (t / 3_600_000_000) as f64;
            ts.push(t);
            g.push((*s).to_string());
            x.push((hour * std::f64::consts::TAU / 24.0).sin() + 0.3 * (r() - 0.5));
            ok.push(i % 41 != 17);
            i += 1;
        }
    }
    ts.truncate(n);
    g.truncate(n);
    x.truncate(n);
    ok.truncate(n);
    let mut table = Table::default();
    table
        .push(
            "t",
            Owned::Datetime(ts, TimeUnit::Microseconds, Some("America/New_York".into())),
            None,
        )
        .push("g", Owned::Str(g), None)
        .push("x", Owned::F64(x), Some(ok));
    table
}

/// Where a stream may be cut for a state to resume: after a row whose
/// next row is at a later stamp.
fn cut_near(table: &Table, at: usize) -> usize {
    let Owned::Datetime(ts, ..) = &table.cols[0].1 else {
        unreachable!()
    };
    (at..ts.len()).find(|&i| ts[i] > ts[i - 1]).unwrap()
}

/// Every window column of a run fed `table` in batches of `sizes` in
/// turn, through the facade and through the frame path, held equal batch
/// by batch; each output fed on to a bank both ways, whose states are held
/// equal byte for byte. Returns the facade's output batches.
fn run_both(table: &Table, sizes: &[usize]) -> Vec<Batch> {
    let config: rheon_polars::WindowsConfig = serde_json::from_str(CONFIG).unwrap();
    let mut facade = Windows::new(CONFIG, &table.slice(0, 0).batch()).unwrap();
    let mut frame =
        rheon_polars::WindowsRun::new(config, &table.slice(0, 0).frame().schema().clone()).unwrap();
    let mut bank = Bank::new(vec![Spec::from_json(SPEC).unwrap()]).unwrap();
    let mut frame_bank =
        rheon_polars::Bank::new(vec![serde_json::from_str(SPEC).unwrap()]).unwrap();
    let (mut lo, mut call, mut fed) = (0, 0, 0);
    let mut outs = Vec::new();
    let mut step = |got: Batch, want: polars::prelude::DataFrame, ctx: &str, fed: &mut usize| {
        let names: Vec<String> = want
            .get_column_names()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(got.names(), names, "{ctx}");
        for name in got.names() {
            let s = want.column(&name).unwrap().as_materialized_series();
            assert_field(&got.field(&name).unwrap(), s, ctx);
        }
        if got.height() > 0 {
            let b = bank.fit_predict(&got).unwrap();
            let f = frame_bank.fit_predict_from(&want, *fed).unwrap();
            assert_outputs(&b, &f, &format!("{ctx}, the bank"));
            assert_eq!(
                bank.save_bytes().unwrap(),
                frame_bank.save_bytes().unwrap(),
                "{ctx}"
            );
            *fed += got.height();
        }
        outs.push(got);
    };
    while lo < table.height() {
        let hi = (lo + sizes[call % sizes.len()]).min(table.height());
        let part = table.slice(lo, hi);
        let got = facade.feed(&part.batch()).unwrap();
        let want = frame.feed(&part.frame(), None).unwrap();
        step(got, want, &format!("rows {lo}..{hi}"), &mut fed);
        assert_eq!(facade.save_bytes().unwrap(), frame.save_bytes().unwrap());
        lo = hi;
        call += 1;
    }
    let got = facade.finish().unwrap();
    let want = frame.finish().unwrap();
    step(got, want, "finish", &mut fed);
    assert_eq!(fed, table.height(), "every row came out");
    outs
}

/// The values of `name` over every batch of `outs`, as bits.
fn column_bits(outs: &[Batch], name: &str) -> Vec<Option<u64>> {
    outs.iter()
        .flat_map(|b| {
            let f = b.field(name).unwrap();
            (0..f.len())
                .map(|i| f.f64_at(i).map(f64::to_bits))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn windows_give_the_frame_paths_columns_bank_and_state_to_the_bit() {
    let table = stream(3000, 11);
    let outs = run_both(&table, &[1, 7, 50, 333, 3, 120]);
    // Each formula computed something on most rows.
    for name in ["m", "fwd", "prof", "dev"] {
        let bits = column_bits(&outs, name);
        let set = bits.iter().filter(|b| b.is_some()).count();
        assert!(set > 2000, "{name}: {set} of {}", bits.len());
    }
    // One batch or many: the same columns.
    let whole = run_both(&table, &[3000]);
    for name in ["t", "m", "fwd", "prof", "dev"] {
        if name == "t" {
            continue;
        }
        assert_eq!(
            column_bits(&outs, name),
            column_bits(&whole, name),
            "{name}"
        );
    }
}

/// A run saved where it settled and loaded from the bytes goes on as the
/// run that never stopped: the two parts' rows are the one run's.
#[test]
fn a_saved_window_run_resumes_as_the_run_that_never_stopped() {
    let table = stream(2000, 5);
    let cut = cut_near(&table, 900);
    let whole = {
        let mut w = Windows::new(CONFIG, &table.batch()).unwrap();
        let mut outs = vec![w.feed(&table.batch()).unwrap()];
        outs.push(w.finish().unwrap());
        outs
    };
    let mut first = Windows::new(CONFIG, &table.batch()).unwrap();
    let mut outs = vec![first.feed(&table.slice(0, cut).batch()).unwrap()];
    outs.push(first.settle().unwrap());
    let bytes = first.save_bytes().unwrap();
    let mut second = Windows::load_bytes(&bytes, CONFIG, &table.batch()).unwrap();
    outs.push(
        second
            .feed(&table.slice(cut, table.height()).batch())
            .unwrap(),
    );
    outs.push(second.finish().unwrap());
    for name in ["m", "fwd", "prof", "dev"] {
        assert_eq!(
            column_bits(&outs, name),
            column_bits(&whole, name),
            "{name}"
        );
    }
    assert!(second.needed().contains(&"x".to_string()));
    // Another call's configuration does not load the state.
    let other = CONFIG.replace("\"10m\"", "\"20m\"");
    let e = Windows::load_bytes(&bytes, &other, &table.batch()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
}

#[test]
fn a_window_configuration_is_refused_by_name() {
    let batch = stream(10, 1).batch();
    let e = Windows::new("{\"formulas\": 3}", &batch).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Argument, "{e}");
    assert!(e.message().starts_with("invalid windows: formulas"), "{e}");
    let missing = CONFIG.replace(
        "[\"col\", \"x\"], {\"closed\": \"right\", \"half_life\": \"10m\"",
        "[\"col\", \"nope\"], {\"closed\": \"right\", \"half_life\": \"10m\"",
    );
    let mut w = Windows::new(&missing, &batch);
    if let Ok(w) = w.as_mut() {
        let e = w.feed(&batch).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ColumnNotFound, "{e}");
    }
    // A number as `session_gap` is no longer read, and is refused.
    let gap = CONFIG.replace(
        "\"gap_cap\": \"1h\"",
        "\"gap_cap\": \"1h\", \"session\": \"g\", \"session_gap\": 5.0",
    );
    let e = Windows::new(&gap, &batch).unwrap_err();
    assert!(e.message().contains("session_gap"), "{e}");
}

/// `fourier`'s terms of an integer clock: the reduced phase's sine and
/// cosine, at any origin, for clocks below 0 and past `2^63`; nulls stay
/// null and the names follow the period as written.
#[test]
fn fourier_terms_of_an_integer_clock_are_the_reduced_phase() {
    let h: Vec<i64> = (-30..60).collect();
    let valid: Vec<bool> = h.iter().map(|v| v % 17 != 3).collect();
    let batch = Batch::new(&[Column::i64("h", &h).with_valid(&valid)]).unwrap();
    let out = ops::fourier(&batch, "h", Period::Units(24), 3, Some(5), None).unwrap();
    assert_eq!(
        out.names(),
        [
            "h",
            "h_sin1_24",
            "h_cos1_24",
            "h_sin2_24",
            "h_cos2_24",
            "h_sin3_24",
            "h_cos3_24"
        ]
    );
    for i in 1..=3_i64 {
        let sin = out.field(&format!("h_sin{i}_24")).unwrap();
        let cos = out.field(&format!("h_cos{i}_24")).unwrap();
        for (row, &v) in h.iter().enumerate() {
            if !valid[row] {
                assert_eq!(sin.f64_at(row), None);
                continue;
            }
            let r = (i * (v - 5)).rem_euclid(24);
            let x = r as f64 / 24.0 * std::f64::consts::TAU;
            assert_eq!(sin.f64_at(row).unwrap().to_bits(), x.sin().to_bits(), "{v}");
            assert_eq!(cos.f64_at(row).unwrap().to_bits(), x.cos().to_bits(), "{v}");
        }
    }
    let at6 = out.field("h_sin1_24").unwrap();
    assert_eq!(
        at6.f64_at(41),
        Some(1.0),
        "h = 11, six hours past the origin"
    );
    // A clock past 2^63 reads its residue, as one below it does.
    let big = [u64::MAX, u64::MAX - 24];
    let b = Batch::new(&[Column::u64("u", &big)]).unwrap();
    let o = ops::fourier(&b, "u", Period::Units(24), 1, None, Some("p")).unwrap();
    let s = o.field("p_sin1_24").unwrap();
    assert_eq!(s.f64_at(0), s.f64_at(1));
    let x = (u64::MAX % 24) as f64 / 24.0 * std::f64::consts::TAU;
    assert_eq!(s.f64_at(0), Some(x.sin()));
}

/// On a zoned clock the terms read the wall clock: nine in the morning in
/// New York has the same daily terms in winter and in summer, and a week's
/// phase starts on Monday's midnight.
#[test]
fn fourier_terms_of_a_zoned_clock_read_its_wall_clock() {
    // 2024-01-15 09:00 EST and 2024-07-15 09:00 EDT, and 2024-01-15 00:00
    // EST (a Monday), in milliseconds.
    let t = [1_705_327_200_000_i64, 1_721_048_400_000, 1_705_294_800_000];
    let batch = Batch::new(&[Column::new(
        "t",
        Data::Datetime {
            values: &t,
            unit: TimeUnit::Milliseconds,
            tz: Some("America/New_York"),
        },
    )])
    .unwrap();
    let day = ops::fourier(&batch, "t", Period::Duration("1d"), 2, None, None).unwrap();
    for name in ["t_sin1_1d", "t_cos1_1d", "t_sin2_1d", "t_cos2_1d"] {
        let f = day.field(name).unwrap();
        assert_eq!(f.f64_at(0), f.f64_at(1), "{name}");
    }
    let x = 0.375 * std::f64::consts::TAU;
    assert_eq!(day.field("t_sin1_1d").unwrap().f64_at(0), Some(x.sin()));
    let week = ops::fourier(&batch, "t", Period::Duration("1w"), 1, None, None).unwrap();
    assert_eq!(week.field("t_sin1_1w").unwrap().f64_at(2), Some(0.0));
    assert_eq!(week.field("t_cos1_1w").unwrap().f64_at(2), Some(1.0));
    // A date is its midnight.
    let d = [19_737_i32];
    let dates = Batch::new(&[Column::new("d", Data::Date(&d))]).unwrap();
    let o = ops::fourier(&dates, "d", Period::Duration("1d"), 1, None, None).unwrap();
    assert_eq!(o.field("d_sin1_1d").unwrap().f64_at(0), Some(0.0));
}

/// `calendar_fourier`: the share of the calendar period elapsed, on the
/// wall clock, for each of the six units.
#[test]
fn calendar_terms_are_the_share_of_the_period_elapsed() {
    // 2026-01-01, 2026-01-16 and 2026-02-01, the Python docstring's.
    let d = [20_454_i32, 20_469, 20_485];
    let dates = Batch::new(&[Column::new("t", Data::Date(&d))]).unwrap();
    let out = ops::calendar_fourier(&dates, "t", "1mo", 1, None).unwrap();
    let cos = out.field("t_cal_cos1_1mo").unwrap();
    assert_eq!(cos.f64_at(0), Some(1.0));
    assert_eq!(cos.f64_at(2), Some(1.0));
    assert_eq!(
        cos.f64_at(1),
        Some((15.0_f64 / 31.0 * std::f64::consts::TAU).cos())
    );
    // 2024-02-29 12:00 naive, in nanoseconds: the leap year's 60th day.
    let ns = [1_709_208_000_000_000_000_i64];
    let at = Batch::new(&[Column::datetime("t", &ns, TimeUnit::Nanoseconds, None)]).unwrap();
    let share = |every: &str| {
        let o = ops::calendar_fourier(&at, "t", every, 2, Some("c")).unwrap();
        let s1 = o
            .field(&format!("c_sin1_{every}"))
            .unwrap()
            .f64_at(0)
            .unwrap();
        let s2 = o
            .field(&format!("c_sin2_{every}"))
            .unwrap()
            .f64_at(0)
            .unwrap();
        (s1, s2)
    };
    let tau = std::f64::consts::TAU;
    let want = |r: f64| ((r * tau).sin(), (r * tau * 2.0).sin());
    assert_eq!(share("1y"), want(59.5 / 366.0));
    assert_eq!(share("1q"), want(59.5 / 91.0));
    assert_eq!(share("1mo"), want(28.5 / 29.0));
    // Thursday noon: three and a half days into the week.
    assert_eq!(share("1w"), want(3.5 / 7.0));
    assert_eq!(share("1d"), want(0.5));
    assert_eq!(share("1h"), want(0.0));
}

#[test]
fn fourier_refusals_name_the_parameter() {
    let h = [1_i64, 2];
    let f = [1.0, 2.0];
    let batch = Batch::new(&[Column::i64("h", &h), Column::f64("f", &f)]).unwrap();
    let kind = |r: Result<Batch, rheon_bank::Error>| r.unwrap_err().kind();
    assert_eq!(
        kind(ops::fourier(&batch, "h", Period::Units(24), 0, None, None)),
        ErrorKind::Argument
    );
    assert_eq!(
        kind(ops::fourier(&batch, "h", Period::Units(0), 1, None, None)),
        ErrorKind::Argument
    );
    assert_eq!(
        kind(ops::fourier(
            &batch,
            "h",
            Period::Units(i64::MAX / 2),
            3,
            None,
            None
        )),
        ErrorKind::Argument
    );
    assert_eq!(
        kind(ops::fourier(
            &batch,
            "h",
            Period::Units(24),
            1,
            None,
            Some("")
        )),
        ErrorKind::Argument
    );
    assert_eq!(
        kind(ops::fourier(&batch, "f", Period::Units(24), 1, None, None)),
        ErrorKind::WrongType
    );
    assert_eq!(
        kind(ops::fourier(
            &batch,
            "h",
            Period::Duration("1d"),
            1,
            None,
            None
        )),
        ErrorKind::WrongType
    );
    assert_eq!(
        kind(ops::fourier(&batch, "z", Period::Units(24), 1, None, None)),
        ErrorKind::ColumnNotFound
    );
    let e = ops::fourier(&batch, "h", Period::Duration("1mo"), 1, None, None).unwrap_err();
    assert!(e.message().contains("Use calendar_fourier"), "{e}");
    let e = ops::calendar_fourier(&batch, "h", "2d", 1, None).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Argument, "{e}");
    assert_eq!(
        kind(ops::calendar_fourier(&batch, "h", "1d", 1, None)),
        ErrorKind::WrongType
    );
    // A term named like a column replaces it, as `with_columns` does.
    let o = ops::fourier(&batch, "h", Period::Units(24), 1, None, Some("x")).unwrap();
    let again = ops::fourier(&o, "h", Period::Units(12), 1, None, Some("x")).unwrap();
    let names = again.names();
    assert_eq!(
        names,
        ["h", "f", "x_sin1_24", "x_cos1_24", "x_sin1_12", "x_cos1_12"]
    );
    let same = ops::fourier(&o, "h", Period::Units(24), 1, None, Some("x")).unwrap();
    assert_eq!(same.names(), o.names());
}
