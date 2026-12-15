//! `Bank::drop_groups_before`: the groups a clock has left behind, dropped
//! in one call, and the same as `drop_groups` with their keys, to the bit.
//! Both sides of the boundary, on a float clock, an integer clock and a
//! temporal clock whose stamps are a nanosecond apart.

use rheon_bank::{Bank, Batch, Clock, Column, ErrorKind, GroupKey, Spec, TimeUnit};

const FLOAT: &str = r#"{"name": "f", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "clock": "t", "gap_cap": 1e9, "half_life": 30.0, "group": "g"}"#;
const INT: &str = r#"{"name": "i", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "clock": "k", "gap_cap": 1000.0, "half_life": 30.0, "group": "g"}"#;
const STAMPED: &str = r#"{"name": "d", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "clock": "ts", "gap_cap": "1h", "half_life": "10m", "group": "g"}"#;
const UNCLOCKED: &str = r#"{"name": "u", "model": {"type": "ewridge"}, "targets": ["y"],
    "features": ["x"], "half_life": 30.0, "group": "g"}"#;

fn spec(json: &str) -> Spec {
    Spec::from_json(json).unwrap()
}

fn keys(bank: &Bank, si: usize) -> Vec<String> {
    bank.groups()[si]
        .iter()
        .map(|g| g.key.as_str().unwrap().to_string())
        .collect()
}

/// Four groups `a`..`d` of three rows each; group `a`'s last clock is 3, `b`'s
/// 6, `c`'s 9 and `d`'s 12, on a clock `time` gives as each row's own.
fn rows(time: impl Fn(i64) -> i64) -> (Vec<&'static str>, Vec<i64>, Vec<f64>, Vec<f64>) {
    let mut g = Vec::new();
    let mut at = Vec::new();
    for (j, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
        for r in 1..=3 {
            g.push(name);
            at.push(time(3 * j as i64 + r));
        }
    }
    // Rows in clock order across groups: sort by the clock.
    let mut order: Vec<usize> = (0..g.len()).collect();
    order.sort_by_key(|&i| at[i]);
    let g = order.iter().map(|&i| g[i]).collect();
    let at: Vec<i64> = order.iter().map(|&i| at[i]).collect();
    let x: Vec<f64> = (0..at.len()).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v).collect();
    (g, at, x, y)
}

#[test]
fn a_float_clock_drops_strictly_before_and_equals_dropping_by_key() {
    let (g, at, x, y) = rows(|i| i);
    let t: Vec<f64> = at.iter().map(|&v| v as f64).collect();
    let batch = Batch::new(&[
        Column::str("g", &g),
        Column::f64("t", &t),
        Column::f64("x", &x),
        Column::f64("y", &y),
    ])
    .unwrap();
    let build = || {
        let mut b = Bank::new(vec![spec(FLOAT)]).unwrap();
        b.fit_predict(&batch).unwrap();
        b
    };
    // `a` last at 3, `b` at 6, `c` at 9, `d` at 12.
    for (before, gone) in [
        (3.0, 0),
        (f64::from_bits(3.0_f64.to_bits() + 1), 1),
        (6.0, 1),
        (f64::from_bits(6.0_f64.to_bits() + 1), 2),
        (12.0, 3),
        (13.0, 4),
        (-1.0, 0),
    ] {
        let mut bank = build();
        assert_eq!(
            bank.drop_groups_before(Clock::F64(before), None).unwrap(),
            gone,
            "before {before:?}"
        );
        let mut by_key = build();
        let stale: Vec<GroupKey> = ["a", "b", "c", "d"][..gone]
            .iter()
            .map(|k| GroupKey::new(*k))
            .collect();
        assert_eq!(by_key.drop_groups(&stale, None).unwrap(), gone);
        assert_eq!(keys(&bank, 0), keys(&by_key, 0));
        assert_eq!(bank.save_bytes().unwrap(), by_key.save_bytes().unwrap());
    }
}

#[test]
fn an_integer_clock_compares_as_integers() {
    let (g, at, x, y) = rows(|i| i);
    let batch = Batch::new(&[
        Column::str("g", &g),
        Column::i64("k", &at),
        Column::f64("x", &x),
        Column::f64("y", &y),
    ])
    .unwrap();
    let mut bank = Bank::new(vec![spec(INT)]).unwrap();
    bank.fit_predict(&batch).unwrap();
    assert_eq!(bank.drop_groups_before(Clock::I64(6), None).unwrap(), 1);
    assert_eq!(keys(&bank, 0), ["b", "c", "d"]);
    assert_eq!(bank.drop_groups_before(Clock::I64(7), None).unwrap(), 1);
    assert_eq!(keys(&bank, 0), ["c", "d"]);
    // A number is not an integer clock's type, and nothing is dropped.
    let e = bank
        .drop_groups_before(Clock::F64(100.0), None)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::WrongType, "{e}");
    assert_eq!(keys(&bank, 0), ["c", "d"]);
}

#[test]
fn a_temporal_clock_tells_stamps_a_nanosecond_apart() {
    // Stamps a day past 2024-01-01 UTC, not representable by an f64 number of
    // seconds to the nanosecond.
    let base = 1_704_067_200_000_000_000_i64 + 86_400_000_000_000;
    let (g, at, x, y) = rows(|i| base + i);
    let batch = Batch::new(&[
        Column::str("g", &g),
        Column::datetime("ts", &at, TimeUnit::Nanoseconds, None),
        Column::f64("x", &x),
        Column::f64("y", &y),
    ])
    .unwrap();
    let build = || {
        let mut b = Bank::new(vec![spec(STAMPED)]).unwrap();
        b.fit_predict(&batch).unwrap();
        b
    };
    let mut bank = build();
    // `a` last at base + 3: at that stamp it stays, a nanosecond past it goes.
    assert_eq!(
        bank.drop_groups_before(Clock::Nanos(base + 3), None)
            .unwrap(),
        0
    );
    assert_eq!(
        bank.drop_groups_before(Clock::Nanos(base + 4), None)
            .unwrap(),
        1
    );
    assert_eq!(keys(&bank, 0), ["b", "c", "d"]);
    let mut by_key = build();
    by_key.drop_groups(&[GroupKey::new("a")], None).unwrap();
    assert_eq!(bank.save_bytes().unwrap(), by_key.save_bytes().unwrap());
    // A temporal clock refuses a number.
    let e = bank.drop_groups_before(Clock::F64(1.0), None).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::WrongType, "{e}");
}

#[test]
fn a_spec_with_no_clock_is_left_or_refused_and_nothing_is_dropped_on_a_refusal() {
    let (g, at, x, y) = rows(|i| i);
    let t: Vec<f64> = at.iter().map(|&v| v as f64).collect();
    let batch = Batch::new(&[
        Column::str("g", &g),
        Column::f64("t", &t),
        Column::f64("x", &x),
        Column::f64("y", &y),
    ])
    .unwrap();
    let mut bank = Bank::new(vec![spec(FLOAT), spec(UNCLOCKED)]).unwrap();
    bank.fit_predict(&batch).unwrap();
    // Without a spec, the unclocked spec is left as it is.
    assert_eq!(bank.drop_groups_before(Clock::F64(7.0), None).unwrap(), 2);
    assert_eq!(keys(&bank, 0), ["c", "d"]);
    assert_eq!(keys(&bank, 1), ["a", "b", "c", "d"]);
    // Naming it is refused.
    let e = bank
        .drop_groups_before(Clock::F64(7.0), Some(1))
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
    assert!(e.message().contains("no clock column"), "{e}");
    let e = bank
        .drop_groups_before(Clock::F64(7.0), Some(2))
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Argument, "{e}");
    // Not finite is refused, and so is a bank no spec of which reads a clock.
    let saved = bank.save_bytes().unwrap();
    for bad in [f64::NAN, f64::INFINITY] {
        let e = bank.drop_groups_before(Clock::F64(bad), None).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
    }
    assert_eq!(bank.save_bytes().unwrap(), saved);
    let mut none = Bank::new(vec![spec(UNCLOCKED)]).unwrap();
    let e = none.drop_groups_before(Clock::F64(1.0), None).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Refused, "{e}");
}
