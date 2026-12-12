//! The stream operator over frames: chunk invariance, the limited feed, a
//! save and load to the bit, the cuts, and the bytes a group holds against
//! its serialized size. The crossing rule itself is `rheon_core::bars`'s,
//! tested there against its definitions.

use super::*;

fn cfg(kind: BarKind, quantity: Option<&str>, theta: f64) -> BarsConfig {
    BarsConfig {
        kind,
        clock: "t".into(),
        threshold: Threshold::Value(theta),
        quantity: quantity.map(str::to_string),
        group: Some("g".into()),
        weight: None,
        session: None,
        gap_cap: None,
        max_span: None,
        restart_after_step_back: None,
        on_step_back: None,
        keep_partial: true,
        monotone: false,
        max_state_bytes: 256 * 1024,
        max_total_bytes: 1 << 30,
        aggregates: vec![
            AggSpec {
                kind: AggKind::First,
                column: Some("x".into()),
                name: "open".into(),
            },
            AggSpec {
                kind: AggKind::Max,
                column: Some("x".into()),
                name: "high".into(),
            },
            AggSpec {
                kind: AggKind::Sum,
                column: Some("x".into()),
                name: "sx".into(),
            },
            AggSpec {
                kind: AggKind::Sum,
                column: Some("n".into()),
                name: "sn".into(),
            },
            AggSpec {
                kind: AggKind::Len,
                column: None,
                name: "rows".into(),
            },
        ],
        call: Default::default(),
    }
}

/// A seeded frame: values over a wide range of exponents, so the exact
/// sums hold several parts.
fn frame(n: usize, seed: u64) -> DataFrame {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 11
    };
    let mut t = Vec::new();
    let mut g = Vec::new();
    let mut x = Vec::new();
    let mut q = Vec::new();
    let mut nn = Vec::new();
    for i in 0..n {
        t.push(i as i64);
        g.push(["a", "b", "c"][(next() % 3) as usize]);
        let e = (next() % 60) as i32 - 30;
        x.push((next() % 1000) as f64 * 2f64.powi(e));
        q.push((next() % 1000) as f64 / 7.0);
        nn.push((next() % 100) as i64 - 50);
    }
    df!("t" => t, "g" => g, "x" => x, "q" => q, "n" => nn).unwrap()
}

fn run_chunks(cfg: &BarsConfig, df: &DataFrame, chunk: usize) -> (DataFrame, Vec<u8>) {
    let mut b = Bars::new(cfg.clone(), df.schema()).unwrap();
    let mut outs = b.feed(&df.slice(0, 0), None).unwrap();
    let mut at = 0;
    while at < df.height() {
        let part = df.slice(at as i64, chunk);
        outs.vstack_mut(&b.feed(&part, None).unwrap()).unwrap();
        at += chunk;
    }
    (outs, b.save_bytes().unwrap())
}

#[test]
fn any_chunking_gives_the_same_bars_and_state() {
    let df = frame(400, 7);
    for (kind, q) in [
        (BarKind::Count, None),
        (BarKind::Sum, Some("q")),
        (BarKind::Imbalance, Some("n")),
    ] {
        let theta = match kind {
            BarKind::Count => 9.0,
            BarKind::Sum => 300.0,
            BarKind::Imbalance => 60.0,
        };
        let c = cfg(kind, q, theta);
        let (one, state) = run_chunks(&c, &df, df.height());
        assert!(one.height() > 10);
        for chunk in [1, 2, 7, 64] {
            let (many, s) = run_chunks(&c, &df, chunk);
            assert!(one.equals_missing(&many), "{kind:?} chunk {chunk}");
            assert_eq!(state, s);
        }
    }
}

#[test]
fn a_saved_state_goes_on_to_the_bit() {
    let df = frame(300, 3);
    let c = cfg(BarKind::Sum, Some("q"), 250.0);
    let (whole, _) = run_chunks(&c, &df, df.height());
    for cut in [0, 1, 50, 151, 299, 300] {
        let mut b = Bars::new(c.clone(), df.schema()).unwrap();
        let mut out = b.feed(&df.slice(0, cut), None).unwrap();
        let bytes = b.save_bytes().unwrap();
        let mut r = Bars::load_bytes(&bytes, c.clone(), df.schema()).unwrap();
        assert_eq!(r.save_bytes().unwrap(), bytes, "re-saved byte for byte");
        out.vstack_mut(&r.feed(&df.slice(cut as i64, df.height()), None).unwrap())
            .unwrap();
        assert!(out.equals_missing(&whole), "cut at {cut}");
    }
    // Another call is refused, naming what differs.
    let bytes = run_chunks(&c, &df, 50).1;
    let mut other = c.clone();
    other.kind = BarKind::Imbalance;
    other.quantity = Some("n".into());
    let e = Bars::load_bytes(&bytes, other, df.schema()).unwrap_err();
    assert!(e.contains("kind"), "{e}");
    let mut other = c.clone();
    other.gap_cap = Some(3.0);
    let e = Bars::load_bytes(&bytes, other, df.schema()).unwrap_err();
    assert!(e.contains("gap_cap"), "{e}");
    // A damaged state is refused.
    let mut bad = bytes.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x40;
    assert!(Bars::load_bytes(&bad, c, df.schema()).is_err());
}

#[test]
fn a_limited_feed_stops_at_the_row_of_its_last_bar() {
    let df = frame(300, 5);
    let c = cfg(BarKind::Count, None, 4.0);
    let (whole, _) = run_chunks(&c, &df, df.height());
    for n in [1, 5, 17] {
        let mut b = Bars::new(c.clone(), df.schema()).unwrap();
        let head = b.feed(&df, Some(n)).unwrap();
        assert_eq!(head.height(), n);
        assert!(head.equals_missing(&whole.head(Some(n))));
        // The rows read are those up to the n-th bar's close.
        let close = head
            .column("time_close")
            .unwrap()
            .i64()
            .unwrap()
            .get(n - 1)
            .unwrap();
        assert_eq!(b.rows_fed, close as usize + 1);
        let rest = b.feed(&df.slice(close + 1, df.height()), None).unwrap();
        let mut all = head.clone();
        all.vstack_mut(&rest).unwrap();
        assert!(all.equals_missing(&whole));
    }
}

#[test]
fn a_cut_done_twice_does_nothing_the_second_time() {
    let df = frame(10, 1);
    let c = cfg(BarKind::Count, None, 100.0);
    let mut b = Bars::new(c, df.schema()).unwrap();
    b.feed(&df, None).unwrap();
    let key = b.groups.keys().next().unwrap().clone();
    let mut g = b.groups.remove(&key).unwrap();
    assert!(g.rows > 0);
    assert!(b.cut(&key, &mut g, Instant::Int(0)).is_some());
    let after = g.clone();
    assert!(b.cut(&key, &mut g, Instant::Int(0)).is_none());
    assert_eq!(g, after);
}

#[test]
fn the_byte_formula_bounds_the_saved_size() {
    let df = frame(600, 11);
    let c = cfg(BarKind::Sum, Some("q"), 1e9);
    let mut b = Bars::new(c, df.schema()).unwrap();
    b.feed(&df, None).unwrap();
    for (key, g) in &b.groups {
        // The sum of `x` holds several parts: values over 60 binades.
        let parts = g
            .aggs
            .iter()
            .map(|a| match a {
                Acc::SumFloat { exact, .. } => exact.parts().len(),
                _ => 0,
            })
            .max()
            .unwrap();
        assert!(parts >= 2, "{parts}");
        let saved = rmp_serde::to_vec_named(&(key, g)).unwrap().len() as u64;
        let bound = b.group_bytes(key.as_str().unwrap().len());
        assert!(saved <= bound, "saved {saved} > bound {bound}");
        // And the bound is not loose by more than the parts it allows.
        assert!(bound < saved + 8 * (2 * MAX_PARTS + RUNNING_PARTS) as u64 + 1024);
    }
    // The call's worst case, against the cap.
    let mut small = cfg(BarKind::Sum, Some("q"), 1.0);
    small.max_state_bytes = 100;
    assert!(
        Bars::new(small, df.schema())
            .unwrap_err()
            .contains("max_state_bytes")
    );
}

#[test]
fn the_total_cap_refuses_a_group_and_warns_at_half() {
    let df = frame(30, 2);
    let mut c = cfg(BarKind::Count, None, 100.0);
    let one = Bars::new(c.clone(), df.schema()).unwrap().group_bytes(1);
    c.max_total_bytes = 2 * one + one / 2;
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    let e = b.feed(&df, None).unwrap_err().to_string();
    assert!(e.contains("max_total_bytes"), "{e}");
    assert_eq!(b.take_notices().len(), 1);
    c.max_total_bytes = 3 * one;
    let mut b = Bars::new(c, df.schema()).unwrap();
    b.feed(&df, None).unwrap();
}

/// The caps are the caller's (review 584, P4b-15): a state saved under
/// larger ones loads under smaller ones only where it fits them, refused in
/// the caps' words, and a group's cap is bounded by the total, which the
/// caller raises (PLAN 700: a fixed 64 MiB went).
#[test]
fn a_loaded_state_is_held_to_the_caller_s_caps() {
    let df = frame(30, 2);
    let c = cfg(BarKind::Count, None, 100.0);
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    b.feed(&df, None).unwrap();
    let bytes = b.save_bytes().unwrap();
    let groups = b.groups.len() as u64;
    let one = b.group_bytes(1);
    assert!(Bars::load_bytes(&bytes, c.clone(), df.schema()).is_ok());
    let mut small = c.clone();
    small.max_total_bytes = one * groups - 1;
    let e = Bars::load_bytes(&bytes, small, df.schema()).err().unwrap();
    assert!(e.contains("past max_total_bytes"), "{e}");
    let mut tiny = c.clone();
    tiny.max_state_bytes = 8;
    let e = Bars::load_bytes(&bytes, tiny, df.schema()).err().unwrap();
    assert!(e.contains("past max_state_bytes of 8"), "{e}");
    // Past 64 MiB and at the total: taken; one byte past the total:
    // refused in the total's words.
    let mut huge = c;
    huge.max_state_bytes = (64 << 20) + 1;
    huge.max_total_bytes = 1 << 30;
    assert!(Bars::new(huge.clone(), df.schema()).is_ok());
    huge.max_state_bytes = 1 << 30;
    assert!(Bars::new(huge.clone(), df.schema()).is_ok());
    huge.max_state_bytes = (1 << 30) + 1;
    let e = Bars::new(huge.clone(), df.schema()).err().unwrap();
    assert!(e.contains("above max_total_bytes of 1073741824"), "{e}");
    assert!(e.contains("Raise max_total_bytes"), "{e}");
    huge.max_total_bytes = u64::MAX;
    assert!(Bars::new(huge.clone(), df.schema()).is_ok());
    // The default cap, always given, beside a total below it: taken, as it
    // ran before; one byte past the default is held to the total.
    huge.max_total_bytes = 100_000;
    huge.max_state_bytes = rheon_core::DEFAULT_STATE_BYTES;
    assert!(Bars::new(huge.clone(), df.schema()).is_ok());
    huge.max_state_bytes = rheon_core::DEFAULT_STATE_BYTES + 1;
    let e = Bars::new(huge, df.schema()).err().unwrap();
    assert!(e.contains("above max_total_bytes of 100000"), "{e}");
}

#[test]
fn span_past_is_exact_on_each_clock() {
    use Instant::*;
    assert!(!span_past(Int(10), Int(8), 2.0));
    assert!(span_past(Int(11), Int(8), 2.0));
    assert!(span_past(Nanos(i64::MAX), Nanos(i64::MAX - 3), 2.5));
    assert!(!span_past(Nanos(i64::MAX), Nanos(i64::MAX - 2), 2.0));
    // The exact step from the double 0.1 to the double 0.3 is just below
    // the double 0.2, where a double subtraction gives 0.19999999999999998.
    assert!(!span_past(Number(0.3), Number(0.1), 0.2));
    assert!(span_past(Number(0.3), Number(0.1), 0.19999999999999996));
    assert!(span_past(Int(3), Number(0.5), 2.4));
    assert!(!span_past(Int(3), Number(0.5), 2.5));
}

#[test]
fn finish_emits_each_open_bar_and_leaves_none() {
    let df = frame(20, 4);
    let c = cfg(BarKind::Count, None, 100.0);
    let mut b = Bars::new(c, df.schema()).unwrap();
    assert_eq!(b.feed(&df, None).unwrap().height(), 0);
    let out = b.finish(None).unwrap();
    assert_eq!(out.height(), b.groups.len());
    let rows: i64 = out
        .column("rows")
        .unwrap()
        .cast(&DataType::Int64)
        .unwrap()
        .i64()
        .unwrap()
        .sum()
        .unwrap();
    assert_eq!(rows, 20);
    assert!(b.groups.values().all(|g| g.rows == 0));
    assert_eq!(b.finish(None).unwrap().height(), 0);
}

/// STATE-3, then review 584 (P4b-8, P4b-6): a skip count lives in its
/// group, inside the caps; a state loads under either policy and keeps its
/// counts; and a resealed file whose fields do not fit the call is refused
/// as damaged where it is read, never at a later row's panic.
#[test]
fn step_back_counts_and_damaged_states() {
    let df = df!(
        "t" => [1i64, 5, 3, 6],
        "g" => ["a", "a", "a", "a"],
        "x" => [1.0, 2.0, 9.0, 3.0],
        "q" => [1.0, 1.0, 1.0, 1.0],
        "n" => [1i64, 1, 1, 1],
    )
    .unwrap();
    let mut skip_cfg = cfg(BarKind::Sum, Some("q"), 10.0);
    skip_cfg.on_step_back = Some("skip".into());
    let mut b = Bars::new(skip_cfg.clone(), df.schema()).unwrap();
    let _ = b.feed(&df, None).unwrap();
    assert_eq!(b.total_skipped_step_back(), 1);
    assert_eq!(b.take_step_back_notices().len(), 1);
    assert!(b.take_step_back_notices().is_empty());
    let bytes = b.save_bytes().unwrap();
    let err_cfg = cfg(BarKind::Sum, Some("q"), 10.0);
    let r = Bars::load_bytes(&bytes, err_cfg.clone(), df.schema()).unwrap();
    assert_eq!(r.total_skipped_step_back(), 1);

    let reseal = |f: &BarsFile| -> String {
        let mut f = BarsFile {
            magic: f.magic.clone(),
            kind: f.kind.clone(),
            version: f.version,
            config: f.config.clone(),
            clock_kind: f.clock_kind,
            groups: f.groups.clone(),
            high_water: f.high_water.clone(),
            skipped_closed: f.skipped_closed,
            checksum: Some(crate::checksum::Trailer::Patched),
        };
        f.checksum = Some(crate::checksum::Trailer::Patched);
        let mut raw = rmp_serde::to_vec_named(&f).unwrap();
        crate::checksum::seal(&mut raw);
        Bars::load_bytes(&raw, skip_cfg.clone(), df.schema())
            .err()
            .unwrap_or_default()
    };
    let file: BarsFile = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(reseal(&file), "");
    let damaged = |f: &BarsFile| {
        let e = reseal(f);
        assert!(e.contains("damaged"), "{e:?}");
    };
    // A NaN clock is below no later clock.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups[0].1.time_last = Some(Instant::Number(f64::NAN));
    damaged(&f);
    // An instant of another kind of clock than the state's.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups[0].1.time_open = Some(Instant::Nanos(1));
    damaged(&f);
    // A bar that holds rows with no last row.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups[0].1.time_last = None;
    damaged(&f);
    // A crossing of another kind than the call's.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups[0].1.crossing = rheon_core::bars::Crossing::new(BarKind::Imbalance);
    damaged(&f);
    // A group held twice.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups.push(f.groups[0].clone());
    damaged(&f);
    // An accumulator whose value is not of its column's class.
    let mut f = rmp_serde::from_slice::<BarsFile>(&bytes).unwrap();
    f.groups[0].1.aggs[0] = Acc::First(Some(Val::I(1)));
    damaged(&f);
    // A non-null group key in ungrouped bars.
    let mut u_cfg = cfg(BarKind::Count, None, 10.0);
    u_cfg.group = None;
    let mut bu = Bars::new(u_cfg.clone(), df.schema()).unwrap();
    let _ = bu.feed(&df.slice(0, 2), None).unwrap();
    let mut f: BarsFile = rmp_serde::from_slice(&bu.save_bytes().unwrap()).unwrap();
    f.groups[0].0 = GroupKey(Some("a".into()));
    f.checksum = Some(crate::checksum::Trailer::Patched);
    let mut raw = rmp_serde::to_vec_named(&f).unwrap();
    crate::checksum::seal(&mut raw);
    assert!(
        Bars::load_bytes(&raw, u_cfg, df.schema())
            .unwrap_err()
            .contains("damaged")
    );
}

// ---- Review 584, P4b: each test held the defect on the build before its fix.

/// A call over the columns `t` (Int64), `g` and the aggregate inputs given.
fn one_agg(kind: AggKind, column: &str) -> BarsConfig {
    let mut c = cfg(BarKind::Count, None, 100.0);
    c.group = None;
    c.aggregates = vec![AggSpec {
        kind,
        column: Some(column.into()),
        name: "a".into(),
    }];
    c
}

fn finish_of(c: &BarsConfig, df: &DataFrame) -> DataFrame {
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    let mut out = b.feed(df, None).unwrap();
    out.vstack_mut(&b.finish(None).unwrap()).unwrap();
    out
}

/// P4b-3: a row of weight 0 moves no clock, the order check's included:
/// `t = 10 (w=1), 15 (w=0), 12 (w=1)` is in order, as the bank reads it,
/// and gives the bars of the stream with the weight-0 row deleted.
#[test]
fn p4b_3_a_row_of_weight_0_moves_no_clock_the_order_check_reads() {
    let mut c = cfg(BarKind::Count, None, 2.0);
    c.weight = Some("w".into());
    let df = df!(
        "t" => [10i64, 15, 12, 20],
        "g" => ["a"; 4],
        "x" => [1.0, 2.0, 3.0, 4.0],
        "q" => [1.0; 4],
        "n" => [1i64; 4],
        "w" => [1.0, 0.0, 1.0, 1.0],
    )
    .unwrap();
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    let with = b.feed(&df, None).unwrap();
    let kept = df
        .filter(&df.column("w").unwrap().f64().unwrap().equal(1.0))
        .unwrap();
    let mut b = Bars::new(c.clone(), kept.schema()).unwrap();
    let without = b.feed(&kept, None).unwrap();
    assert!(with.equals_missing(&without), "{with}\n{without}");
    // A row of weight 0 behind the last row of positive weight is still
    // out of order: refused, or skipped and counted under "skip".
    let df = df!(
        "t" => [10i64, 5, 12],
        "g" => ["a"; 3],
        "x" => [1.0, 2.0, 3.0],
        "q" => [1.0; 3],
        "n" => [1i64; 3],
        "w" => [1.0, 0.0, 1.0],
    )
    .unwrap();
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    assert!(b.feed(&df, None).unwrap_err().to_string().contains("below"));
    c.on_step_back = Some("skip".into());
    let mut b = Bars::new(c, df.schema()).unwrap();
    b.feed(&df, None).unwrap();
    assert_eq!(b.take_step_back_notices().len(), 1);
}

/// P4b-4: a `UInt64` key past `i64::MAX` and a negative `Int8` key are
/// written back in their dtype.
#[test]
fn p4b_4_integer_group_keys_of_every_width_are_written_back() {
    let mut c = cfg(BarKind::Count, None, 1.0);
    c.aggregates.truncate(1);
    let df = df!(
        "t" => [1i64, 2],
        "g" => [u64::MAX, 7],
        "x" => [1.0, 2.0],
    )
    .unwrap();
    let out = finish_of(&c, &df);
    let g = out.column("g").unwrap();
    assert_eq!(g.dtype(), &DataType::UInt64);
    assert_eq!(g.u64().unwrap().get(0), Some(u64::MAX));
    let df = df!("t" => [1i64, 2], "g" => [-5i8, 3], "x" => [1.0, 2.0]).unwrap();
    let out = finish_of(&c, &df);
    assert_eq!(out.column("g").unwrap().i8().unwrap().get(0), Some(-5));
}

/// P4b-5: a state whose aggregate read an integer column is refused on a
/// float one as another call's, naming the aggregates, not as damage.
#[test]
fn p4b_5_an_aggregate_whose_column_changed_class_is_another_call() {
    let c = one_agg(AggKind::Min, "x");
    let ints = df!("t" => [1i64, 2], "x" => [100i64, 90]).unwrap();
    let mut b = Bars::new(c.clone(), ints.schema()).unwrap();
    b.feed(&ints, None).unwrap();
    let bytes = b.save_bytes().unwrap();
    let floats = df!("t" => [3i64], "x" => [80.0]).unwrap();
    let e = Bars::load_bytes(&bytes, c, floats.schema()).unwrap_err();
    assert!(e.contains("another call") && e.contains("aggregate"), "{e}");
}

/// P4b-10: `min` and `max` order `-0.0` below `0.0`, as Polars does.
#[test]
fn p4b_10_min_and_max_order_the_signed_zeros() {
    for xs in [[0.0f64, -0.0], [-0.0, 0.0]] {
        let df = df!("t" => [1i64, 2], "x" => xs).unwrap();
        let lo = finish_of(&one_agg(AggKind::Min, "x"), &df);
        let hi = finish_of(&one_agg(AggKind::Max, "x"), &df);
        let lo = lo.column("a").unwrap().f64().unwrap().get(0).unwrap();
        let hi = hi.column("a").unwrap().f64().unwrap().get(0).unwrap();
        assert!(lo == 0.0 && lo.is_sign_negative(), "{xs:?}: min {lo}");
        assert!(hi == 0.0 && hi.is_sign_positive(), "{xs:?}: max {hi}");
    }
}

/// P4b-11: a float sum past `2^1020` goes on in one double, finite where
/// Polars' and `fsum`'s is, on either side of the bound.
#[test]
fn p4b_11_a_float_sum_past_the_exact_bound_is_a_plain_double() {
    let sum = |xs: &[f64]| {
        let t: Vec<i64> = (0..xs.len() as i64).collect();
        let df = df!("t" => t, "x" => xs).unwrap();
        let out = finish_of(&one_agg(AggKind::Sum, "x"), &df);
        out.column("a").unwrap().f64().unwrap().get(0).unwrap()
    };
    assert_eq!(sum(&[1.5e307]), 1.5e307);
    assert_eq!(sum(&[1.1e307]), 1.1e307);
    assert_eq!(sum(&[1e307, 1e307, -1e307, -1e307]), 0.0);
    assert_eq!(sum(&[1e308, 1e308]), f64::INFINITY);
    assert!(sum(&[1e308, 1e308, f64::NEG_INFINITY]).is_nan());
    assert_eq!(sum(&[1e308, f64::NEG_INFINITY]), f64::NEG_INFINITY);
}

/// P4b-12: an `Int128` quantity is refused by name, as an `Int128` clock and
/// aggregate are, rather than read as null past `Int64`.
#[test]
fn p4b_12_a_quantity_past_64_bits_is_refused() {
    let c = cfg(BarKind::Sum, Some("q"), 10.0);
    let df = df!("t" => [1i64], "g" => ["a"], "x" => [1.0], "n" => [1i64]).unwrap();
    let q = Series::new("q".into(), [1i64])
        .cast(&DataType::Int128)
        .unwrap()
        .into_column();
    let df = df.hstack(&[q]).unwrap();
    let e = Bars::new(c, df.schema()).unwrap_err();
    assert!(e.contains("quantity"), "{e}");
}

/// P4b-14: a bar cut short carries the quantity past the last multiple at
/// its end, as a bar `final` emits does; the next bar starts from 0.
#[test]
fn p4b_14_a_cut_bar_carries_its_running_remainder() {
    let mut c = cfg(BarKind::Sum, Some("q"), 10.0);
    c.group = None;
    c.gap_cap = Some(5.0);
    let df = df!(
        "t" => [1i64, 2, 3, 100, 101],
        "x" => [0.0; 5],
        "q" => [6.0, 7.0, 2.0, 4.0, 1.0],
        "n" => [0i64; 5],
    )
    .unwrap();
    let out = finish_of(&c, &df);
    let carry: Vec<f64> = out
        .column("carry")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    // Bar 0 closes at 13 carrying 3; bar 1, the 3 and 2 after it, is cut
    // short by the gap at 5; bar 2, the 5 after the gap, is emitted at the
    // end.
    assert_eq!(carry, [3.0, 5.0, 5.0]);
    // P4b-9: each bar's `time_known` is the clock of the row it was emitted
    // at: its close, the row that cut it, none at the end.
    let known: Vec<Option<i64>> = out
        .column("time_known")
        .unwrap()
        .i64()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(known, [Some(2), Some(100), None]);
}

/// P4b-16: `final` emits integer groups in their numeric order.
#[test]
fn p4b_16_final_orders_integer_groups_as_numbers() {
    let mut c = cfg(BarKind::Count, None, 100.0);
    c.aggregates.truncate(1);
    let df = df!(
        "t" => [1i64, 2, 3, 4],
        "g" => [10i64, 9, -5, -9],
        "x" => [1.0; 4],
    )
    .unwrap();
    let out = finish_of(&c, &df);
    let g: Vec<i64> = out
        .column("g")
        .unwrap()
        .i64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert_eq!(g, [-9, -5, 9, 10]);
}

/// P4b-1: the aggregations are compared on a load whatever text the call
/// carries, so an edited input or kind is named as the aggregates.
#[test]
fn p4b_1_a_load_compares_the_aggregations() {
    let df = frame(40, 9);
    let mut a = cfg(BarKind::Count, None, 100.0);
    a.call.insert("aggregates".into(), "open=agg0".into());
    let mut b = Bars::new(a.clone(), df.schema()).unwrap();
    b.feed(&df, None).unwrap();
    let bytes = b.save_bytes().unwrap();
    let mut other = a.clone();
    other.aggregates[0].column = Some("q".into());
    let e = Bars::load_bytes(&bytes, other, df.schema()).unwrap_err();
    assert!(e.contains("the aggregates"), "{e}");
    let mut other = a;
    other.aggregates[0].kind = AggKind::Last;
    let e = Bars::load_bytes(&bytes, other, df.schema()).unwrap_err();
    assert!(e.contains("the aggregates"), "{e}");
}

/// P4b-8: the policy for a step back shapes nothing in the state, so a
/// state saved under either loads under the other.
#[test]
fn p4b_8_a_state_loads_under_either_step_back_policy() {
    let df = frame(40, 2);
    let a = cfg(BarKind::Count, None, 7.0);
    let mut skip = a.clone();
    skip.on_step_back = Some("skip".into());
    for (from, to) in [(&a, &skip), (&skip, &a)] {
        let mut b = Bars::new(from.clone(), df.schema()).unwrap();
        b.feed(&df.slice(0, 20), None).unwrap();
        let bytes = b.save_bytes().unwrap();
        let mut r = Bars::load_bytes(&bytes, to.clone(), df.schema()).unwrap();
        let mut whole = Bars::new(to.clone(), df.schema()).unwrap();
        whole.feed(&df.slice(0, 20), None).unwrap();
        let rest = r.feed(&df.slice(20, 20), None).unwrap();
        assert!(rest.equals_missing(&whole.feed(&df.slice(20, 20), None).unwrap()));
    }
}

/// P4b-2 / P6-1: `nan_min` and `nan_max` give NaN where the bar held one,
/// as Polars' do; `min` and `max` skip it unless it is alone.
#[test]
fn p4b_2_nan_min_and_nan_max_propagate_a_nan() {
    let read = |kind, xs: Vec<Option<f64>>| {
        let t: Vec<i64> = (0..xs.len() as i64).collect();
        let df = df!("t" => t, "x" => xs).unwrap();
        let out = finish_of(&one_agg(kind, "x"), &df);
        out.column("a").unwrap().f64().unwrap().get(0)
    };
    let xs = vec![Some(1.0), Some(f64::NAN), None, Some(3.0)];
    assert!(read(AggKind::NanMax, xs.clone()).unwrap().is_nan());
    assert!(read(AggKind::NanMin, xs.clone()).unwrap().is_nan());
    assert_eq!(read(AggKind::Max, xs.clone()), Some(3.0));
    assert_eq!(read(AggKind::Min, xs), Some(1.0));
    assert_eq!(
        read(AggKind::NanMax, vec![Some(1.0), None, Some(3.0)]),
        Some(3.0)
    );
    assert_eq!(read(AggKind::NanMax, vec![None, None]), None);
}

/// P4b-18: each side of each threshold rule, and the quantity's bound.
#[test]
fn p4b_18_threshold_and_quantity_bounds_on_both_sides() {
    assert!(check_threshold(BarKind::Sum, 1e100).is_ok());
    assert!(check_threshold(BarKind::Sum, 1.0000000000000002e100).is_err());
    assert!(check_threshold(BarKind::Sum, f64::MIN_POSITIVE).is_ok());
    assert!(check_threshold(BarKind::Sum, 0.0).is_err());
    assert!(check_threshold(BarKind::Sum, -1.0).is_err());
    assert!(check_threshold(BarKind::Sum, f64::NAN).is_err());
    assert!(check_threshold(BarKind::Sum, f64::INFINITY).is_err());
    assert!(check_threshold(BarKind::Count, 9_007_199_254_740_992.0).is_ok());
    assert!(check_threshold(BarKind::Count, 9_007_199_254_740_994.0).is_err());
    assert!(check_threshold(BarKind::Count, 2.5).is_err());
    assert!(check_threshold(BarKind::Count, 3.0).is_ok());
    // A quantity past 1e100 adds 0; at 1e100 it is read.
    let q = Quantity::Float(Float64Chunked::from_slice(
        "q".into(),
        &[1e100, 1.0000000000000002e100],
    ));
    let mut buf = [0.0; 2];
    assert_eq!(q.at(0, &mut buf), 1);
    assert_eq!(q.at(1, &mut buf), 0);
    // A row that crosses 2^53 thresholds is refused, naming the threshold.
    let mut c = cfg(BarKind::Sum, Some("q"), 1e-10);
    c.aggregates.clear();
    let df = df!("t" => [1i64], "g" => ["a"], "q" => [1e7]).unwrap();
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    let e = b.feed(&df, None).unwrap_err().to_string();
    assert!(e.contains("2^53 thresholds"), "{e}");
    // One under it is taken.
    let df = df!("t" => [1i64], "g" => ["a"], "q" => [1e5]).unwrap();
    let mut b = Bars::new(c, df.schema()).unwrap();
    assert_eq!(b.feed(&df, None).unwrap().height(), 1);
    // A stream whose quantities are all 0 closes no bar and holds one open.
    let mut c = cfg(BarKind::Sum, Some("q"), 1.0);
    c.aggregates.clear();
    let df = df!("t" => [1i64, 2, 3], "g" => ["a"; 3], "q" => [0.0; 3]).unwrap();
    let mut b = Bars::new(c, df.schema()).unwrap();
    assert_eq!(b.feed(&df, None).unwrap().height(), 0);
    assert_eq!(b.finish(None).unwrap().height(), 1);
}

/// P6-7: `finish` under a limit emits only the open bars it still wants, in
/// key order, and leaves the rest open, so a slice's state is the state
/// after its last bar.
#[test]
fn p6_7_a_limited_finish_leaves_the_bars_past_it_open() {
    let mut c = cfg(BarKind::Count, None, 4.0);
    c.aggregates.truncate(1);
    let df = df!(
        "t" => (0..10i64).collect::<Vec<_>>(),
        "g" => ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
        "x" => [1.0; 10],
    )
    .unwrap();
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    assert_eq!(b.feed(&df, None).unwrap().height(), 2);
    let one = b.finish(Some(1)).unwrap();
    assert_eq!(one.height(), 1);
    assert_eq!(one.column("g").unwrap().str().unwrap().get(0), Some("a"));
    // "b"'s open bar is still open, in the state too.
    let bytes = b.save_bytes().unwrap();
    let mut r = Bars::load_bytes(&bytes, c, df.schema()).unwrap();
    let rest = r.finish(None).unwrap();
    assert_eq!(rest.height(), 1);
    assert_eq!(rest.column("g").unwrap().str().unwrap().get(0), Some("b"));
    assert_eq!(rest.column("bar").unwrap().i64().unwrap().get(0), Some(1));
}

/// The stale rows a monotone close's closed groups dropped stay in the
/// state's total, which the run's notice reads (review 584, P4b-15).
#[test]
fn the_skip_total_keeps_the_closed_groups() {
    let mut c = cfg(BarKind::Count, None, 2.0);
    c.monotone = true;
    c.on_step_back = Some("skip".into());
    let days = 20;
    let mut t = Vec::new();
    let mut g = Vec::new();
    for d in 0..days {
        for clock in [1.0, 3.0, 2.0, 4.0] {
            t.push(clock);
            g.push(d as i64);
        }
    }
    let n = t.len();
    let df = df!(
        "t" => t,
        "g" => g,
        "x" => vec![1.0; n],
        "n" => vec![1.0; n],
    )
    .unwrap();
    let mut bars = Bars::new(c.clone(), df.schema()).unwrap();
    bars.feed(&df, None).unwrap();
    assert_eq!(bars.total_skipped_step_back(), days);
    let said = bars.take_step_back_notices();
    assert!(
        said[0].contains(&format!("across {days} groups"))
            && said[0].contains(&format!("{days} in all in the state")),
        "{said:?}"
    );
    let bytes = bars.save_bytes().unwrap();
    let loaded = Bars::load_bytes(&bytes, c, df.schema()).unwrap();
    assert_eq!(loaded.total_skipped_step_back(), days);
}

/// Review 2026-12-05, IMP-12 (PLAN 632): an open bar's exact sum crafted
/// as two parts of the largest double, sealed again. Each part is finite,
/// but their sum is not: the canonical form's loop read `inf - inf`, grew
/// its list on every NaN and indexed past its forty parts, a panic at
/// load. Refused as damaged, where the file as saved loads.
#[test]
fn an_exact_sum_whose_parts_overflow_is_refused_at_load() {
    let c = cfg(BarKind::Count, None, 1000.0);
    let df = frame(50, 3);
    let mut b = Bars::new(c.clone(), df.schema()).unwrap();
    let _ = b.feed(&df, None).unwrap();
    let bytes = b.save_bytes().unwrap();
    assert!(Bars::load_bytes(&bytes, c.clone(), df.schema()).is_ok());
    let raw = crate::checksum::crafted(&bytes, |v| {
        let exact = crate::checksum::field(crate::checksum::field(v, "SumFloat"), "exact");
        *exact = rmpv::Value::Array(vec![rmpv::Value::F64(f64::MAX); 2]);
    });
    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        Bars::load_bytes(&raw, c.clone(), df.schema()).map(|_| ())
    }));
    match got {
        Ok(Err(e)) => assert!(e.contains("damaged"), "{e}"),
        Ok(Ok(())) => panic!("loaded"),
        Err(_) => panic!("panicked at load"),
    }
}
