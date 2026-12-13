//! The extrema (task 561) against their definition: the `since` event read
//! by stamp, both sides of each threshold, the bound on a queue's bytes, and
//! a resume at every row to the bit. The extrema without an event are also
//! in the brute force of `windows.rs`'s tests (`all_kernels`).
use rheon_core::{ClockCfg, OnClockReset};

use super::*;

fn cfg() -> ClockCfg {
    ClockCfg {
        gap_cap: 1e6,
        on_clock_reset: OnClockReset::Error,
        session_gap: None,
        min_backwards_jump: 0.0,
    }
}

fn kernel(window: Option<f64>, closed: Closed, since: Option<usize>) -> KernelDef {
    KernelDef {
        ties: crate::windows::Ties::Instant,
        direction: Direction::Backward,
        half_life: f64::INFINITY,
        window_size: window,
        window_ns: window.map(|w| (w * 1e9).round() as i64),
        closed,
        since,
    }
}

fn op(stat: Stat, partial: Partial, cap: Option<u64>) -> OpDef {
    OpDef {
        kernel: 0,
        stat,
        input: 0,
        min_samples: 1,
        partial,
        bias: false,
        quantile: None,
        max_state_bytes: cap,
        interpolation: None,
        rank_method: None,
        quantile_center: QuantileCenter::default(),
    }
}

/// A row: its stamp, its value (NaN null) and whether it is an event.
type R = (f64, f64, bool);

/// The core's outputs, saved and loaded between rows at `save_every`, and
/// drained every `every` rows.
fn run(k: &KernelDef, ops: &[OpDef], rows: &[R], every: usize, save_every: usize) -> Vec<Vec<f64>> {
    let mut core = Windows::new(vec![k.clone()], ops.to_vec(), cfg()).unwrap();
    let mut out = vec![Vec::new(); ops.len()];
    let take = |e: Emitted, out: &mut Vec<Vec<f64>>| {
        for (a, b) in out.iter_mut().zip(e.values) {
            a.extend(b);
        }
    };
    for (i, &(t, x, ev)) in rows.iter().enumerate() {
        let group = core.group(None);
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[x, if ev { 1.0 } else { 0.0 }],
            accept: true,
            lists: &[],
        })
        .unwrap();
        if (i + 1) % every == 0 {
            take(core.drain(), &mut out);
        }
        if (i + 1) % save_every == 0 {
            let bytes = rmp_serde::to_vec_named(&core).unwrap();
            core = rmp_serde::from_slice(&bytes).unwrap();
            core.check().unwrap();
        }
    }
    take(core.finish(), &mut out);
    out
}

/// The definition: the extremum of the values at the stamps the window
/// holds, at or after the last stamp holding an event (any of its rows), with
/// the earliest row winning a tie; null with none, and under
/// `partial = "null"` where the span since the stream's start or the event
/// is short of the window.
fn brute(k: &KernelDef, o: &OpDef, rows: &[R]) -> Vec<f64> {
    let max = o.stat == Stat::Max;
    let t0 = rows[0].0;
    rows.iter()
        .map(|&(t, _, _)| {
            let ev = k.since.and_then(|_| {
                rows.iter()
                    .filter(|r| r.2 && r.0 <= t)
                    .map(|r| r.0)
                    .fold(None, |a: Option<f64>, s| Some(a.map_or(s, |a| a.max(s))))
            });
            let start = ev.unwrap_or(t0);
            let near = k.closed.near(Direction::Backward);
            let far = k.closed.far(Direction::Backward);
            let inside = |s: f64| {
                let before = if near { s <= t } else { s < t };
                let after = match k.window_size {
                    None => true,
                    Some(w) => {
                        if far {
                            s >= t - w
                        } else {
                            s > t - w
                        }
                    }
                };
                before && after && ev.is_none_or(|e| s >= e)
            };
            let v = rows
                .iter()
                .filter(|r| inside(r.0) && crate::stream::usable(r.1))
                .fold(f64::NAN, |a, r| extrema::pick(max, false, a, r.1));
            let whole = k.window_size.is_none_or(|w| t - start >= w);
            if !whole && o.partial == Partial::Null {
                f64::NAN
            } else {
                v
            }
        })
        .collect()
}

fn stream(seed: u64, n: usize) -> Vec<R> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let mut t = 0.0;
    (0..n)
        .map(|_| {
            // A repeated stamp a third of the time.
            if next() % 3 != 0 {
                t += [0.5, 1.0, 2.0][next() % 3];
            }
            let x = match next() % 9 {
                0 => f64::NAN,
                1 => 0.0,
                2 => -0.0,
                3 => f64::INFINITY,
                v => (v as f64 - 5.0) * [1.0, 0.5][next() % 2],
            };
            (t, x, next() % 7 == 0)
        })
        .collect()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn since_matches_its_definition_by_stamp_in_every_form() {
    for seed in 1..6 {
        let rows = stream(seed, 300);
        for window in [None, Some(3.0), Some(0.5)] {
            for closed in [Closed::Right, Closed::Left, Closed::Both, Closed::Neither] {
                for since in [None, Some(1)] {
                    let k = kernel(window, closed, since);
                    let partial = if window.is_some() {
                        Partial::Null
                    } else {
                        Partial::Keep
                    };
                    let ops = [
                        op(Stat::Max, Partial::Keep, None),
                        op(Stat::Min, partial, None),
                    ];
                    let whole = run(&k, &ops, &rows, rows.len() + 1, rows.len() + 1);
                    for (o, got) in ops.iter().zip(&whole) {
                        let want = brute(&k, o, &rows);
                        let at = got
                            .iter()
                            .zip(&want)
                            .position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(
                            at.is_none(),
                            "seed {seed} {window:?} {closed:?} since {since:?} {:?} row {:?}: \
                             {:?} against {:?}",
                            o.stat,
                            at,
                            at.map(|i| got[i]),
                            at.map(|i| want[i])
                        );
                    }
                    // Chunked a row at a time and resumed from a save at
                    // every row, and every seventh: the same bits.
                    for (every, save) in [(1, 1), (7, 7), (50, 3)] {
                        let other = run(&k, &ops, &rows, every, save);
                        for (a, b) in whole.iter().zip(&other) {
                            assert!(same_bits(a, b), "seed {seed} {window:?} {closed:?} {every}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_event_anywhere_in_a_stamp_starts_the_run_at_that_stamp() {
    let k = kernel(None, Closed::Right, Some(1));
    let ops = [op(Stat::Max, Partial::Keep, None)];
    // The event is the stamp's last row: its first row, 9.0, is in the run,
    // and the earlier stamp's 20.0 is not.
    let rows = [
        (0.0, 20.0, false),
        (1.0, 9.0, false),
        (1.0, 3.0, true),
        (2.0, 4.0, false),
    ];
    assert_eq!(run(&k, &ops, &rows, 1, 100)[0], vec![20.0, 9.0, 9.0, 9.0]);
    // Under "left" the event's stamp is null: its own rows are out of its
    // window, and the event emptied the rest.
    let k = kernel(None, Closed::Left, Some(1));
    let got = run(&k, &ops, &rows, 1, 100)[0].clone();
    assert!(
        got[0].is_nan() && got[1].is_nan() && got[2].is_nan(),
        "{got:?}"
    );
    assert_eq!(got[3], 9.0);
}

#[test]
fn a_window_since_an_event_is_whole_from_one_window_on() {
    let ops = [op(Stat::Max, Partial::Null, None)];
    let k = kernel(Some(2.0), Closed::Right, Some(1));
    // The stream's start at 0 and an event at 10: a row exactly 2.0 after
    // either is whole, one a nanosecond short of it is not.
    let short = 12.0 - 1e-9;
    let rows = [
        (0.0, 1.0, false),
        (2.0 - 1e-9, 1.0, false),
        (2.0, 1.0, false),
        (10.0, 5.0, true),
        (short, 3.0, false),
        (12.0, 2.0, false),
    ];
    let got = run(&k, &ops, &rows, 1, 100)[0].clone();
    assert!(got[0].is_nan() && got[1].is_nan(), "{got:?}");
    assert_eq!(got[2], 1.0);
    assert!(got[3].is_nan() && got[4].is_nan(), "{got:?}");
    assert_eq!(got[5], 3.0);
}

#[test]
fn a_queue_past_its_cap_is_refused_at_the_row_that_takes_it_there() {
    let k = kernel(Some(1e6), Closed::Right, None);
    let row = extrema::row_bytes(1, false, 1);
    // A cap of exactly `rows` rows takes them, and refuses the next.
    let rows_cap = 10;
    let cap = (row * rows_cap) as u64;
    let mut core = Windows::new(
        vec![k],
        vec![op(Stat::Max, Partial::Keep, Some(cap))],
        cfg(),
    )
    .unwrap();
    for i in 0..=rows_cap {
        let group = core.group(None);
        let r = core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(i as f64)),
            session: None,
            values: &[1.0],
            accept: true,
            lists: &[],
        });
        if i < rows_cap {
            assert!(r.is_ok(), "row {i}");
        } else {
            match r {
                Err(Refusal::OverCap {
                    rows,
                    row_bytes,
                    cap: c,
                    ..
                }) => assert_eq!((rows, row_bytes, c), (rows_cap + 1, row, cap)),
                other => panic!("{other:?}"),
            }
        }
    }
    assert_eq!(core.extremum_caps(), vec![(0, row, cap)]);
}

#[test]
fn what_an_extremum_cannot_run_is_refused_by_name() {
    let ahead = KernelDef {
        direction: Direction::Forward,
        ..kernel(Some(2.0), Closed::Right, Some(1))
    };
    let e = ahead.check().unwrap_err();
    assert!(e.contains("reverse=True"), "{e}");
    let decayed = KernelDef {
        half_life: 3.0,
        ..kernel(Some(2.0), Closed::Right, None)
    };
    let e = Windows::new(
        vec![decayed],
        vec![op(Stat::Max, Partial::Keep, None)],
        cfg(),
    )
    .unwrap_err();
    assert!(e.contains("half-life must be inf"), "{e}");
    let e = Windows::new(
        vec![kernel(None, Closed::Right, Some(1))],
        vec![op(Stat::Sum, Partial::Keep, None)],
        cfg(),
    )
    .unwrap_err();
    assert!(
        e.contains("only rolling_max and rolling_min take since"),
        "{e}"
    );
    let e = Windows::new(
        vec![kernel(Some(2.0), Closed::Right, None)],
        vec![op(Stat::Max, Partial::Keep, Some(0))],
        cfg(),
    )
    .unwrap_err();
    assert!(e.contains("above 0"), "{e}");
    // 64 MiB and past it are taken: the run's max_total_bytes bounds an
    // operator's cap (PLAN 700), and the core reports the largest.
    for cap in [64 << 20, (64 << 20) + 1, 1 << 40] {
        let w = Windows::new(
            vec![kernel(Some(2.0), Closed::Right, None)],
            vec![op(Stat::Max, Partial::Keep, Some(cap))],
            cfg(),
        )
        .unwrap();
        assert_eq!(w.largest_cap(), cap);
    }
}

/// The flush's completeness test gated on `since` (`complete_at`, W13
/// budgets) against `extrema::complete` itself, at every row of streams
/// with repeated stamps and events, in every `closed`, with and without a
/// window: a kernel without `since` never has a queue's `since_off` set, so
/// the window test alone answers as the extrema's does; with `since` the
/// two are one call. Both sides of the window's edge are read at each row.
#[test]
fn the_flush_completeness_gated_on_since_agrees_with_the_extrema_test() {
    let closed = [Closed::Right, Closed::Left, Closed::Both, Closed::Neither];
    let mut checked = [0usize; 2];
    for seed in 1..4 {
        let rows = stream(seed, 200);
        for window in [None, Some(2.0), Some(5.5)] {
            for &c in &closed {
                for since in [None, Some(1)] {
                    let k = kernel(window, c, since);
                    let ops: Vec<OpDef> = match since {
                        Some(_) => vec![op(Stat::Max, Partial::Keep, None)],
                        // A mean under an infinite half-life needs a window.
                        None => [Stat::Sum, Stat::Max, Stat::Mean]
                            .into_iter()
                            .take(if window.is_some() { 3 } else { 2 })
                            .map(|s| op(s, Partial::Null, None))
                            .collect(),
                    };
                    let mut core = Windows::new(vec![k.clone()], ops, cfg()).unwrap();
                    for &(t, x, ev) in &rows {
                        let group = core.group(None);
                        core.push(&RowIn {
                            group,
                            clock: Some(ClockValue::F64(t)),
                            session: None,
                            values: &[x, if ev { 1.0 } else { 0.0 }],
                            accept: true,
                            lists: &[],
                        })
                        .unwrap();
                        let g = &core.groups[group];
                        let q = &g.queues[0];
                        if since.is_none() {
                            assert_eq!(q.since_off, None, "{k:?}");
                        }
                        let w = window.unwrap_or(1.0);
                        for (tau, off) in [
                            (g.tau, g.off),
                            (w, g.off),
                            (w - 0.25, g.off - 1),
                            (g.tau + w, g.off + 3),
                        ] {
                            assert_eq!(
                                complete_at(&k, q, tau, off, g.form),
                                extrema::complete(&k, q, tau, off, g.form),
                                "{k:?} at tau {tau}, off {off}"
                            );
                        }
                        checked[usize::from(q.since_off.is_some())] += 1;
                    }
                }
            }
        }
    }
    // Both forms of a queue were read: with an event's offset and without.
    assert!(checked.iter().all(|&n| n > 0), "{checked:?}");
}

/// P1a-7: the rows a capped queue holds once a row is taken are worked out
/// before anything moves, and are the rows it then holds, on every row:
/// both directions, every `closed`, ties under either `ties` setting
/// (task 675), a `since` event, two groups, a gap past the cap and a session
/// change. A queue whose cap one row passes
/// refuses that row with the core as it was, to the byte, and takes the
/// rows after it that fit.
#[test]
fn a_queue_is_measured_with_the_row_before_the_row_is_taken() {
    let cfg = ClockCfg {
        gap_cap: 5.0,
        ..cfg()
    };
    let mut kernels = Vec::new();
    let mut ops = Vec::new();
    for direction in [Direction::Backward, Direction::Forward] {
        for closed in [Closed::Right, Closed::Left, Closed::Both, Closed::Neither] {
            for since in [None, Some(1)] {
                if since.is_some() && direction == Direction::Forward {
                    continue;
                }
                for ties in [Ties::Instant, Ties::Prefix] {
                    ops.push(OpDef {
                        kernel: kernels.len(),
                        ..op(Stat::Max, Partial::Keep, Some(1 << 20))
                    });
                    kernels.push(KernelDef {
                        direction,
                        ties,
                        ..kernel(Some(1.5), closed, since)
                    });
                }
            }
        }
    }
    let mut core = Windows::new(kernels.clone(), ops.clone(), cfg).unwrap();
    core.set_grouped(true);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut t = 0.0;
    let mut checked = 0;
    let mut sessions: HashMap<String, u64> = HashMap::new();
    for i in 0..3000 {
        let u = next();
        t += if u < 0.3 {
            0.0
        } else if u < 0.31 {
            7.0
        } else {
            0.25 * (next() * 4.0).floor()
        };
        let key = format!("g{}", usize::from(next() < 0.4));
        let gi = core.group(Some(&key));
        let session = u64::from(i >= 2000);
        // A group's first row in the new session ends its windows.
        let new_session = sessions.insert(key, session).is_some_and(|s| s != session);
        let values = [next(), if next() < 0.05 { 1.0 } else { 0.0 }];
        let row = RowIn {
            group: gi,
            clock: Some(ClockValue::F64(t)),
            session: Some(session),
            values: &values,
            accept: true,
            lists: &[],
        };
        let g = &core.groups[gi];
        let new_stamp = g.stamp != row.clock;
        let off = t.to_bits() as i64;
        // The clocks' verdict, as `push` takes it, without moving them.
        let ends = g.restart
            || g.last_raw
                .is_some_and(|l| super::past_cap(ClockValue::F64(t), l, 5.0))
            || new_session;
        let want: Vec<usize> = (0..kernels.len())
            .map(|ki| {
                let event = kernels[ki].since.is_some() && values[1] == 1.0;
                extrema::rows_after(
                    &kernels[ki],
                    g,
                    ki,
                    off,
                    OffForm::Bits,
                    new_stamp,
                    event,
                    ends,
                )
            })
            .collect();
        core.push(&row).unwrap();
        let g = &core.groups[gi];
        for (ki, w) in want.iter().enumerate() {
            assert_eq!(g.queues[ki].len(), *w, "row {i} kernel {ki}");
            checked += 1;
        }
    }
    assert_eq!(checked, 3000 * kernels.len());

    // A cap of 4 rows: the fifth row at once is refused, the core untouched.
    let row = extrema::row_bytes(1, false, 1);
    let mut core = Windows::new(
        vec![kernel(Some(100.0), Closed::Right, None)],
        vec![op(Stat::Max, Partial::Keep, Some(4 * row as u64))],
        cfg,
    )
    .unwrap();
    let mut refused = 0;
    // Rows 6 to 8 start over past the gap cap and fit.
    for i in 0..9 {
        let t = if i < 6 {
            f64::from(i)
        } else {
            200.0 + f64::from(i)
        };
        let before = rmp_serde::to_vec_named(&core).unwrap();
        let group = core.group(None);
        let r = core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[1.0, 0.0],
            accept: true,
            lists: &[],
        });
        match r {
            Err(Refusal::OverCap { rows, .. }) => {
                assert_eq!(rows, 5, "row {i}");
                assert_eq!(rmp_serde::to_vec_named(&core).unwrap(), before, "row {i}");
                refused += 1;
            }
            Ok(()) => assert!(!(4..6).contains(&i), "row {i} taken"),
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(refused, 2);
}

/// A kernel that reads its row's own stamp (`ties = "prefix"` under a
/// right-closed window) has its queue measured after that read, and the
/// cap is held there: a cap of 10 rows takes ten and refuses the eleventh,
/// the first row to take the queue past half of it (the sixth) warns once
/// and the fifth, whose queue is exactly half, does not.
#[test]
fn a_queue_read_at_its_row_is_held_to_its_cap_after_the_read() {
    let k = KernelDef {
        ties: crate::windows::Ties::Prefix,
        ..kernel(Some(1e6), Closed::Right, None)
    };
    assert!(super::reads_near(&k));
    let row = extrema::row_bytes(1, false, 1);
    let rows_cap = 10;
    let cap = (row * rows_cap) as u64;
    let mut core = Windows::new(
        vec![k],
        vec![op(Stat::Max, Partial::Keep, Some(cap))],
        cfg(),
    )
    .unwrap();
    for i in 0..=rows_cap {
        let group = core.group(None);
        let r = core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(i as f64)),
            session: None,
            values: &[1.0],
            accept: true,
            lists: &[],
        });
        let warned = core.take_state_warning();
        if i < rows_cap {
            assert!(r.is_ok(), "row {i}");
        } else {
            match r {
                Err(Refusal::OverCap { rows, cap: c, .. }) => {
                    assert_eq!((rows, c), (rows_cap + 1, cap));
                }
                other => panic!("{other:?}"),
            }
        }
        // The queue holds `i + 1` rows after row `i`.
        match i {
            0..=4 => assert!(warned.is_none(), "row {i}: {warned:?}"),
            5 => assert!(
                matches!(warned, Some((crate::windows::StateOf::Window, 0, _, c)) if c == cap),
                "{warned:?}"
            ),
            _ => assert!(warned.is_none(), "row {i}: {warned:?}"),
        }
    }
}

/// The bytes the groups hold now, by their parts: each group at what it is
/// made with, its queues at the bytes the caps count, its waiting rows at
/// the size of one, and eight bytes for each row whose windows wait for the
/// stamp. Two groups, a looking-back extremum under tied stamps (its rows
/// pend) and a looking-ahead mean (its rows wait), each part nonzero and
/// told apart by a different count in each group.
#[test]
fn the_bytes_held_are_each_groups_parts() {
    let back = kernel(Some(1e6), Closed::Right, None);
    let ahead = KernelDef {
        direction: Direction::Forward,
        ..kernel(Some(1e6), Closed::Left, None)
    };
    let mut ops = vec![op(Stat::Max, Partial::Keep, None)];
    ops.push(OpDef {
        kernel: 1,
        stat: Stat::Mean,
        ..op(Stat::Mean, Partial::Keep, None)
    });
    let mut core = Windows::new(vec![back, ahead], ops, cfg()).unwrap();
    assert_eq!(core.held_bytes(), 0);
    let push = |core: &mut Windows, key: &str, t: f64| {
        let group = core.group(Some(key));
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[1.0],
            accept: true,
            lists: &[],
        })
        .unwrap();
    };
    // The stream's clock is one for every group: the stamps only rise.
    for (key, t) in [
        ("a", 0.0),
        ("a", 1.0),
        ("a", 2.0),
        ("a", 2.0),
        ("b", 2.0),
        ("a", 2.0),
        ("b", 2.0),
    ] {
        push(&mut core, key, t);
    }
    let made = core.group_bytes();
    let size = std::mem::size_of::<Wait>() as u64;
    let want: u64 = core
        .groups
        .iter()
        .map(|g| {
            let queues: u64 = g
                .queues
                .iter()
                .map(|q| extrema::queue_bytes(q) as u64)
                .sum();
            made + queues + g.waiting.len() as u64 * size + 8 * g.pending.len() as u64
        })
        .sum();
    let counts: Vec<(usize, usize, usize)> = core
        .groups
        .iter()
        .map(|g| {
            (
                g.queues.iter().map(|q| q.len()).sum(),
                g.waiting.len(),
                g.pending.len(),
            )
        })
        .collect();
    // Every part is held, and the two groups hold different numbers of each.
    assert!(
        counts.iter().all(|c| c.0 > 0 && c.1 > 0 && c.2 > 0),
        "{counts:?}"
    );
    assert_ne!(counts[0].0, counts[1].0);
    assert_ne!(counts[0].1, counts[1].1);
    assert_ne!(counts[0].2, counts[1].2);
    assert_eq!(core.held_bytes(), want, "{counts:?}");
}
