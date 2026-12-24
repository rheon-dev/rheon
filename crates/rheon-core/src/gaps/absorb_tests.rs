//! A row learned late into a snapshot, a history a row all but forgets, and
//! a row of weight 0 in the cross-moments.

use super::*;
use serde_json::Value;

/// Two snapshots' numbers agree to the rounding of the order their rows came
/// in.
fn same(a: &Value, b: &Value, at: &str) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-12 * (1.0 + x.abs()), "{at}: {x} {y}");
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{at}");
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                same(x, y, &format!("{at}[{i}]"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            assert_eq!(x.len(), y.len(), "{at}");
            for (k, x) in x {
                same(x, &y[k], &format!("{at}.{k}"));
            }
        }
        _ => assert_eq!(a, b, "{at}"),
    }
}

type Row = ([f64; 3], [Option<f64>; 3], f64);

const FIRST: [Row; 3] = [
    ([1.0, 2.0, -1.0], [Some(1.0), Some(4.0), Some(2.0)], 1.0),
    ([1.0, -1.0, 3.0], [Some(-2.0), Some(0.5), Some(1.0)], 2.0),
    ([1.0, 0.5, 0.5], [Some(3.0), Some(1.0), Some(-1.0)], 1.0),
];

fn learned(rows: &[Row], gaps: TargetGaps) -> Acc {
    let mut acc = Acc::new(3, 3, 0, false);
    for (z, y, w) in rows {
        acc.learn(z, y, 1.0, *w, gaps);
    }
    acc
}

/// A snapshot that takes a row late is the snapshot of the accumulators that
/// took it last: with every target present, with targets parting on it (a
/// Gram they shared is split) and with none.
#[test]
fn a_late_row_is_taken_as_the_live_accumulators_take_it() {
    let late: [[Option<f64>; 3]; 3] = [
        [Some(0.0), Some(2.0), Some(5.0)],
        [Some(0.0), None, Some(5.0)],
        [None, None, None],
    ];
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        for y in late {
            let row: Row = ([1.0, 3.0, 2.0], y, 1.5);
            let mut snap = learned(&FIRST, gaps).snapshot(1.0);
            snap.absorb(&row.0, &row.1, row.2, gaps);
            let rows: Vec<Row> = FIRST.into_iter().chain([row]).collect();
            let want = learned(&rows, gaps).snapshot(1.0);
            same(
                &serde_json::to_value(&snap).unwrap(),
                &serde_json::to_value(&want).unwrap(),
                &format!("{gaps:?} {y:?}"),
            );
            assert_eq!(snap.rows(), if y == [None; 3] { 4 } else { want.rows() });
            assert!(!snap.is_empty());
        }
    }
}

/// A row of no weight, or one for another number of targets, leaves a
/// snapshot as it was.
#[test]
fn a_late_row_of_no_weight_or_another_width_is_passed_over() {
    let row = [1.0, 3.0, 2.0];
    let y = [Some(1.0), Some(2.0), Some(3.0)];
    let before = learned(&FIRST, TargetGaps::OwnRows).snapshot(1.0);
    let mut snap = learned(&FIRST, TargetGaps::OwnRows).snapshot(1.0);
    for w in [0.0, -1.0, f64::NAN] {
        snap.absorb(&row, &y, w, TargetGaps::OwnRows);
        assert_eq!(snap, before, "{w}");
    }
    snap.absorb(&row, &y[..2], 1.0, TargetGaps::OwnRows);
    assert_eq!(snap, before);
    assert!(Acc::new(3, 3, 0, false).snapshot(1.0).is_empty());
}

/// Where a row all but forgets the history, a mean is taken from the row
/// back: `x − a·d`, which keeps what a mean far from the row still weighs.
#[test]
fn a_mean_all_but_forgotten_is_taken_from_the_row_back() {
    let (aj, bj) = (1e-30, 1.0);
    let mut cross = Cross::new(1, 1);
    cross.mj[0][0] = 1e20;
    cross.my[0] = 1e20;
    cross.c[0][0] = 3e30;
    cross.learn(0, &[1.0], 1.0, aj, bj);
    assert!((cross.mj[0][0] - (1.0 + 1e-10)).abs() < 1e-15);
    assert!((cross.my[0] - (1.0 + 1e-10)).abs() < 1e-15);
    // `c = a·c + a·b·dy·dz`, both deviations from the means before the row.
    let want = aj * 3e30 + aj * bj * (1.0 - 1e20) * (1.0 - 1e20);
    assert!((cross.c[0][0] - want).abs() < 1e-12 * want.abs());

    // The all-row mean the same, its history's share formed from the weight.
    let mut cross = Cross::new(1, 1);
    cross.w = 1.0;
    cross.m[0] = 1e20;
    let b = cross.share(1e-30, 1.0);
    cross.advance(&[1.0], 1e-30, 1.0, b);
    assert!((cross.m[0] - (1.0 + 1e-10)).abs() < 1e-15, "{}", cross.m[0]);
}

/// A row with no share of a target's weight moves no mean, not even by the
/// rounding of a step of 0, whether or not the history was forgotten.
#[test]
fn a_row_of_no_share_leaves_each_mean_to_the_bit() {
    for aj in [1.0, 0.0] {
        let mut cross = Cross::new(1, 1);
        // A pair a step of 0 would round afresh.
        (cross.mj[0][0], cross.mj_lo[0][0]) = (1.0, 1e-3);
        (cross.my[0], cross.my_lo[0]) = (1.0, 1e-3);
        cross.learn(0, &[7.0], 9.0, aj, 0.0);
        assert_eq!((cross.mj[0][0], cross.mj_lo[0][0]), (1.0, 1e-3), "{aj}");
        assert_eq!((cross.my[0], cross.my_lo[0]), (1.0, 1e-3), "{aj}");
    }
}

/// A snapshot's bytes are counted the same from the accumulators it is
/// formed of as from itself, with the Kish sums' low parts or without.
#[test]
fn a_snapshots_bytes_are_the_same_before_and_after_it_is_formed() {
    // At no decay a snapshot keeps the low parts, past a decay none.
    for (keep, lam) in [(false, 0.5), (true, 0.5), (false, 1.0), (true, 1.0)] {
        let mut acc = learned(&FIRST, TargetGaps::OwnRows);
        if keep {
            acc.keep_square_lo();
            assert!(acc.tm.keeps_lo());
        }
        let view = AccSnapOf { acc: &acc, lam };
        let formed = crate::Footprint::footprint(&view.owned());
        assert_eq!(view.bytes(), formed, "{keep} {lam}");
    }
}

/// A snapshot's low parts are read against live accumulators only where
/// those keep them too.
#[test]
fn a_snapshots_low_parts_need_live_ones_that_keep_them() {
    let acc = || learned(&FIRST, TargetGaps::OwnRows);
    let mut both = acc();
    both.keep_square_lo();
    let mut grams_alone = acc();
    for g in &mut grams_alone.grams.grams {
        g.keep_square_lo();
    }
    let mut moments_alone = acc();
    moments_alone.tm.keep_square_lo();
    let (with, without) = (both.snapshot(1.0), acc().snapshot(1.0));
    assert!(with.lows_follow(&both));
    assert!(without.lows_follow(&both));
    assert!(without.lows_follow(&acc()));
    assert!(!with.lows_follow(&acc()));
    assert!(!with.lows_follow(&grams_alone));
    assert!(!with.lows_follow(&moments_alone));
}

/// The weight inside a window is the weight learned since its snapshot: none
/// to read before the snapshot holds a row, and 0 where no row is left, the
/// difference is within the sum's rounding or it is no number.
#[test]
fn a_windows_weight_is_the_weight_since_its_snapshot() {
    let mut acc = Acc::new(3, 3, 0, false);
    let row = |acc: &mut Acc, w: f64| {
        acc.learn(
            &[1.0, 2.0, 3.0],
            &[Some(1.0); 3],
            1.0,
            w,
            TargetGaps::OwnRows,
        );
    };
    let empty = acc.snapshot(1.0);
    row(&mut acc, 1000.0);
    assert_eq!(acc.window_weight(&empty, 1.0), None);
    let old = acc.snapshot(1.0);
    assert_eq!(acc.window_weight(&old, 1.0), Some(0.0));
    // A row gone by half a step, with no row since: nothing.
    assert_eq!(acc.window_weight(&old, 0.5), Some(0.0));
    row(&mut acc, 3.0);
    row(&mut acc, 4.0);
    assert_eq!(acc.window_weight(&old, 1.0), Some(7.0));
    assert_eq!(acc.window_weight(&old, 0.5), Some(507.0));
    assert_eq!(acc.window_weight(&old, f64::NEG_INFINITY), Some(0.0));
    // A row lost in the sum's rounding: 1e-10 of 1000 is below 1e-12 of it.
    let old = acc.snapshot(1.0);
    row(&mut acc, 1e-10);
    assert_eq!(acc.window_weight(&old, 1.0), Some(0.0));
}

/// Accumulators are damaged where any weight a stream writes is negative or
/// any part is not as wide as its targets.
#[test]
fn accumulators_with_a_weight_no_stream_writes_are_damaged() {
    let acc = learned(&FIRST, TargetGaps::OwnRows);
    assert!(acc.has_valid_weights());
    let good = serde_json::to_value(&acc).unwrap();
    type Edit = fn(&mut Value);
    let edits: [(&str, Edit); 7] = [
        ("cross w", |v| v["cross"]["w"] = (-1.0).into()),
        ("wj", |v| v["wj"][0] = (-1.0).into()),
        ("gram w", |v| {
            v["grams"]["grams"][0]["w_sum"] = (-1.0).into()
        }),
        ("q", |v| v["tm"]["q"][0] = (-1.0).into()),
        ("q_scale", |v| v["tm"]["q_scale"] = vec![0; 2].into()),
        ("q_lo", |v| v["tm"]["q_lo"] = vec![0.0; 2].into()),
        ("held", |v| {
            v["held"] = serde_json::json!({
                "y": [[1.0], [], []], "hist": [-1.0], "w_end": [], "my": [], "my_lo": []
            });
        }),
    ];
    for (name, edit) in edits {
        let mut v = good.clone();
        edit(&mut v);
        let damaged: Acc = serde_json::from_value(v).unwrap();
        assert!(!damaged.has_valid_weights(), "{name}");
    }
}

/// What a target's held values are is kept by a clone, into empty accumulators
/// and into ones that hold others, and by a state file that has any one part
/// of them.
#[test]
fn held_values_are_cloned_and_saved_whole() {
    let mut full = Held::default();
    {
        let h = full.inner_mut();
        h.y = vec![vec![1.0, 2.0]];
        (h.hist, h.w_end) = (vec![3.0], vec![4.0]);
        (h.my, h.my_lo) = (vec![5.0], vec![6.0]);
    }
    let want = format!("{full:?}");
    assert!(
        want.contains("y: [[1.0, 2.0]]") && want.contains("my_lo: [6.0]"),
        "{want}"
    );
    assert_eq!(format!("{:?}", full.clone()), want);
    let mut other = Held::default();
    other.inner_mut().y = vec![vec![9.0]];
    for mut into in [Held::default(), other] {
        into.clone_from(&full);
        assert_eq!(format!("{into:?}"), want);
    }
    for part in ["y", "hist", "w_end", "my", "my_lo"] {
        let mut v = serde_json::json!({
            "y": [], "hist": [], "w_end": [], "my": [], "my_lo": []
        });
        v[part] = if part == "y" {
            serde_json::json!([[1.0]])
        } else {
            serde_json::json!([1.0])
        };
        let held: Held = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(serde_json::to_value(&held).unwrap(), v, "{part}");
    }
}

/// A row learned late makes each Gram forget its runs.
#[test]
fn a_late_row_makes_the_grams_forget_their_runs() {
    let mut acc = Acc::new(1, 2, 0, true);
    for _ in 0..3 {
        acc.learn(&[1.0, 2.0], &[Some(1.0)], 1.0, 1.0, TargetGaps::OwnRows);
    }
    let before = serde_json::to_value(&acc.grams).unwrap();
    acc.forget_runs();
    assert_ne!(serde_json::to_value(&acc.grams).unwrap(), before);
}

/// A block's scratch list is handed back with what it had allocated, and a
/// list that had allocated nothing makes no held state.
#[test]
fn a_scratch_list_keeps_its_allocation() {
    let mut held = Held::default();
    held.put_scratch(Vec::new());
    assert!(held.0.is_none());
    held.put_scratch(Vec::with_capacity(4));
    assert!(held.take_scratch().capacity() >= 4);
}

/// Held values that hold no target's value are cloned as none at all: no
/// state is made for them.
#[test]
fn a_clone_of_no_held_values_allocates_none() {
    let mut empty = Held::default();
    empty.inner_mut().hist = vec![1.0];
    assert!(empty.clone().0.is_none());
    let mut into = Held::default();
    into.clone_from(&empty);
    assert!(into.0.is_none());
}
