//! The event window's bookkeeping against a timeline written out: rows at
//! 0, 1, 3, 5, 9 and 10, the older block's rows held as ages before `t_m`,
//! the newer block's as gaps.

use super::*;

/// A window of the given rows' times, `t_m = 4`, the first `old` rows in the
/// older block, read at `now`; `marks` per row for `n` nodes.
fn window(times: &[f64], old: usize, now: f64, n: usize, marks: &[&[f64]]) -> EventWindow {
    let t_m = 4.0;
    let mut w = EventWindow::new(n, 1, false);
    w.old = old;
    for (r, &t) in times.iter().enumerate() {
        w.time.push_back(if r < old {
            t_m - t
        } else if r == old {
            t - t_m
        } else {
            t - times[r - 1]
        });
        w.weight.push_back(1.0);
        w.marks.extend(marks[r].iter().copied());
        w.fwd.push_back(0.0);
    }
    w.since = now - t_m;
    w.last = if times.len() > old {
        now - times[times.len() - 1]
    } else {
        w.since
    };
    w.recount(n);
    w
}

const TIMES: [f64; 6] = [0.0, 1.0, 3.0, 5.0, 9.0, 10.0];

#[test]
fn the_gap_before_a_row_is_the_clock_from_the_row_before() {
    for old in [0, 2, 3, 5, 6] {
        let w = window(&TIMES, old, 12.0, 1, &[&[0.0][..]; 6]);
        for r in 1..TIMES.len() {
            let want = TIMES[r] - TIMES[r - 1];
            // With no older rows, row 0 is the block's first newer row and
            // its time is its offset from `t_m`.
            assert_eq!(w.gap_before(r), want, "old {old}, row {r}");
        }
    }
}

#[test]
fn the_newest_rows_age_counts_from_it_and_ahead() {
    for old in [0, 3, 6] {
        let w = window(&TIMES, old, 12.0, 1, &[&[0.0][..]; 6]);
        assert_eq!(w.newest_age(0.0), 2.0, "old {old}");
        assert_eq!(w.newest_age(1.5), 3.5, "old {old}");
    }
}

#[test]
fn a_recount_is_each_nodes_rows_with_an_event() {
    let marks: [&[f64]; 6] = [
        &[1.0, 0.0],
        &[0.0, 2.0],
        &[0.5, 0.5],
        &[0.0, 0.0],
        &[3.0, 0.0],
        &[0.0, 1.0],
    ];
    let mut w = window(&TIMES, 2, 12.0, 2, &marks);
    assert_eq!(w.held, [3, 3]);
    w.held = vec![7, 7, 7];
    w.recount(2);
    assert_eq!(w.held, [3, 3]);
}

/// A node's events are pending where every one of them sits on the rows at
/// the read's own clock: rows at the same time as the newest, read at it.
#[test]
fn events_all_at_the_reads_clock_are_pending() {
    // Rows 4 and 5 share the time 9, and node 0's only event is on one.
    let times = [0.0, 1.0, 3.0, 5.0, 9.0, 9.0];
    let only_new: [&[f64]; 6] = [
        &[0.0, 1.0],
        &[0.0, 1.0],
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[1.0, 0.0],
        &[0.0, 0.0],
    ];
    for old in [0, 3, 5] {
        let w = window(&times, old, 9.0, 2, &only_new);
        assert!(w.has_pending(2, 0.0), "old {old}");
        // Read later, nothing is at the read's clock.
        assert!(!w.has_pending(2, 0.5), "old {old}");
    }
    // Node 0 with an earlier event too is not pending; node 1's are all old.
    let mut both = only_new;
    both[2] = &[1.0, 0.0];
    let w = window(&times, 3, 9.0, 2, &both);
    assert!(!w.has_pending(2, 0.0));
    // A node with no event at all is not pending.
    let none: [&[f64]; 6] = [&[0.0, 0.0]; 6];
    assert!(!window(&times, 3, 9.0, 2, &none).has_pending(2, 0.0));
    // Both of the newest rows' events count, the oldest of them too.
    let two: [&[f64]; 6] = [&[0.0], &[0.0], &[0.0], &[0.0], &[1.0], &[1.0]];
    for old in [0, 4, 5] {
        assert!(
            window(&times, old, 9.0, 1, &two).has_pending(1, 0.0),
            "old {old}"
        );
    }
    // The whole window at one time.
    let same = [9.0; 3];
    let w = window(&same, 0, 9.0, 1, &[&[0.0], &[0.0], &[1.0]]);
    assert!(w.has_pending(1, 0.0));
    let empty = window(&[], 0, 9.0, 1, &[]);
    assert!(!empty.has_pending(1, 0.0));
}

#[test]
fn a_state_saved_without_gaps_is_moved_to_them() {
    assert!(unset().is_nan());
    for old in [0, 2, 6] {
        let want = window(&TIMES, old, 12.0, 1, &[&[0.0][..]; 6]);
        // As saved before: the newer rows' times since `t_m`, no `last`.
        let mut was = want.clone();
        for (r, &t) in TIMES.iter().enumerate().skip(old) {
            was.time[r] = t - 4.0;
        }
        was.last = f64::NAN;
        was.rebase();
        assert_eq!(was.time, want.time, "old {old}");
        assert_eq!(was.last, want.last, "old {old}");
        // One with `last` is left as it is.
        let mut kept = want.clone();
        kept.rebase();
        assert_eq!(kept, want);
    }
}
