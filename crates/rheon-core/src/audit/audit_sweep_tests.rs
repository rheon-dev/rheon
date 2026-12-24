//! The audit's edges: the many-shard merge's counts, extremes and refusals,
//! the digest's largest saved size, the sketch's byte figures and cap, and
//! the stamp a row of weight 0 hands on.

use super::*;
use crate::{OnlineModel, Stamp, WindowClosed};

fn plain(k: usize) -> AuditCfg {
    AuditCfg {
        n_columns: k,
        pairs: false,
        distinct_cap: 64,
        gap_cap: None,
        has_clock: false,
        distinct: None,
    }
}

fn sketched(
    k: usize,
    precision: Option<u8>,
    window_rows: Option<usize>,
    window_clock: Option<f64>,
    closed: WindowClosed,
) -> AuditCfg {
    AuditCfg {
        has_clock: window_clock.is_some(),
        distinct: Some(Box::new(AuditDistinctCfg {
            precision,
            window_rows,
            window_clock,
            closed,
            max_state_bytes: None,
        })),
        ..plain(k)
    }
}

fn fed(c: &AuditCfg, xs: &[f64]) -> Audit {
    let mut m = Audit::new(c.clone()).unwrap();
    for &v in xs {
        m.step(&vec![v; c.n_columns], &[], 1.0, 1.0);
    }
    m
}

/// Shards merged at once count each kind of row as the rows of them all, and
/// hold the extremes of the usable values alone: a shard with none moves
/// neither.
#[test]
fn many_shards_counts_and_extremes_are_those_of_all_their_rows() {
    let (inf, past) = (f64::INFINITY, 1e101);
    let shards: [&[f64]; 4] = [
        &[NULL, NULL, f64::NAN, inf, 5.0],
        &[NULL, NULL, NULL, f64::NAN, -inf, past, past],
        &[
            NULL,
            f64::NAN,
            f64::NAN,
            inf,
            inf,
            -inf,
            -inf,
            past,
            3.0,
            9.0,
        ],
        &[inf],
    ];
    let c = plain(1);
    let built: Vec<Audit> = shards.iter().map(|s| fed(&c, s)).collect();
    let merged = Audit::merge_many_exact(&built.iter().collect::<Vec<_>>()).unwrap();
    let got = merged.column(0);
    let all = shards.concat();
    let count = |f: fn(&f64) -> bool| all.iter().filter(|&v| f(v)).count() as u64;
    assert_eq!(got.null, count(|v| is_null(*v)));
    assert_eq!(got.nan, count(|v| v.is_nan() && !is_null(*v)));
    assert_eq!(got.pos_inf, count(|v| *v == f64::INFINITY));
    assert_eq!(got.neg_inf, count(|v| *v == f64::NEG_INFINITY));
    assert_eq!(got.beyond, count(|v| v.is_finite() && *v > 1e100));
    assert_eq!(got.count, 3);
    assert_eq!((got.min, got.max), (3.0, 9.0));

    // With no usable value anywhere there is no extreme, and a row learned
    // after the merge is both.
    let none: Vec<Audit> = [&[NULL][..], &[inf][..]]
        .iter()
        .map(|s| fed(&c, s))
        .collect();
    let mut merged = Audit::merge_many_exact(&none.iter().collect::<Vec<_>>()).unwrap();
    assert!(merged.column(0).min.is_nan() && merged.column(0).max.is_nan());
    merged.step(&[-4.0], &[], 1.0, 1.0);
    assert_eq!((merged.column(0).min, merged.column(0).max), (-4.0, -4.0));
}

/// A shard whose distinct values passed `distinct_cap` leaves the merge
/// without an exact count, though the counters the shards keep fit within it;
/// shards that all held every value keep one.
#[test]
fn many_shards_with_one_past_its_cap_have_no_distinct_count() {
    let c = AuditCfg {
        distinct_cap: 2,
        ..plain(1)
    };
    let past = fed(&c, &[1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
    let held = fed(&c, &[1.0, 1.0]);
    assert_eq!(past.column(0).distinct, None);
    assert_eq!(held.column(0).distinct, Some(1));
    for shards in [[&past, &held], [&held, &past]] {
        let merged = Audit::merge_many_exact(&shards).unwrap();
        assert_eq!(merged.column(0).distinct, None);
    }
    let merged = Audit::merge_many_exact(&[&held, &fed(&c, &[2.0])]).unwrap();
    assert_eq!(merged.column(0).distinct, Some(2));
}

/// The many-shard merge takes shards of one setting: any one setting apart
/// refuses it, and so does a distinct window.
#[test]
fn many_shards_of_another_setting_are_refused() {
    let base = sketched(2, Some(10), None, None, WindowClosed::Right);
    let merge = |a: &AuditCfg, b: &AuditCfg| {
        let (a, b) = (fed(a, &[1.0]), fed(b, &[2.0]));
        Audit::merge_many_exact(&[&a, &b]).map(|_| ())
    };
    assert_eq!(merge(&base, &base), Ok(()));
    let apart = [
        (
            "columns",
            AuditCfg {
                n_columns: 1,
                ..base.clone()
            },
        ),
        (
            "pairs",
            AuditCfg {
                pairs: true,
                ..base.clone()
            },
        ),
        (
            "distinct_cap",
            AuditCfg {
                distinct_cap: 65,
                ..base.clone()
            },
        ),
        (
            "clock",
            AuditCfg {
                has_clock: true,
                ..base.clone()
            },
        ),
        (
            "precision",
            sketched(2, Some(11), None, None, WindowClosed::Right),
        ),
        (
            "window of rows",
            sketched(2, Some(10), Some(5), None, WindowClosed::Right),
        ),
    ];
    for (what, other) in apart {
        let said = merge(&base, &other).expect_err(what);
        assert!(said.contains("different settings"), "{what}: {said}");
    }
    let windowed = sketched(2, Some(10), Some(5), None, WindowClosed::Right);
    let said = merge(&windowed, &windowed).expect_err("windowed shards");
    assert!(said.contains("windowed"), "{said}");
}

/// A saved digest holds at most one centroid more than the compression, a
/// fold's most; one past that is no fold's and is refused.
#[test]
fn a_digest_holds_at_most_a_folds_centroids() {
    let digest = |n: usize| Digest {
        centroids: (0..n).map(|i| (i as f64, 1.0)).collect(),
        buffer: Vec::new(),
    };
    let most = COMPRESSION as usize + 1;
    assert!(digest(most).has_shape());
    assert!(!digest(most + 1).has_shape());
}

/// A plain sketch's fixed bytes are a register a byte, `2^p` a column, and
/// none without one.
#[test]
fn a_plain_sketchs_fixed_bytes_are_its_registers() {
    let c = sketched(3, Some(10), None, None, WindowClosed::Right);
    assert_eq!(c.hll_fixed_bytes(), 3 * 1024);
    assert_eq!(plain(3).hll_fixed_bytes(), 0);
}

/// A row of weight 0 takes no place in a clock window: a stamp handed for it
/// is not the next row's, which is placed a step past the last.
#[test]
fn a_stamp_handed_for_a_row_of_weight_zero_is_not_the_next_rows() {
    let c = sketched(1, Some(10), None, Some(10.0), WindowClosed::Right);
    let approx = |restarts: bool| {
        let mut m = Audit::new(c.clone()).unwrap();
        m.stamp_next(Stamp::from(0.0));
        m.step(&[1.0], &[], 0.0, 1.0);
        m.stamp_next(Stamp::from(1000.0));
        if restarts {
            // A restart drops the stamp as well.
            m.restart();
        } else {
            m.step(&[2.0], &[], 1.0, 0.0);
        }
        m.step(&[3.0], &[], 1.0, 1.0);
        m.step(&[4.0], &[], 1.0, 1.0);
        m.column(0).approx_distinct.unwrap().round()
    };
    // 1, 3 and 4 lie within 10 units of each other.
    assert_eq!(approx(false), 3.0);
    assert_eq!(approx(true), 3.0);
}

/// The half-cap notice's latch starts unset, and setting it sets it; an
/// audit with no sketch has none.
#[test]
fn the_state_warning_latch_is_set_by_marking_it() {
    let mut m = fed(
        &sketched(1, Some(10), Some(4), None, WindowClosed::Right),
        &[1.0],
    );
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    let mut none = fed(&plain(1), &[1.0]);
    none.mark_state_warned();
    assert!(!none.state_warned());
}

/// A sliding sketch holds an entry's bytes more for each live entry, under
/// the cap it was last given; a row adds at most an entry a column. A plain
/// sketch and none hold nothing the rows size.
#[test]
fn a_sliding_sketch_says_what_it_holds_and_what_a_row_can_add() {
    for (rows, clock, entry) in [
        (Some(100), None, HLL_ROW_ENTRY_BYTES),
        (None, Some(100.0), HLL_CLOCK_ENTRY_BYTES),
    ] {
        let c = sketched(3, Some(10), rows, clock, WindowClosed::Right);
        let mut m = Audit::new(c).unwrap();
        let (empty, cap) = m.held_state().unwrap();
        assert_eq!(cap, 256 * 1024);
        assert!(empty > 0);
        m.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
        // The first row's value is a register's first entry in each column.
        assert_eq!(m.held_state(), Some((empty + 3 * entry, cap)));
        assert_eq!(m.state_row_bytes(), Some(3 * entry));
        m.set_state_cap(Some(1 << 20));
        assert_eq!(m.held_state().map(|h| h.1), Some(1 << 20));
    }
    for c in [
        plain(3),
        sketched(3, Some(10), None, None, WindowClosed::Right),
    ] {
        let m = fed(&c, &[1.0]);
        assert_eq!(m.held_state(), None);
        assert_eq!(m.state_row_bytes(), None);
    }
}

/// A clock-windowed sketch's occupancy is bounded over its window, its far
/// edge in it where the window is closed at both ends.
#[test]
fn a_clock_windows_span_is_its_own() {
    for (closed, inclusive) in [(WindowClosed::Right, false), (WindowClosed::Both, true)] {
        let m = fed(&sketched(1, Some(10), None, Some(7.5), closed), &[1.0]);
        let span = m.state_clock_span().unwrap();
        assert_eq!((span.span, span.span_ns), (7.5, None));
        assert_eq!(
            (span.inclusive, span.clears_on_gap),
            (inclusive, false),
            "{closed:?}"
        );
    }
    let rows = sketched(1, Some(10), Some(4), None, WindowClosed::Right);
    assert!(fed(&rows, &[1.0]).state_clock_span().is_none());
}
