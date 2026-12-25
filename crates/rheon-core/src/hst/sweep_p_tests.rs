//! The settings' bounds and byte counts, the learned box's arithmetic, and the
//! checks a restored state passes.

#![allow(clippy::type_complexity)]

use super::*;
use crate::OnlineModel;

fn explicit() -> HalfSpaceTreesCfg {
    HalfSpaceTreesCfg {
        n_features: 2,
        n_trees: 3,
        height: 3,
        window_rows: Some(8),
        limits: vec![Some((0.0, 1.0)), Some((-1.0, 2.0))],
        min_weight: 0.0,
        seed: 5,
        group_hash: 1,
        slot: 0,
        max_state_bytes: None,
        window_clock: None,
    }
}

fn learned() -> HalfSpaceTreesCfg {
    HalfSpaceTreesCfg {
        limits: vec![None, None],
        ..explicit()
    }
}

/// The node counts and the state's bytes: 16 a node and tree, 25 of
/// counters, 64 of clock and 16 a learned feature.
#[test]
fn the_counts_and_bytes() {
    let c = explicit();
    assert_eq!((c.n_internal(), c.n_nodes()), (7, 15));
    assert!(!c.has_learned_limits());
    assert_eq!(c.state_bytes(), 3 * 15 * 16 + 25);
    let l = learned();
    assert!(l.has_learned_limits());
    assert_eq!(l.state_bytes(), 3 * 15 * 16 + 25 + 2 * 16);
    let mut clock = explicit();
    clock.window_clock = Some(2.0);
    clock.window_rows = None;
    assert_eq!(clock.state_bytes(), 3 * 15 * 16 + 25 + 64);
    let mut tall = explicit();
    tall.height = HST_MAX_HEIGHT + 1;
    assert_eq!(tall.checked_state_bytes(), None);
    assert_eq!(tall.state_bytes(), u64::MAX);
    tall.height = HST_MAX_HEIGHT;
    assert_eq!(tall.checked_state_bytes(), None, "past a 64-bit count");
    tall.n_trees = 1;
    assert_eq!(tall.state_bytes(), ((1u64 << 59) - 1) * 16 + 25);
    tall.height = 63;
    assert_eq!(tall.checked_state_bytes(), None);
    // The warm-up buffer takes the rows the cap leaves, `8 (k + 1)` each.
    let mut l = learned();
    assert_eq!(
        l.warm_row_cap(),
        ((HST_MAX_STATE_BYTES - l.state_bytes()) / 24) as usize
    );
    l.max_state_bytes = Some(l.state_bytes() + 24 * 5 + 23);
    assert_eq!(l.warm_row_cap(), 5);
    l.max_state_bytes = Some(0);
    assert_eq!(l.warm_row_cap(), usize::MAX);
}

/// Each setting is refused past its bound and taken at it.
#[test]
fn the_settings_at_their_bounds() {
    assert!(explicit().validate().is_ok());
    assert!(learned().validate().is_ok());
    let cases: [(fn(&mut HalfSpaceTreesCfg), bool); 19] = [
        (|c| c.n_features = 0, false),
        (|c| c.n_trees = 0, false),
        (|c| c.height = 0, false),
        (|c| c.height = 1, true),
        (|c| c.window_rows = Some(0), false),
        (|c| c.window_rows = Some(1), true),
        (|c| c.window_rows = None, false),
        (|c| c.window_clock = Some(1.0), false),
        (
            |c| {
                c.window_rows = None;
                c.window_clock = Some(1e-300);
            },
            true,
        ),
        (
            |c| {
                c.window_rows = None;
                c.window_clock = Some(0.0);
            },
            false,
        ),
        (
            |c| {
                c.window_rows = None;
                c.window_clock = Some(f64::INFINITY);
            },
            false,
        ),
        (|c| c.limits.pop().map_or((), |_| ()), false),
        (|c| c.limits[0] = Some((1.0, 1.0)), false),
        (|c| c.limits[0] = Some((2.0, 1.0)), false),
        (|c| c.limits[1] = Some((f64::NEG_INFINITY, 1.0)), false),
        (|c| c.limits[1] = Some((0.0, f64::INFINITY)), false),
        (|c| c.min_weight = -1.0, false),
        (|c| c.max_state_bytes = Some(0), false),
        (|c| c.max_state_bytes = Some(1 << 30), true),
    ];
    for (i, (change, ok)) in cases.iter().enumerate() {
        let mut c = explicit();
        change(&mut c);
        assert_eq!(c.validate().is_ok(), *ok, "{i}");
    }
    // The state fits a cap of its own bytes and not one byte less; learned
    // limits need a row of the warm-up buffer too.
    for (cfg, extra) in [(explicit(), 0), (learned(), 24)] {
        let need = cfg.state_bytes() + extra;
        for (cap, ok) in [(need, true), (need - 1, false)] {
            let mut c = cfg.clone();
            c.max_state_bytes = Some(cap);
            assert_eq!(c.validate().is_ok(), ok, "{extra} {cap}");
        }
    }
    let mut tall = explicit();
    tall.height = HST_MAX_HEIGHT;
    tall.max_state_bytes = Some(u64::MAX >> 1);
    assert!(tall.validate().unwrap_err().contains("overflows"));
}

/// The first index past the target, never past the last.
#[test]
fn bisect_right_is_the_upper_bound_capped_at_the_last() {
    let cum = [1.0, 2.0, 2.0, 5.0];
    for (target, want) in [
        (0.0, 0),
        (0.999, 0),
        (1.0, 1),
        (2.0, 3),
        (4.9, 3),
        (5.0, 3),
        (9.0, 3),
    ] {
        assert_eq!(bisect_right(&cum, target), want, "{target}");
    }
    assert_eq!(bisect_right(&[3.0], 9.0), 0);
    assert_eq!(bisect_right(&[], 1.0), 0);
}

/// A learned range is widened by half its span a side, a constant one by half
/// its size, and both stay finite intervals at the ends of the doubles.
#[test]
fn the_workspace_of_a_range() {
    assert_eq!(nondegenerate_bounds(1.0, 3.0), (0.0, 4.0));
    assert_eq!(nondegenerate_bounds(-2.0, -1.0), (-2.5, -0.5));
    assert_eq!(nondegenerate_bounds(4.0, 4.0), (2.0, 6.0));
    assert_eq!(nondegenerate_bounds(-4.0, -4.0), (-6.0, -2.0));
    assert_eq!(nondegenerate_bounds(0.0, 0.0), (-0.5, 0.5));
    let m = f64::MAX;
    assert_eq!(nondegenerate_bounds(-m, m), (-m, m));
    assert_eq!(nondegenerate_bounds(0.0, m), (0.0, m));
    assert_eq!(nondegenerate_bounds(m, m), (0.5 * m, m));
    assert_eq!(nondegenerate_bounds(-m, -m), (-m, -0.5 * m));
    let tiny = f64::from_bits(1);
    assert_eq!(nondegenerate_bounds(tiny, tiny), (0.5 * tiny, tiny));
    assert_eq!(nondegenerate_bounds(-tiny, -tiny), (-tiny, -0.5 * tiny));
}

/// Kish's size of the buffered weights, `(Σw)²/Σw²`, 0 with none.
#[test]
fn the_buffers_kish_size() {
    assert_eq!(warm_kish(&[], 2), 0.0);
    assert_eq!(warm_kish(&[9.0, 2.0, 9.0, 2.0], 2), 2.0);
    assert_eq!(warm_kish(&[1.0, 3.0, 1.0, 1.0], 2), 16.0 / 10.0);
    assert_eq!(warm_kish(&[1.0, f64::INFINITY], 2), 0.0);
    assert_eq!(warm_kish(&[1.0, 1e200, 1.0, 1e200], 2), 0.0);
}

/// The learned box from the definition: the first value whose cumulative
/// weight reaches `5% + 1e-9` and `95% − 1e-9` of the total, and `1.7` of the
/// distance either side of their midpoint.
fn defined_box(rows: &[(f64, f64)]) -> Option<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = rows
        .iter()
        .copied()
        .filter(|(x, w)| x.is_finite() && w.is_finite() && *w > 0.0)
        .collect();
    if v.len() < 2 {
        return None;
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let max: f64 = v.iter().map(|p| p.1).fold(0.0, f64::max);
    let total: f64 = v.iter().map(|p| p.1 / max).sum();
    let at = |share: f64| {
        let mut acc = 0.0;
        v.iter()
            .find(|p| {
                acc += p.1 / max;
                acc >= share * total
            })
            .map_or(v[v.len() - 1].0, |p| p.0)
    };
    let (lo, hi) = (at(0.05 + 1e-9), at(0.95 - 1e-9));
    if hi <= lo {
        return None;
    }
    let (centre, span) = (0.5 * lo + 0.5 * hi, hi - lo);
    Some((centre - 1.7 * span, centre + 1.7 * span))
}

/// The box is the weighted 5% and 95% quantiles' of the rows that count,
/// whatever the weights' size, ties and unusable rows among them.
#[test]
fn the_learned_box_is_the_weighted_quantiles() {
    let mut s = 3u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut pairs = Vec::new();
    for n in [2usize, 3, 19, 20, 40, 200] {
        for scale in [1.0, 0.1, 1e-300, 1e307] {
            let rows: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let x = (next() * 20.0).floor() - 10.0;
                    let w = if i % 7 == 3 {
                        0.0
                    } else {
                        scale * (1.0 + (i % 3) as f64)
                    };
                    (x, w)
                })
                .collect();
            let flat: Vec<f64> = rows.iter().flat_map(|(x, w)| [*x, *w]).collect();
            let got = weighted_quantile_bounds(&flat, 2, 0, &mut pairs);
            let want = defined_box(&rows);
            match (got, want) {
                (Some((a, b)), Some((c, d))) => {
                    assert!(
                        (a - c).abs() < 1e-9 && (b - d).abs() < 1e-9,
                        "{n} {scale}: {a} {b} vs {c} {d}"
                    );
                }
                _ => assert_eq!(got, want, "{n} {scale}"),
            }
        }
    }
    // 200 equal weights: exactly 5% each side is left out.
    let flat: Vec<f64> = (0..200).flat_map(|i| [f64::from(i), 1.0]).collect();
    let (a, b) = weighted_quantile_bounds(&flat, 2, 0, &mut pairs).unwrap();
    let (lo, hi) = (10.0, 189.0);
    assert!((a - (99.5 - 1.7 * (hi - lo))).abs() < 1e-9, "{a}");
    assert!((b - (99.5 + 1.7 * (hi - lo))).abs() < 1e-9, "{b}");
    // Unusable rows do not count, and fewer than two is no box.
    let few = [1.0, 1.0, f64::NAN, 1.0, 2.0, 0.0, 3.0, f64::INFINITY];
    assert_eq!(weighted_quantile_bounds(&few, 2, 0, &mut pairs), None);
    // A constant column is no box.
    let flat: Vec<f64> = [5.0, 1.0].repeat(30);
    assert_eq!(weighted_quantile_bounds(&flat, 2, 0, &mut pairs), None);
    // A box past the doubles falls back to the two quantiles.
    let m = f64::MAX;
    let flat = [-m, 1.0, m, 1.0];
    assert_eq!(
        weighted_quantile_bounds(&flat, 2, 0, &mut pairs),
        Some((-m, m))
    );
    // The second column reads the second column.
    let flat: Vec<f64> = (0..40).flat_map(|i| [0.0, f64::from(i), 1.0]).collect();
    let got = weighted_quantile_bounds(&flat, 3, 1, &mut pairs);
    assert!(got.is_some());
    assert_eq!(weighted_quantile_bounds(&flat, 3, 0, &mut pairs), None);
}

/// Explicit limits are kept, learned ones are the box, and a feature with no
/// box falls back to its widened range.
#[test]
fn the_final_bounds_are_the_box_or_the_range() {
    let mut c = explicit();
    c.limits = vec![Some((7.0, 8.0)), None];
    let buf: Vec<f64> = [3.0, 2.0, 1.0].repeat(30);
    let raw = [(3.0, 3.0), (2.0, 2.0)];
    assert_eq!(finalize_bounds(&c, &raw, &buf), [(7.0, 8.0), (1.0, 3.0)]);
}

fn fed(cfg: HalfSpaceTreesCfg, n: usize) -> HalfSpaceTrees {
    let mut h = HalfSpaceTrees::new(cfg).unwrap();
    for i in 0..n {
        let x = [(i % 5) as f64 * 0.3, (i % 7) as f64 * 0.5];
        h.step(&x, &[], 1.0, 1.0);
    }
    h
}

fn refused(h: &HalfSpaceTrees) -> bool {
    HalfSpaceTrees::restore(&h.state()).is_err()
}

/// Valid states restore; each damage to the masses, counters, clock, weight
/// and markers is refused.
#[test]
fn a_damaged_state_is_refused() {
    let mut oob = explicit();
    oob.window_rows = Some(8);
    let out_of_range = |n: usize| {
        let mut h = HalfSpaceTrees::new(oob.clone()).unwrap();
        for i in 0..n {
            h.step(&[5.0 + i as f64, -9.0], &[], 1.0, 1.0);
        }
        h
    };
    let mid = out_of_range(4);
    assert!(!mid.explicit_oob.is_empty());
    let done = out_of_range(9);
    assert!(done.pending_oob.is_some() && !done.first_window);
    let clean = fed(explicit(), 20);
    let mut clock = explicit();
    clock.window_rows = None;
    clock.window_clock = Some(3.0);
    let timed = fed(clock, 9);
    for h in [
        &mid,
        &done,
        &clean,
        &timed,
        &fed(learned(), 5),
        &fed(learned(), 20),
    ] {
        assert!(!refused(h), "a state as written restores");
    }
    let shape: [fn(&mut HalfSpaceTrees); 8] = [
        |h| {
            h.l.pop();
        },
        |h| {
            h.r.pop();
        },
        |h| h.counter = 8,
        |h| h.w_sum = -1.0,
        |h| h.w_sum = f64::INFINITY,
        |h| h.l[1] = -1.0,
        |h| h.r[2] = f64::NAN,
        |h| h.clock = Some(SwapClock::default()),
    ];
    for (i, change) in shape.iter().enumerate() {
        let mut bad = clean.clone();
        change(&mut bad);
        assert!(refused(&bad), "{i}");
    }
    let mut at = clean.clone();
    at.counter = 7;
    assert!(!refused(&at));
    for (i, change) in [
        (|h: &mut HalfSpaceTrees| h.clock = None) as fn(&mut HalfSpaceTrees),
        |h| h.counter = 1,
        |h| h.clock.as_mut().unwrap().start = Some(Stamp::from(f64::NAN)),
    ]
    .iter()
    .enumerate()
    {
        let mut bad = timed.clone();
        change(&mut bad);
        assert!(refused(&bad), "clock {i}");
    }
    let marks: [fn(&mut ExplicitOob); 8] = [
        |e| e.feat = 2,
        |e| {
            e.below = None;
            e.above = None;
        },
        |e| e.below = Some(f64::NAN),
        |e| e.above = Some(f64::INFINITY),
        |e| e.oob_weight = -1.0,
        |e| e.oob_weight = f64::NAN,
        |e| e.oob_weight = f64::INFINITY,
        |e| e.feat = usize::MAX,
    ];
    for (i, change) in marks.iter().enumerate() {
        let mut bad = mid.clone();
        change(&mut bad.explicit_oob[0]);
        assert!(refused(&bad), "marker {i}");
    }
    // Markers after the first window.
    let mut bad = done.clone();
    bad.explicit_oob = mid.explicit_oob.clone();
    assert!(refused(&bad));
    // Markers on a learned feature.
    let mut mixed = explicit();
    mixed.limits = vec![None, Some((0.0, 1.0))];
    let mut h = HalfSpaceTrees::new(mixed).unwrap();
    h.step(&[1.0, 9.0], &[], 1.0, 1.0);
    assert!(!refused(&h));
    let mut bad = h.clone();
    bad.explicit_oob[0].feat = 0;
    assert!(refused(&bad));
    let notice: [fn(&mut LimitsOutOfRange); 12] = [
        |n| n.oob_share = -0.1,
        |n| n.oob_share = 1.1,
        |n| n.oob_share = f64::NAN,
        |n| n.first_feature = 2,
        |n| n.n_features_out = 0,
        |n| n.n_features_out = 3,
        |n| n.configured = (1.0, 0.0),
        |n| n.configured = (1.0, 1.0),
        |n| n.configured = (f64::NEG_INFINITY, 0.0),
        |n| n.configured = (0.0, f64::INFINITY),
        |n| {
            n.below = None;
            n.above = None;
        },
        |n| n.below = Some(f64::NAN),
    ];
    for (i, change) in notice.iter().enumerate() {
        let mut bad = done.clone();
        change(bad.pending_oob.as_mut().unwrap());
        assert!(refused(&bad), "notice {i}");
    }
    let mut bad = done.clone();
    bad.pending_oob.as_mut().unwrap().above = Some(f64::NAN);
    assert!(refused(&bad));
    let mut ok = done.clone();
    ok.pending_oob.as_mut().unwrap().oob_share = 0.0;
    ok.pending_oob.as_mut().unwrap().n_features_out = 2;
    assert!(!refused(&ok));
    // A notice while the first window is open.
    let mut bad = mid.clone();
    bad.pending_oob = done.pending_oob.clone();
    assert!(refused(&bad));
    // A notice on a feature of learned limits.
    let mut mixed = explicit();
    mixed.limits = vec![None, Some((0.0, 1.0))];
    let mut h = HalfSpaceTrees::new(mixed).unwrap();
    for i in 0..10 {
        h.step(&[f64::from(i), 9.0], &[], 1.0, 1.0);
    }
    assert!(h.pending_oob.is_some() && !refused(&h));
    let mut bad = h.clone();
    bad.pending_oob.as_mut().unwrap().first_feature = 0;
    assert!(refused(&bad));
}

/// The learned state is checked in the warm-up and after it.
#[test]
fn a_damaged_learned_state_is_refused() {
    let warm = fed(learned(), 5);
    let empty = fed(learned(), 0);
    let done = fed(learned(), 20);
    for h in [&warm, &empty, &done] {
        assert!(!refused(h));
    }
    let breaks: [fn(&mut HalfSpaceTrees); 9] = [
        |h| h.warm_buf[0] = f64::NAN,
        |h| h.warm_buf[2] = f64::INFINITY,
        |h| h.warm_buf[2] = -1.0,
        |h| h.learned_limits = Some(vec![(0.0, 1.0)]),
        |h| h.learned_limits = Some(vec![(f64::NAN, 1.0), (0.0, 1.0)]),
        |h| h.learned_limits = Some(vec![(0.0, f64::INFINITY), (0.0, 1.0)]),
        |h| h.learned_limits = Some(vec![(2.0, 1.0), (0.0, 1.0)]),
        |h| h.warm_buf.clear(),
        |h| h.n_learned = 0,
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = warm.clone();
        change(&mut bad);
        assert!(refused(&bad), "warm {i}");
    }
    let mut at = warm.clone();
    at.learned_limits = Some(vec![(1.0, 1.0), (0.0, 1.0)]);
    assert!(!refused(&at), "a range of one value is one in the warm-up");
    let mut bad = empty.clone();
    bad.learned_limits = Some(vec![(0.0, 1.0), (0.0, 1.0)]);
    assert!(refused(&bad));
    let mut bad = empty.clone();
    bad.warm_buf = vec![1.0, 1.0, 1.0];
    assert!(refused(&bad));
    for (i, change) in [
        (|h: &mut HalfSpaceTrees| h.learned_limits = None) as fn(&mut HalfSpaceTrees),
        |h| h.learned_limits = Some(vec![(0.0, 1.0)]),
        |h| h.learned_limits = Some(vec![(f64::NAN, 1.0), (0.0, 1.0)]),
        |h| h.learned_limits = Some(vec![(0.0, f64::INFINITY), (0.0, 1.0)]),
    ]
    .iter()
    .enumerate()
    {
        let mut bad = done.clone();
        change(&mut bad);
        assert!(refused(&bad), "done {i}");
    }
}

/// A restored state reads as the one saved, to the bit, its splits rebuilt.
#[test]
fn a_restored_state_reads_as_saved() {
    for cfg in [explicit(), learned()] {
        for n in [3, 20] {
            let h = fed(cfg.clone(), n);
            let back = HalfSpaceTrees::restore(&h.state()).unwrap();
            assert_eq!(back.feature, h.feature);
            assert_eq!(back.split, h.split);
            assert_eq!(back, h);
        }
    }
}

/// A config of no tree is refused for that alone: no byte count is checked
/// against the cap.
#[test]
fn no_tree_is_no_byte_count() {
    let mut c = explicit();
    c.n_trees = 0;
    c.max_state_bytes = Some(1);
    let e = c.validate().unwrap_err();
    assert!(e.contains("n_trees must be at least 1"), "{e}");
    assert!(!e.contains("raise max_state_bytes"), "{e}");
}

/// A byte cap of 0 is refused as a setting, not as a state too large for it.
#[test]
fn a_cap_of_zero_counts_no_bytes() {
    let mut c = explicit();
    c.max_state_bytes = Some(0);
    let e = c.validate().unwrap_err();
    assert!(e.contains("max_state_bytes"), "{e}");
    assert!(!e.contains("state holds"), "{e}");
}

/// The weights are scaled by the largest only where their sum is past the
/// doubles: the two forms differ only by rounding at a tie, so the counter,
/// not the box, says which ran.
#[test]
fn the_weights_are_scaled_only_past_the_doubles() {
    let mut pairs = Vec::new();
    let scaled = || SCALED_BOXES.with(std::cell::Cell::get);
    let before = scaled();
    assert!(weighted_quantile_bounds(&[1.0, 2.0, 3.0, 5.0], 2, 0, &mut pairs).is_some());
    assert_eq!(scaled(), before);
    let huge = [1.0, 1e308, 3.0, 1e308];
    assert_eq!(
        weighted_quantile_bounds(&huge, 2, 0, &mut pairs),
        weighted_quantile_bounds(&[1.0, 1.0, 3.0, 1.0], 2, 0, &mut pairs)
    );
    assert_eq!(scaled(), before + 1);
}

/// A row whose value or weight is no number is not in the box, and two rows
/// that count still make one.
#[test]
fn a_row_that_is_no_number_is_not_in_the_box() {
    let mut pairs = Vec::new();
    let want = weighted_quantile_bounds(&[1.0, 1.0, 2.0, 1.0], 2, 0, &mut pairs);
    assert!(want.is_some());
    for bad in [
        [f64::NAN, 1.0],
        [f64::INFINITY, 1.0],
        [9.0, f64::INFINITY],
        [9.0, f64::NAN],
    ] {
        let buf = [1.0, 1.0, 2.0, 1.0, bad[0], bad[1]];
        assert_eq!(
            weighted_quantile_bounds(&buf, 2, 0, &mut pairs),
            want,
            "{bad:?}"
        );
    }
    // A row of weight 0 is no row, though a mark can round to 0 beside the
    // smallest weight there is.
    assert_eq!(
        weighted_quantile_bounds(&[0.0, 0.0, 1.0, f64::from_bits(1)], 2, 0, &mut pairs),
        None
    );
}

/// A box with one end past the doubles falls back to the two quantiles, the
/// other end finite though it is.
#[test]
fn a_box_with_one_end_past_the_doubles_is_the_quantiles() {
    let mut pairs = Vec::new();
    for (lo, hi) in [(1e308, 1.5e308), (-1.5e308, -1e308)] {
        assert_eq!(
            weighted_quantile_bounds(&[lo, 1.0, hi, 1.0], 2, 0, &mut pairs),
            Some((lo, hi))
        );
    }
}

/// A learned range wider than the doubles takes its splits from the two
/// halves: the unit split `u` lands at `(1 - u)·lo + u·hi`.
#[test]
fn splits_of_a_range_past_the_doubles() {
    let c = explicit();
    let (lo, hi) = (-f64::MAX, 0.5 * f64::MAX);
    let (feature, unit) = build_trees_normalized(&c, &[(0.0, 1.0); 2]).unwrap();
    let (same, split) = build_trees_normalized(&c, &[(lo, hi); 2]).unwrap();
    assert_eq!(feature, same);
    for (&u, &s) in unit.iter().zip(&split) {
        let want = (1.0 - u) * lo + u * hi;
        assert!((s - want).abs() <= 1e-12 * f64::MAX, "{u}: {s} {want}");
    }
}

/// A value on the split goes to the right child.
#[test]
fn a_value_on_the_split_goes_right() {
    let (feature, split) = ([0u32], [0.5]);
    assert_eq!(child_in(&feature, &split, 0, 0, &[0.4]), 1);
    assert_eq!(child_in(&feature, &split, 0, 0, &[0.5]), 2);
}

/// Replaying a buffer that kept only some of the rows learned scales it to
/// the whole weight; a buffer holding them all is replayed as it is, and rows
/// of no weight add none.
#[test]
fn a_replayed_buffer_is_scaled_to_the_weight_learned() {
    let c = explicit();
    let (feature, split) = build_trees_normalized(&c, &[(0.0, 1.0); 2]).unwrap();
    let buf = [0.1, 0.2, 1.0, 0.7, 0.9, 3.0];
    let root = |n_learned: u64, w_sum: f64, buf: &[f64]| {
        let mut r = vec![0.0; c.n_trees * c.n_nodes()];
        replay_warm_buf(&c, &feature, &split, buf, n_learned, w_sum, &mut r);
        r[0]
    };
    assert_eq!(root(2, 10.0, &buf), 4.0);
    assert_eq!(root(3, 10.0, &buf), 10.0);
    assert_eq!(root(100, 10.0, &buf), 10.0);
    assert_eq!(root(100, 10.0, &[0.1, 0.2, 0.0]), 0.0);
}

/// The first period's buffer at its cap identifies the marks whatever its
/// size; below the cap, Kish's size of the rows must.
#[test]
fn a_full_buffer_identifies_the_marks() {
    let identified = |rows: usize, cap: u64| {
        let mut cfg = learned();
        cfg.max_state_bytes = Some(cfg.state_bytes() + 24 * cap);
        let mut h = HalfSpaceTrees::new(cfg).unwrap();
        h.warm_buf = [0.5, 0.5, 1.0].repeat(rows);
        h.first_marks_identified()
    };
    assert!(identified(10, 10));
    assert!(!identified(10, 25));
    assert!(identified(19, 25));
}

/// A model says how many rows it has learned and the stamp of its last row.
#[test]
fn the_rows_learned_and_the_last_stamp() {
    let mut h = HalfSpaceTrees::new(cfg_on_clock(explicit())).unwrap();
    assert_eq!((h.n_learned(), h.last_stamp()), (0, None));
    for i in 0..3 {
        h.stamp_next(Stamp::Raw(f64::from(i), 0.0));
        h.step(&[0.5, 0.5], &[], 1.0, 1.0);
    }
    assert_eq!(h.n_learned(), 3);
    assert_eq!(h.last_stamp(), Some(Stamp::Raw(2.0, 0.0)));
}

fn cfg_on_clock(mut cfg: HalfSpaceTreesCfg) -> HalfSpaceTreesCfg {
    cfg.window_rows = None;
    cfg.window_clock = Some(250.0);
    cfg
}

/// A read past the first period, taken between two rows of it, is of the
/// rows buffered then: a row learned after it drops the cached reading.
#[test]
fn a_row_learned_drops_the_pending_reading() {
    let new = || HalfSpaceTrees::new(cfg_on_clock(learned())).unwrap();
    let step = |h: &mut HalfSpaceTrees, i: u32| {
        h.stamp_next(Stamp::Raw(f64::from(i), 0.0));
        let a = f64::from(i % 13) + if i >= 60 { 40.0 } else { 0.0 };
        h.step(&[a, f64::from(i % 7)], &[], 1.0, 1.0);
    };
    let read = |h: &HalfSpaceTrees| {
        let st = Stamp::Raw(1000.0, 0.0);
        h.predict_at(&[30.0, 3.0], 1.0, st).pred[0]
    };
    let (mut h, mut fresh) = (new(), new());
    for i in 0..60 {
        step(&mut h, i);
        step(&mut fresh, i);
    }
    let early = read(&h);
    for i in 60..120 {
        step(&mut h, i);
        step(&mut fresh, i);
    }
    let want = read(&fresh);
    assert!(early.is_finite() && want.is_finite() && early != want);
    assert_eq!(read(&h).to_bits(), want.to_bits());
}

/// Feed `n` rows to an explicit-limits model of one window of `total` rows,
/// `out` of them past the first feature's limits, and read its notice.
fn notice(out: usize, total: usize) -> Option<LimitsOutOfRange> {
    let mut cfg = explicit();
    cfg.window_rows = Some(total);
    let mut h = HalfSpaceTrees::new(cfg).unwrap();
    for i in 0..total {
        let a = if i < out { 2.0 } else { 0.5 };
        h.step(&[a, 0.0], &[], 1.0, 1.0);
    }
    h.pending_oob.clone()
}

/// The notice wants more than a tenth of the first window's weight outside the
/// limits: a tenth is not enough, nor is the threshold itself.
#[test]
fn the_notice_wants_more_than_a_tenth() {
    assert_eq!(notice(10, 100), None);
    assert!(notice(11, 100).is_some());
    let mut cfg = explicit();
    cfg.window_rows = Some(2);
    let at = (0.1 + 1.0e-9) * 10.0;
    let rest = 10.0 - at;
    assert_eq!(rest + at, 10.0);
    let mut h = HalfSpaceTrees::new(cfg).unwrap();
    h.step(&[0.5, 0.0], &[], 1.0, rest);
    h.step(&[2.0, 0.0], &[], 1.0, at);
    assert!(!h.first_window);
    assert_eq!(h.pending_oob, None);
}

/// A buffer at its cap keeps a uniform sample of the rows learned (Vitter's
/// algorithm R): row number `i` takes the slot drawn below `i`, if the buffer
/// has it.
#[test]
fn a_full_buffer_keeps_a_sample_of_the_rows() {
    let mut cfg = learned();
    cfg.window_rows = Some(1000);
    cfg.max_state_bytes = Some(cfg.state_bytes() + 24 * 5);
    let mut h = HalfSpaceTrees::new(cfg.clone()).unwrap();
    assert_eq!(h.cfg.warm_row_cap(), 5);
    let mut want: Vec<[f64; 3]> = Vec::new();
    let draws = DrawStream::new(cfg.seed, cfg.group_hash, cfg.slot);
    for i in 1..=60u64 {
        let row = [i as f64, -(i as f64), 1.0];
        h.step(&row[..2], &[], 1.0, 1.0);
        if want.len() < 5 {
            want.push(row);
        } else {
            let slot = crate::philox::below(draws.word(0, LANE_HST_BUILD, i), i as usize);
            if slot < 5 {
                want[slot] = row;
            }
        }
        assert_eq!(h.warm_buf, want.concat(), "row {i}");
    }
    assert!(want.iter().any(|r| r[0] > 5.0));
}

/// A buffer with no room keeps no row.
#[test]
fn a_cap_below_one_row_keeps_none() {
    let mut cfg = learned();
    cfg.max_state_bytes = Some(cfg.state_bytes() + 23);
    let mut h = HalfSpaceTrees::restore(&HalfSpaceTrees::new(learned()).unwrap().state()).unwrap();
    h.cfg = cfg;
    assert_eq!(h.cfg.warm_row_cap(), 0);
    h.step(&[1.0, 2.0], &[], 1.0, 1.0);
    assert!(h.warm_buf.is_empty());
}

/// `min_weight` withholds below it and not at it, for the reference and for
/// the reading of a first period that has elapsed.
#[test]
fn min_weight_is_met_at_itself() {
    let mut cfg = explicit();
    cfg.min_weight = 8.0;
    let mut h = HalfSpaceTrees::new(cfg).unwrap();
    for _ in 0..8 {
        h.step(&[0.5, 0.5], &[], 1.0, 1.0);
    }
    assert_eq!(h.r[0], 8.0);
    assert!(h.predict(&[0.5, 0.5], 1.0).pred[0].is_finite());

    let read = |rows: u32, min_weight: f64| {
        let mut cfg = cfg_on_clock(learned());
        cfg.min_weight = min_weight;
        let mut h = HalfSpaceTrees::new(cfg).unwrap();
        for i in 0..rows {
            h.stamp_next(Stamp::Raw(f64::from(i), 0.0));
            h.step(&[f64::from(i % 13), f64::from(i % 7)], &[], 1.0, 1.0);
        }
        h.predict_at(&[3.0, 3.0], 1.0, Stamp::Raw(1000.0, 0.0)).pred[0]
    };
    assert!(read(40, 40.0).is_finite());
    assert!(read(40, 40.5).is_nan());
    assert!(read(40, 41.0).is_nan());
}

/// A node of exactly a tenth of the reference's mass is not small: the walk
/// goes on past it.
#[test]
fn a_tenth_of_the_mass_is_not_a_small_node() {
    let mut cfg = explicit();
    cfg.n_trees = 1;
    cfg.height = 2;
    let h = HalfSpaceTrees::new(cfg).unwrap();
    let (feature, split) = ([0u32; 3], [0.5; 3]);
    let r = [10.0, 1.0, 9.0, 1.0, 0.0, 0.0, 9.0];
    let got = h.score_with(&feature, &split, &r, &[0.0, 0.0]);
    let want = 1.0 - (10.0 + 1.0 * 2.0 + 1.0 * 4.0) / (1.0 * 10.0 * 7.0);
    assert!((got - want).abs() < 1e-15, "{got} {want}");
}

/// The walk stops at a node below the size limit, not at it: at
/// `0.1·m - 1e-9·m` of the reference's mass `m` it goes on.
#[test]
fn the_walk_stops_below_the_size_limit_and_not_at_it() {
    let mut cfg = explicit();
    cfg.n_trees = 1;
    cfg.height = 2;
    let h = HalfSpaceTrees::new(cfg).unwrap();
    let (feature, split) = ([0u32; 3], [0.5; 3]);
    let score = |node: f64| {
        let r = [10.0, node, 9.0, 0.25, 0.0, 0.0, 9.0];
        h.score_with(&feature, &split, &r, &[0.0, 0.0])
    };
    let of = |total: f64| 1.0 - total / (1.0 * 10.0 * 7.0);
    let limit = 0.1 * 10.0 - 1.0e-9 * 10.0;
    assert!((score(0.5) - of(10.0 + 0.5 * 2.0)).abs() < 1e-15);
    assert!((score(limit) - of(10.0 + limit * 2.0 + 0.25 * 4.0)).abs() < 1e-15);
}

/// The model says its shape and why it withholds in its first window.
#[test]
fn the_shape_and_the_warm_up() {
    let mut cfg = explicit();
    cfg.window_rows = Some(4);
    let mut h = HalfSpaceTrees::new(cfg).unwrap();
    assert_eq!((h.n_features(), h.n_targets(), h.n_outputs()), (2, 0, 1));
    assert_eq!(h.own_reason(), crate::Reason::WarmRows);
    for _ in 0..4 {
        h.step(&[0.5, 0.5], &[], 1.0, 1.0);
    }
    assert_eq!(h.own_reason(), crate::Reason::None);
    let mut three = explicit();
    three.n_features = 3;
    three.limits = vec![Some((0.0, 1.0)); 3];
    assert_eq!(HalfSpaceTrees::new(three).unwrap().n_features(), 3);
}

/// A row of weight 0 past the first period neither closes it nor starts its
/// clock, and the learned row that closes it counts its weight.
#[test]
fn a_row_of_no_weight_leaves_the_first_period_open() {
    let mut h = HalfSpaceTrees::new(cfg_on_clock(learned())).unwrap();
    let step = |h: &mut HalfSpaceTrees, t: f64, w: f64| {
        h.stamp_next(Stamp::Raw(t, 0.0));
        h.step(&[t % 13.0, t % 7.0], &[], 1.0, w);
    };
    step(&mut h, 0.0, 0.0);
    assert!(h.clock.as_ref().unwrap().start.is_none());
    for i in 1..=40 {
        step(&mut h, f64::from(i), 1.0);
    }
    assert_eq!(h.clock.as_ref().unwrap().start, Some(Stamp::Raw(1.0, 0.0)));
    step(&mut h, 1000.0, 0.0);
    assert!(h.first_window);
    assert_eq!((h.n_learned(), h.w_sum), (40, 40.0));
    step(&mut h, 1001.0, 2.0);
    assert!(!h.first_window);
    assert_eq!((h.n_learned(), h.w_sum), (41, 42.0));
    assert_eq!(h.l[0], 2.0);
}

/// A restored mass below 0 or past the doubles is refused, in the reference
/// as in the working profile.
#[test]
fn a_restored_mass_is_a_weight() {
    let h = fed(explicit(), 20);
    assert!(!refused(&h));
    for v in [-1.0, f64::INFINITY] {
        let mut l = h.clone();
        l.l[2] = v;
        assert!(refused(&l), "l {v}");
        let mut r = h.clone();
        r.r[2] = v;
        assert!(refused(&r), "r {v}");
    }
}
