//! The settings' sizes and refusals, the parts two states merge from, and the
//! byte cap's admission of rows.

use super::*;
use crate::OnlineModel;
use crate::model::Reason;

fn cfg() -> IsotonicCfg {
    IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: OutOfBounds::Nan,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    }
}

fn model(c: IsotonicCfg) -> Isotonic {
    Isotonic::new(c).unwrap()
}

/// A half-life that is finite, or a factor below 1, forgets.
#[test]
fn a_finite_half_life_or_a_factor_below_one_forgets() {
    let decays = |decay| IsotonicCfg { decay, ..cfg() }.decays();
    assert!(!decays(Decay::Halflife(f64::INFINITY)));
    assert!(decays(Decay::Halflife(5.0)));
    assert!(!decays(Decay::Lam(1.0)));
    assert!(decays(Decay::Lam(0.5)));
}

/// A ring row is an `x`, a weight and a `y` a target, 8 bytes each (the first
/// two counted together), and a stamp on the clock; a held row adds 40 bytes
/// a target; a row window is charged every row of them.
#[test]
fn a_row_takes_its_ring_entry_and_one_entry_a_target() {
    let stamp = std::mem::size_of::<Stamp>() as u64;
    for t in [1usize, 3] {
        let rows = IsotonicCfg {
            n_targets: t,
            window_rows: Some(7),
            ..cfg()
        };
        let t64 = t as u64;
        assert_eq!(rows.ring_row_bytes(), 16 + 8 * t64);
        assert_eq!(rows.held_row_bytes(), 16 + 8 * t64 + 40 * t64);
        let timed = IsotonicCfg {
            window_rows: None,
            window_clock: Some(5.0),
            ..rows.clone()
        };
        assert_eq!(timed.ring_row_bytes(), 16 + 8 * t64 + stamp);
        let header = std::mem::size_of::<Isotonic>() as u64;
        let target = std::mem::size_of::<Target>() as u64;
        assert_eq!(
            rows.fixed_bytes(),
            header + t64 * target + 7 * rows.held_row_bytes()
        );
        assert_eq!(timed.fixed_bytes(), header + t64 * target);
    }
}

#[test]
fn settings_outside_their_ranges_are_refused() {
    let ok = |c: IsotonicCfg| c.validate().is_ok();
    assert!(ok(cfg()));
    assert!(!ok(IsotonicCfg {
        n_targets: 0,
        ..cfg()
    }));
    for bad in [f64::INFINITY, f64::NAN, 1e200] {
        for side in 0..2 {
            let c = IsotonicCfg {
                y_min: (side == 0).then_some(bad),
                y_max: (side == 1).then_some(bad),
                ..cfg()
            };
            assert!(!ok(c), "{side} {bad}");
        }
    }
    let bounds = |lo, hi| IsotonicCfg {
        y_min: Some(lo),
        y_max: Some(hi),
        ..cfg()
    };
    assert!(ok(bounds(1.0, 1.0)) && ok(bounds(0.0, 1.0)) && !ok(bounds(1.0, 0.0)));
    let window = |rows, clock| IsotonicCfg {
        window_rows: rows,
        window_clock: clock,
        ..cfg()
    };
    assert!(ok(window(Some(1), None)) && !ok(window(Some(0), None)));
    assert!(!ok(window(Some(3), Some(3.0))));
    assert!(ok(window(None, Some(2.0))));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(!ok(window(None, Some(bad))), "{bad}");
    }
    let both = |clock| IsotonicCfg {
        closed: WindowClosed::Both,
        window_clock: clock,
        ..cfg()
    };
    assert!(!ok(both(None)) && ok(both(Some(3.0))));
    let c = window(Some(5), None);
    let capped = |b| IsotonicCfg {
        max_state_bytes: Some(b),
        ..c.clone()
    };
    assert!(ok(capped(c.fixed_bytes())));
    assert!(!ok(capped(c.fixed_bytes() - 1)));
}

/// The parts two states merge from are the weight and, a target, its distinct
/// `x`, their weights, their sums and the target's weight.
#[test]
fn the_merge_parts_are_the_learned_points() {
    let mut m = model(IsotonicCfg {
        n_targets: 2,
        ..cfg()
    });
    m.step(&[1.0], &[Some(10.0), None], 1.0, 2.0);
    m.step(&[3.0], &[Some(4.0), Some(5.0)], 1.0, 1.0);
    m.step(&[1.0], &[Some(12.0), None], 1.0, 1.0);
    let (w, targets) = m.merge_parts().unwrap();
    assert_eq!(w, 4.0);
    assert_eq!(targets.len(), 2);
    let (x, wt, v, weight) = targets[0];
    assert_eq!((x, wt), (&[1.0, 3.0][..], &[3.0, 1.0][..]));
    assert_eq!((v, weight), (&[32.0, 4.0][..], 4.0));
    let (x, wt, v, weight) = targets[1];
    assert_eq!(
        (x, wt, v, weight),
        (&[3.0][..], &[1.0][..], &[5.0][..], 1.0)
    );
}

/// Only an undecayed, unwindowed state within its cap merges.
#[test]
fn a_decayed_windowed_or_full_state_does_not_merge() {
    let refused = |c: IsotonicCfg| model(c).merge_parts().is_err();
    assert!(!refused(cfg()));
    assert!(refused(IsotonicCfg {
        decay: Decay::Halflife(9.0),
        ..cfg()
    }));
    assert!(refused(IsotonicCfg {
        window_rows: Some(5),
        ..cfg()
    }));
    assert!(refused(IsotonicCfg {
        window_clock: Some(5.0),
        ..cfg()
    }));
    let fixed = cfg().fixed_bytes();
    let mut full = model(IsotonicCfg {
        max_state_bytes: Some(fixed + 40),
        ..cfg()
    });
    full.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert!(full.merge_parts().is_ok());
    full.step(&[2.0], &[Some(1.0)], 1.0, 1.0);
    assert!(full.merge_parts().is_err());
}

/// A state built from merged parts is the fit of those points.
#[test]
fn a_merged_state_fits_its_points_within_the_cap() {
    let mut m = model(cfg());
    for (x, y) in [(1.0, 3.0), (2.0, 1.0), (4.0, 6.0)] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let (w, targets) = m.merge_parts().unwrap();
    let owned: Vec<_> = targets
        .iter()
        .map(|t| (t.0.to_vec(), t.1.to_vec(), t.2.to_vec(), t.3))
        .collect();
    let merged = Isotonic::from_merged(&model(cfg()), w, owned).unwrap();
    assert_eq!(merged.fit(0), m.fit(0));
    assert_eq!(merged.n_eff(), 3.0);
    assert_eq!(merged.target_weight(0), 3.0);
    assert_eq!(merged.held(0), 3);
}

/// A merge takes its points within the cap, 40 bytes a distinct point, and
/// refuses one byte past it.
#[test]
fn a_merge_takes_points_up_to_the_cap() {
    // Enough points that their bytes pass the settings' fixed ones.
    let n = cfg().fixed_bytes() / 40 + 4;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let parts = || vec![(x.clone(), vec![1.0; x.len()], x.clone(), n as f64)];
    let at = |cap| {
        let mut template = model(cfg());
        template.cfg.max_state_bytes = Some(cap);
        Isotonic::from_merged(&template, n as f64, parts())
    };
    assert!(at(40 * n).is_ok());
    assert!(at(40 * n - 1).is_err());
}

/// What the data sizes: 40 bytes a distinct point without a window, a ring
/// row and 40 bytes an entry under a clock window, nothing under a row one.
#[test]
fn the_bytes_are_the_settings_and_what_the_data_adds() {
    let base = IsotonicCfg {
        n_targets: 2,
        ..cfg()
    };
    let mut m = model(base.clone());
    assert_eq!(m.bytes(), base.fixed_bytes());
    for (x, y) in [
        (1.0, [Some(1.0), Some(2.0)]),
        (2.0, [Some(1.0), None]),
        (1.0, [Some(3.0), None]),
    ] {
        m.step(&[x], &y, 1.0, 1.0);
    }
    // Target 0 holds two distinct points, target 1 one.
    assert_eq!(m.bytes(), base.fixed_bytes() + 3 * 40);
    assert_eq!(m.held(0), 2);
    assert_eq!(m.window_len(), 0);
    let timed = IsotonicCfg {
        window_clock: Some(100.0),
        ..base.clone()
    };
    let mut m = model(timed.clone());
    m.step(&[1.0], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    m.step(&[1.0], &[Some(1.0), None], 1.0, 1.0);
    assert_eq!(m.window_len(), 2);
    assert_eq!(m.held(0), 2);
    assert_eq!(
        m.bytes(),
        timed.fixed_bytes() + 2 * timed.ring_row_bytes() + 3 * 40
    );
    let rows = IsotonicCfg {
        window_rows: Some(5),
        ..base
    };
    let mut m = model(rows.clone());
    m.step(&[1.0], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    assert_eq!(m.bytes(), rows.fixed_bytes());
    assert_eq!(m.window_len(), 1);
}

/// A row is admitted while the state with it stays at the cap or under it:
/// a new distinct point is 40 bytes, a repeated one none, and a clock
/// window's departing rows make room.
#[test]
fn a_row_is_taken_while_the_state_with_it_fits_the_cap() {
    let fixed = cfg().fixed_bytes();
    let mut m = model(IsotonicCfg {
        max_state_bytes: Some(fixed + 2 * 40),
        ..cfg()
    });
    for x in [1.0, 2.0, 1.0, 2.0] {
        m.step(&[x], &[Some(x)], 1.0, 1.0);
    }
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.n_eff(), 4.0);
    m.step(&[3.0], &[Some(3.0)], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), Some((fixed + 3 * 40, fixed + 2 * 40)));
    assert_eq!(m.n_eff(), 4.0);
    // A clock window of span 3 at unit steps holds three rows, however many
    // come, under a cap of three rows.
    let timed = IsotonicCfg {
        window_clock: Some(3.0),
        ..cfg()
    };
    let row = timed.ring_row_bytes() + 40;
    let mut m = model(IsotonicCfg {
        max_state_bytes: Some(timed.fixed_bytes() + 3 * row),
        ..timed.clone()
    });
    for i in 0..30 {
        m.stamp_next(Stamp::from(f64::from(i)));
        m.step(&[f64::from(i % 3)], &[Some(f64::from(i))], 1.0, 1.0);
        assert_eq!(m.state_over_cap(), None, "row {i}");
        assert_eq!(m.window_len(), (i as usize + 1).min(3), "row {i}");
    }
}

/// Half the cap warns once, naming the bytes held.
#[test]
fn half_the_cap_warns_once() {
    let fixed = cfg().fixed_bytes();
    let cap = 2 * fixed + 20;
    let mut m = model(IsotonicCfg {
        max_state_bytes: Some(cap),
        ..cfg()
    });
    let first = (1..).find(|k| 2 * (fixed + k * 40) > cap).unwrap();
    assert!(!m.state_warned());
    assert_eq!(m.take_state_warning(), None);
    for i in 0..first + 2 {
        m.step(&[i as f64], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(m.state_warned(), i + 1 >= first, "row {i}");
    }
    assert_eq!(m.take_state_warning(), Some((fixed + first * 40, cap)));
    assert_eq!(m.take_state_warning(), None);
    let mut said = model(IsotonicCfg {
        max_state_bytes: Some(cap),
        ..cfg()
    });
    said.mark_state_warned();
    assert!(said.state_warned());
    for i in 0..first + 2 {
        said.step(&[i as f64], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(said.take_state_warning(), None);
    said.set_state_cap(Some(cap + 1));
    assert_eq!(said.held_state().map(|h| h.1), Some(cap + 1));
}

/// What a state says of its rows' bytes and the clock it holds.
#[test]
fn a_state_reports_its_row_bytes_and_clock_span() {
    let none = model(IsotonicCfg {
        n_targets: 3,
        ..cfg()
    });
    assert_eq!(none.state_row_bytes(), Some(3 * 40));
    assert_eq!(none.held_state(), Some((none.bytes(), none.cfg().cap())));
    assert!(none.state_clock_span().is_none());
    assert!(none.row_writes_weights());
    assert_eq!(OnlineModel::n_targets(&none), 3);
    assert_eq!(OnlineModel::n_features(&none), 1);
    let rows = model(IsotonicCfg {
        window_rows: Some(4),
        ..cfg()
    });
    assert_eq!(rows.state_row_bytes(), None);
    assert_eq!(rows.held_state(), None);
    assert!(rows.state_clock_span().is_none());
    for closed in [WindowClosed::Right, WindowClosed::Both] {
        let t = model(IsotonicCfg {
            window_clock: Some(7.0),
            closed,
            ..cfg()
        });
        assert_eq!(t.state_row_bytes(), Some(t.cfg().held_row_bytes()));
        let b = t.state_clock_span().unwrap();
        assert_eq!((b.span, b.span_ns, b.clears_on_gap), (7.0, None, false));
        assert_eq!(b.inclusive, closed == WindowClosed::Both);
    }
}

/// A clock window's rows leave at the stamp handed: the accessors and a read
/// ahead see the window as it stands there, and a row learned trims it.
#[test]
fn a_clock_window_is_read_as_it_stands_at_the_stamp() {
    let mut m = model(IsotonicCfg {
        n_targets: 2,
        window_clock: Some(10.0),
        ..cfg()
    });
    for (t, y) in [(1.0, [Some(1.0), None]), (2.0, [Some(2.0), Some(5.0)])] {
        m.stamp_next(Stamp::from(t));
        m.step(&[t], &y, 1.0, 1.0);
    }
    let near = m.predict_at(&[2.0], 1.0, Stamp::from(3.0));
    assert_eq!(near.pred, vec![2.0, 5.0]);
    let later = m.predict_at(&[2.0], 1.0, Stamp::from(500.0));
    assert!(later.pred.iter().all(|v| v.is_nan()) && later.pred.len() == 2);
    assert_eq!(later.n_eff, 0.0);
    let floored = m.predict_with_floor_at(&[2.0], 1.0, Stamp::from(3.0), 5.0);
    assert!(floored.pred.iter().all(|v| v.is_nan()) && floored.pred.len() == 2);
    assert_eq!(floored.n_eff, 2.0);
    m.stamp_next(Stamp::from(11.5));
    // Only the row of time 2 is left.
    assert_eq!(m.n_eff(), 1.0);
    let mut w = Vec::new();
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, vec![1.0, 1.0]);
}

/// The floor is reached at equality, each target by its own weight, and a
/// floor passed at the read stands in for the model's own.
#[test]
fn a_floor_is_a_targets_own_weight() {
    let mut m = model(IsotonicCfg {
        n_targets: 2,
        min_weight: 2.0,
        ..cfg()
    });
    m.step(&[1.0], &[Some(1.0), Some(4.0)], 1.0, 1.0);
    m.step(&[2.0], &[Some(2.0), None], 1.0, 1.0);
    let p = m.predict(&[1.0], 1.0);
    assert_eq!(p.pred[0], 1.0);
    assert!(p.pred[1].is_nan());
    let free = m.predict_with_floor(&[1.0], &[None, None], 1.0, 0.0);
    assert_eq!(free.pred, vec![1.0, 4.0]);
    assert_eq!(m.cfg().min_weight, 2.0);
}

#[test]
fn a_read_outside_the_learned_range_is_beyond_the_sample_under_nan_only() {
    let mut m = model(cfg());
    assert!(m.beyond_sample(0.0));
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    // One point reads everywhere.
    assert!(!m.beyond_sample(9.0));
    m.step(&[3.0], &[Some(2.0)], 1.0, 1.0);
    for (x, beyond) in [
        (0.5, true),
        (1.0, false),
        (2.0, false),
        (3.0, false),
        (3.5, true),
    ] {
        assert_eq!(m.beyond_sample(x), beyond, "{x}");
    }
    let mut clip = model(IsotonicCfg {
        out_of_bounds: OutOfBounds::Clip,
        ..cfg()
    });
    clip.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    clip.step(&[3.0], &[Some(2.0)], 1.0, 1.0);
    assert!(!clip.beyond_sample(9.0));
}

#[test]
fn the_null_of_a_read_is_named_not_identified() {
    let mut s = Step {
        pred: vec![f64::NAN],
        ..Default::default()
    };
    model(cfg()).name_nulls(&mut s);
    assert_eq!(s.withheld, Reason::NotIdentified);
}

/// The weights decay on the clock, and the fit is that of the rows at their
/// decayed weights, past the point the decay's origin moves.
#[test]
fn a_decayed_state_keeps_the_fit_of_its_decayed_rows() {
    let mut m = model(IsotonicCfg {
        decay: Decay::Halflife(1.0),
        ..cfg()
    });
    let mut rows: Vec<(f64, f64)> = Vec::new();
    for i in 0..400u32 {
        let (x, y) = (f64::from(i % 5), f64::from(i % 7));
        let out = m.step(&[x], &[Some(y)], 1.0, 1.0);
        let n = rows.len();
        let want: f64 = (0..n).map(|j| 0.5f64.powi((n - j - 1) as i32)).sum();
        assert!((out.n_eff - want).abs() < 1e-12, "row {i}: {}", out.n_eff);
        assert!(
            (m.target_weight(0) - want * 0.5 - 1.0).abs() < 1e-12,
            "row {i}"
        );
        rows.push((x, y));
    }
    assert!(m.held(0) <= 5);
    // The fit is that of each x's mean at its decayed weight.
    let (mut means, mut weights) = ([0.0; 5], [0.0; 5]);
    for (j, &(x, y)) in rows.iter().enumerate() {
        let w = 0.5f64.powi((rows.len() - j - 1) as i32);
        means[x as usize] += w * y;
        weights[x as usize] += w;
    }
    for (mean, w) in means.iter_mut().zip(weights) {
        *mean /= w;
    }
    let (fx, fy) = m.fit(0);
    assert_eq!(fx, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    for (i, (got, want)) in fy.iter().zip(min_max(&means, &weights)).enumerate() {
        assert!((got - want).abs() < 1e-12, "x {i}: {got} {want}");
    }
}

/// A clock window refuses a row whose entries, not only its ring row, would
/// take the state past the cap.
#[test]
fn a_rows_entries_count_against_the_cap_as_its_ring_row_does() {
    let timed = IsotonicCfg {
        window_clock: Some(100.0),
        ..cfg()
    };
    let (ring, entry) = (timed.ring_row_bytes(), 40);
    let cap = timed.fixed_bytes() + 2 * (ring + entry) + ring;
    let mut m = model(IsotonicCfg {
        max_state_bytes: Some(cap),
        ..timed
    });
    for i in 0..2 {
        m.stamp_next(Stamp::from(f64::from(i)));
        m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.state_over_cap(), None);
    m.stamp_next(Stamp::from(2.0));
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), Some((cap + entry, cap)));
    assert_eq!(m.window_len(), 2);
}

/// Without a window a point whose decayed weight falls below the smallest
/// normal double is dropped as the decay's origin moves, and no other is.
#[test]
fn a_point_decayed_past_the_smallest_double_is_dropped() {
    let mut m = model(IsotonicCfg {
        decay: Decay::Halflife(1.0),
        ..cfg()
    });
    m.step(&[100.0], &[Some(9.0)], 1.0, 1.0);
    for i in 1..1200u32 {
        m.step(&[f64::from(i % 5)], &[Some(f64::from(i % 5))], 1.0, 1.0);
        let held = m.held(0);
        if (6..900).contains(&i) {
            assert_eq!(held, 6, "row {i}");
        }
    }
    assert_eq!(m.held(0), 5);
    assert_eq!(m.fit(0).0, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
}

/// A point left at exactly the smallest normal double is still a point.
#[test]
fn a_point_of_exactly_the_smallest_normal_weight_is_kept() {
    let mut m = model(IsotonicCfg {
        decay: Decay::Halflife(1.0),
        ..cfg()
    });
    // Kept at `w0 2`, then scaled by `2^-129` as the origin moves at the
    // 129th row: exactly `2^-1022`.
    let w0 = f64::MIN_POSITIVE * 2f64.powi(128);
    m.step(&[100.0], &[Some(9.0)], 1.0, w0);
    for i in 1..129u32 {
        m.step(&[f64::from(i % 5)], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.held(0), 6);
    assert_eq!(m.targets[0].w[5], f64::MIN_POSITIVE);
}

/// A restored weight is finite and at least 0, wherever it sits.
#[test]
fn a_restored_weight_that_is_negative_or_infinite_is_refused() {
    for c in [
        cfg(),
        IsotonicCfg {
            window_rows: Some(4),
            ..cfg()
        },
    ] {
        let mut m = model(c);
        m.step(&[1.0], &[Some(2.0)], 1.0, 1.0);
        assert!(Isotonic::restore(&m.state()).is_ok());
        for bad in [-1.0, f64::INFINITY, f64::NAN] {
            let break_it: [fn(&mut Isotonic, f64); 3] = [
                |m, v| m.w_sum = v,
                |m, v| m.targets[0].weight = v,
                |m, v| m.targets[0].w[0] = v,
            ];
            for (i, f) in break_it.iter().enumerate() {
                let mut broken = m.clone();
                f(&mut broken, bad);
                assert!(!broken.has_shape(), "{i} {bad}");
            }
        }
    }
}

/// A windowed state of several targets, present on different rows, restores.
#[test]
fn a_windowed_state_of_several_targets_restores() {
    for window in [(Some(6), None), (None, Some(20.0))] {
        let mut m = model(IsotonicCfg {
            n_targets: 3,
            window_rows: window.0,
            window_clock: window.1,
            ..cfg()
        });
        for i in 0..10u32 {
            m.stamp_next(Stamp::from(f64::from(i)));
            let y = [
                (i % 2 == 0).then_some(f64::from(i)),
                (i % 3 != 0).then_some(f64::from(10 - i)),
                Some(1.0),
            ];
            m.step(&[f64::from(i % 4)], &y, 1.0, 1.0);
            let back = Isotonic::restore(&m.state()).unwrap();
            assert_eq!(back.fit(1), m.fit(1), "row {i}");
        }
    }
}

/// The smallest normal weight is a row; a weight below it is none.
#[test]
fn the_smallest_normal_weight_is_a_row() {
    let mut m = model(cfg());
    m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE / 2.0);
    assert_eq!(m.held(0), 0);
    m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.held(0), 1);
}

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// The isotonic fit by its min-max formula (Barlow et al. 1972):
/// `f_i = max_{s <= i} min_{t >= i} mean_w(y[s..=t])`.
fn min_max(y: &[f64], w: &[f64]) -> Vec<f64> {
    let mean = |s: usize, t: usize| {
        let num: f64 = (s..=t).map(|k| w[k] * y[k]).sum();
        num / (s..=t).map(|k| w[k]).sum::<f64>()
    };
    let n = y.len();
    (0..n)
        .map(|i| {
            (0..=i)
                .map(|s| (i..n).map(|t| mean(s, t)).fold(f64::INFINITY, f64::min))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect()
}

/// Pool-adjacent-violators over weighted values is the min-max fit, both
/// directions and under either clip, on runs with ties and long violations.
#[test]
fn the_pooled_fit_is_the_min_max_formula() {
    let mut s = 11u64;
    for n in [1usize, 2, 3, 5, 9, 14, 23] {
        for round in 0..60u64 {
            let levels = 1 + round % 7;
            let y: Vec<f64> = (0..n)
                .map(|_| (lcg(&mut s) % levels) as f64 - 2.0)
                .collect();
            let w: Vec<f64> = (0..n).map(|_| 1.0 + (lcg(&mut s) % 4) as f64).collect();
            let (lo, hi) = match round % 3 {
                0 => (f64::NEG_INFINITY, f64::INFINITY),
                1 => (-0.5, f64::INFINITY),
                _ => (f64::NEG_INFINITY, 0.5),
            };
            for increasing in [true, false] {
                let mut fit = y.clone();
                let mut wf = w.clone();
                super::fit::isotonic(&mut fit, &mut wf, &mut Vec::new(), increasing, lo, hi);
                let want: Vec<f64> = if increasing {
                    min_max(&y, &w)
                } else {
                    let back: Vec<f64> = y.iter().rev().copied().collect();
                    let wb: Vec<f64> = w.iter().rev().copied().collect();
                    min_max(&back, &wb).into_iter().rev().collect()
                };
                for (i, (g, e)) in fit.iter().zip(&want).enumerate() {
                    let e = e.max(lo).min(hi);
                    assert!(
                        (g - e).abs() < 1e-12,
                        "n {n} round {round} {increasing} at {i}: {g} {e} for {y:?} {w:?}"
                    );
                }
            }
        }
    }
}

/// Rows of one `x` pool to their weighted mean and total weight, rows of no
/// weight left out.
#[test]
fn rows_of_one_x_pool_to_their_weighted_mean() {
    let x = [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0];
    let y = [1.0, 5.0, 100.0, 7.0, 2.0, 4.0, 9.0];
    let w = [1.0, 3.0, 0.0, 2.0, 1.0, 1.0, -1.0];
    let (mut ux, mut uy, mut uw) = (vec![], vec![], vec![]);
    super::fit::pool_rows(&x, &y, &w, &mut ux, &mut uy, &mut uw);
    assert_eq!(ux, vec![1.0, 2.0, 3.0]);
    assert_eq!(uy, vec![4.0, 7.0, 3.0]);
    assert_eq!(uw, vec![4.0, 2.0, 2.0]);
}

/// `pava` sums a violating run forward before pooling backward, so its blocks
/// carry scipy's bits: the expected values are
/// `scipy.optimize.isotonic_regression(y, weights=w).x` (scipy 1.18.1).
/// Pooling one row at a time gives the neighbouring double on each.
#[test]
fn the_pooled_fit_is_scipys_to_the_bit() {
    let cases: [(&[f64], &[f64], &[f64]); 3] = [
        (&[0.7, 0.1, 0.1], &[2.0, 3.0, 3.0], &[0.25; 3]),
        (
            &[0.7, 0.7, 0.7, 0.7],
            &[2.0, 3.0, 1.0, 1.0],
            &[
                0.6999999999999998,
                0.6999999999999998,
                0.6999999999999998,
                0.7,
            ],
        ),
        (
            &[0.7, 0.8, 0.3, 0.1, 0.5],
            &[1.0, 1.0, 3.0, 2.0, 1.0],
            &[
                0.3714285714285714,
                0.3714285714285714,
                0.3714285714285714,
                0.3714285714285714,
                0.5,
            ],
        ),
    ];
    for (y, w, want) in cases {
        let mut fit = y.to_vec();
        let mut wf = w.to_vec();
        let mut r = vec![0; y.len() + 1];
        super::fit::pava(&mut fit, &mut wf, &mut r);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fit), bits(want), "{y:?} {w:?}: {fit:?}");
    }
}
