//! The settings' sizes and refusals, the parts two states merge from, and the
//! byte cap's admission of rows.

use super::*;
use crate::OnlineModel;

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

type Parts = Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>;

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
