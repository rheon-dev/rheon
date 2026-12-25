//! The `min_weight` floor under a floor of one row (Kish's size), and the
//! model's own wait.

use super::*;
use crate::Reason;

fn known(min_weight: f64) -> Holt {
    Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life: 20.0,
        min_weight,
        start: HoltStart::Known,
        initial_level: vec![3.0],
        initial_trend: vec![0.0],
        ..Default::default()
    })
    .unwrap()
}

/// Under a floor of one row, a positive `min_weight` asks for one row learned
/// and no more: Kish's size of the rows learned is at least 1 where any was,
/// whatever their weight. Without it the rows' weight is compared.
#[test]
fn a_floor_of_one_row_is_met_by_any_row_learned() {
    for kish in [true, false] {
        for floor in [0.5, 1.0] {
            let mut m = known(floor);
            m.set_min_weight_kish(kish);
            assert_eq!(m.min_weight_kish(), kish);
            // Nothing learned: the known start's first row is withheld.
            assert!(m.step(&[], &[Some(3.0)], 1.0, 0.25).pred[0].is_nan());
            // One row of weight 0.25.
            let p = m.step(&[], &[Some(3.0)], 1.0, 0.25).pred[0];
            assert_eq!(p.is_nan(), !kish, "{floor} {kish}: {p}");
        }
    }
}

/// A floor of 0 is met with no row learned, under the floor of one row as
/// without it, so a known start forecasts its first row.
#[test]
fn a_floor_of_0_is_met_with_no_row_learned() {
    for kish in [true, false] {
        let mut m = known(0.0);
        m.set_min_weight_kish(kish);
        assert_eq!(m.step(&[], &[Some(3.0)], 1.0, 1.0).pred[0], 3.0, "{kish}");
    }
}

/// The floor of one row is taken up only at a floor of at most one row, and
/// dropped again when set off.
#[test]
fn the_floor_of_one_row_is_taken_up_only_at_one_row_or_less() {
    for (floor, takes) in [
        (0.0, true),
        (0.5, true),
        (1.0, true),
        (1.5, false),
        (9.0, false),
    ] {
        let mut m = known(floor);
        assert!(!m.min_weight_kish(), "off until set");
        m.set_min_weight_kish(true);
        assert_eq!(m.min_weight_kish(), takes, "{floor}");
        m.set_min_weight_kish(false);
        assert!(!m.min_weight_kish(), "{floor}: set off");
    }
}

/// Under the floor of one row each target reports a Kish size of 1 once it
/// has learned a row and 0 before; without it, nothing.
#[test]
fn each_targets_kish_size_is_1_once_it_has_learned_a_row() {
    let mut m = Holt::new(HoltCfg {
        n_targets: 2,
        level_half_life: 10.0,
        ..Default::default()
    })
    .unwrap();
    m.step(&[], &[Some(4.0), None], 0.0, 0.25);
    let mut out = vec![7.0];
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty(), "{out:?}");
    m.set_min_weight_kish(true);
    let mut out = vec![7.0];
    assert!(m.target_kish_into(&mut out));
    assert_eq!(out, [1.0, 0.0]);
}

/// The model's own wait is the heuristic start holding its first rows, and
/// ends with it.
#[test]
fn a_heuristic_start_waits_on_its_first_rows_and_no_other_fit_does() {
    let mut heuristic = Holt::new(HoltCfg {
        level_half_life: 10.0,
        start: HoltStart::Heuristic,
        ..Default::default()
    })
    .unwrap();
    let mut warm = Holt::new(HoltCfg::default()).unwrap();
    let mut known = known(0.0);
    for i in 0..20 {
        let rows = heuristic.cfg().start_rows();
        let want = if i < rows {
            Reason::WarmRows
        } else {
            Reason::None
        };
        assert_eq!(heuristic.own_reason(), want, "row {i}");
        assert_eq!(warm.own_reason(), Reason::None);
        assert_eq!(known.own_reason(), Reason::None);
        let y = 3.0 + f64::from(i as u32);
        heuristic.step(&[], &[Some(y)], 1.0, 1.0);
        warm.step(&[], &[Some(y)], 1.0, 1.0);
        known.step(&[], &[Some(y)], 1.0, 1.0);
    }
    assert!(heuristic.cfg().start_rows() < 20, "the start has been made");
}
