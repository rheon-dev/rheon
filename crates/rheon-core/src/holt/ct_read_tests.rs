//! Reads that learn nothing: `predict`, the read at a raw clock, and the
//! sizes a hold is made at.

use super::*;
use crate::{ClockValue, Reason, Step};

/// A known start with a season of four clock units and a level of 10, a slope
/// of 0.5 and seasonal values 1, 2, 3 and 4.
fn seasonal(min_weight: f64) -> Holt {
    Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life: 20.0,
        seasonal_half_life: 40.0,
        min_weight,
        season: HoltSeason::Add,
        season_periods: 4,
        period: 4.0,
        start: HoltStart::Known,
        initial_level: vec![10.0],
        initial_trend: vec![0.5],
        initial_seasonal: vec![vec![1.0, 2.0, 3.0, 4.0]],
        ..Default::default()
    })
    .unwrap()
}

/// A fixed form that has not met `min_weight` predicts nothing, read or
/// stepped.
#[test]
fn a_fixed_form_below_its_floor_reads_nothing() {
    let mut m = seasonal(5.0);
    assert!(m.predict(&[], 1.0).pred[0].is_nan());
    m.step(&[], &[Some(11.0)], 1.0, 2.0);
    assert!(m.predict(&[], 1.0).pred[0].is_nan());
    m.step(&[], &[Some(12.0)], 1.0, 4.0);
    assert!(m.predict(&[], 1.0).pred[0].is_finite());
}

/// A seasonal fit read at a raw clock takes its phase from that clock, not
/// from the steps it has counted: `l + b·d + S[⌊c⌋ mod 4]`, with the origin
/// at clock 0, a season of four units and no phase learned since the last row.
#[test]
fn a_seasonal_read_at_a_clock_takes_its_phase_from_the_clock() {
    let mut m = seasonal(0.0);
    for c in [0.0, 1.0, 2.0] {
        m.clock_next(ClockValue::F64(c));
        m.step(
            &[],
            &[Some(11.0 + c)],
            if c == 0.0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let coef = m.coefficients()[0].clone();
    for c in [3.0, 6.0, 9.0, 40.0] {
        let d = c - 2.0;
        let mut out = Step::default();
        m.predict_at_into(&[], &[], d, Some(ClockValue::F64(c)), &mut out);
        let want = coef[0] + coef[1] * d + coef[2 + c as usize % 4];
        assert_eq!(out.pred.len(), 1);
        assert!(
            (out.pred[0] - want).abs() <= 1e-12 * want.abs(),
            "clock {c}: {} against {want}",
            out.pred[0]
        );
        assert_eq!(out.n_eff, m.n_eff());
    }
    // Without a clock the fit counts its own: four units past the last row's
    // 2 is 6, in phase 2.
    let mut own = Step::default();
    m.predict_at_into(&[], &[], 4.0, None, &mut own);
    let want = coef[0] + coef[1] * 4.0 + coef[2 + 2];
    assert!(
        (own.pred[0] - want).abs() <= 1e-12 * want,
        "{}",
        own.pred[0]
    );
}

/// A fit that reads no clock gives the same whole step as a read without one,
/// whatever clock it is handed, into a buffer that held another row's.
#[test]
fn a_fit_without_a_season_ignores_the_clock_it_is_read_at() {
    let mut m = Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life: 20.0,
        min_weight: 0.0,
        ..Default::default()
    })
    .unwrap();
    for i in 0..5 {
        m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
    }
    for clock in [Some(ClockValue::F64(7.0)), None] {
        let mut out = Step {
            withheld: Reason::TargetNotPositive,
            target_n_eff: vec![3.0],
            ..Default::default()
        };
        m.predict_at_into(&[], &[], 2.0, clock, &mut out);
        let want = m.predict(&[], 2.0);
        assert_eq!(out.pred, want.pred, "{clock:?}");
        assert_eq!(out.n_eff, want.n_eff);
        assert_eq!(out.withheld, Reason::None, "{clock:?}");
        assert!(out.target_n_eff.is_empty(), "{clock:?}");
    }
}

/// A heuristic start's hold is sized for the rows it reads when it is made, so
/// holding them never grows it.
#[test]
fn a_heuristic_hold_is_sized_for_the_rows_it_reads() {
    let m = Holt::new(HoltCfg {
        level_half_life: 10.0,
        start: HoltStart::Heuristic,
        n_targets: 2,
        ..Default::default()
    })
    .unwrap();
    let rows = m.cfg().start_rows();
    assert_eq!(m.held.len(), 2);
    for h in &m.held {
        for capacity in [
            h.y.capacity(),
            h.w.capacity(),
            h.step.capacity(),
            h.at.capacity(),
            h.phase.capacity(),
        ] {
            assert!(capacity >= rows, "{capacity} < {rows}");
        }
    }
}

/// A known start's first learned row after a step so long that nothing of the
/// start is left, `1 − λ = 1` to the bit, takes the level to the observation:
/// the fixed gain is `(1 − λ)/(λ + 1 − λ)`.
#[test]
fn a_first_row_after_a_long_step_takes_the_level_whole() {
    for d in [60.0, 2000.0] {
        let mut m = Holt::new(HoltCfg {
            level_half_life: 1.0,
            trend_half_life: 20.0,
            start: HoltStart::Known,
            initial_level: vec![7.0],
            initial_trend: vec![0.0],
            ..Default::default()
        })
        .unwrap();
        m.step(&[], &[Some(50.0)], d, 1.0);
        assert!(
            (m.level()[0] - 50.0).abs() <= 1e-12,
            "{d}: {}",
            m.level()[0]
        );
    }
}
