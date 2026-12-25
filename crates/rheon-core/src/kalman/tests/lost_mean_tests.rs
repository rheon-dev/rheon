//! The closed gate's size where a gap has taken a target's decayed weight
//! and row count to the doubles' end: it is free of the weights' unit
//! before, through and past it.

use super::*;

fn filter(calibrated: bool) -> Kalman {
    let mut c = cfg(3, 1, vec![5.0]);
    c.decay = Decay::Halflife(5.0);
    c.noise_units = true;
    c.calibrated_noise = calibrated;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    // A limit no ratio is under: the gate stays closed.
    m.set_inflation_limit(1.0);
    m
}

/// `m` after `rows` of the weights `w(i) unit`.
fn learned(rows: usize, unit: f64, w: impl Fn(usize) -> f64) -> Kalman {
    let mut m = filter(true);
    let mut s = 11u64;
    for i in 0..rows {
        let x: Vec<f64> = (0..3).map(|_| normal(&mut s)).collect();
        let y = x[0] - x[1] + normal(&mut s);
        m.step(&x, &[Some(y)], f64::from(u8::from(i > 0)), w(i) * unit);
    }
    m
}

const UNITS: [f64; 6] = [1.0, 0.5, 1e-3, 1e-100, 1e3, 1e90];

/// Every gap of a row with no target, from one that loses nothing to one
/// that leaves no weight at all, through those that end between the least
/// normal double and 0, where a mean of the two has lost its digits.
#[test]
fn a_gap_moves_no_closed_gates_size_whatever_the_weights_unit() {
    let half_life = 5.0;
    let ends = (0..12).map(|i| half_life * (680.0 + 40.0 * f64::from(i)));
    for gap in [1.0, 100.0, 1e9].into_iter().chain(ends) {
        for unit in UNITS {
            let mut m = learned(100, unit, |_| 1.0);
            let before = m.gate_size(0).unwrap();
            assert!((before - 100.0).abs() < 1e-9, "{unit:e}: {before}");
            m.step(&[0.3, 0.1, -0.2], &[None], gap, unit);
            let after = m.gate_size(0).unwrap();
            assert!(
                (after - 100.0).abs() < 1e-9,
                "gap {gap} unit {unit:e}: {after}"
            );
        }
    }
}

/// With the mean gone the rows are the count's, each at its share of the
/// mean when it was learned, and the next row brings a mean back.
#[test]
fn a_lost_mean_leaves_the_rows_as_they_were_counted() {
    let w = |i: usize| if i.is_multiple_of(4) { 3.0 } else { 0.5 };
    let sizes: Vec<[f64; 3]> = UNITS
        .iter()
        .map(|&unit| {
            let mut m = learned(60, unit, w);
            let before = m.gate_size(0).unwrap();
            m.step(&[0.3, 0.1, -0.2], &[None], 1e9, unit);
            let lost = m.gate_size(0).unwrap();
            m.step(&[0.3, 0.1, -0.2], &[Some(0.4)], 1.0, unit);
            [before, lost, m.gate_size(0).unwrap()]
        })
        .collect();
    for s in &sizes {
        for (a, b) in s.iter().zip(sizes[0]) {
            assert!((a / b - 1.0).abs() < 1e-9, "{sizes:?}");
        }
        assert!(s[0] <= s[1] && s[1] <= 60.0, "{s:?}");
    }
}

/// Before a row there is nothing to count, and a filter whose noise is not
/// calibrated reads its rows at a mean of 1.
#[test]
fn no_row_counts_nothing_and_no_calibration_reads_a_mean_of_one() {
    assert_eq!(filter(true).gate_size(0), Some(0.0));
    assert_eq!(filter(false).own_mean_weight(0), 1.0);
}

/// 40 rows of a millionth of the weight of the two after them count as those
/// two at the mean now, so the gate is shut; a gap that loses the mean leaves
/// 42 rows as they were counted, which would open it. No row has come, so it
/// stays shut, by its ratio and in the state, until rows of the new weight
/// open it.
#[test]
fn a_gap_opens_no_gate_the_mean_held_shut() {
    for unit in UNITS.iter().filter(|u| **u > 1e-90) {
        let mut m = learned(42, *unit, |i| if i < 40 { 1e-6 } else { 1.0 });
        m.set_inflation_limit(std::f64::consts::SQRT_2);
        let ratio = |m: &Kalman| {
            let mut out = Vec::new();
            assert!(m.bound_gate_into(&mut out));
            out[0]
        };
        assert!(m.gate_size(0).is_some_and(|n| n < 4.0), "{unit:e}");
        assert!(ratio(&m) >= std::f64::consts::SQRT_2);
        for gap in [10.0, 1e9, 1.0] {
            m.step(&[0.3, 0.1, -0.2], &[None], gap, *unit);
            assert!(m.gate.start.is_closed(0), "{unit:e} gap {gap}");
            assert!(
                ratio(&m) >= std::f64::consts::SQRT_2,
                "{unit:e} gap {gap}: {}",
                ratio(&m)
            );
        }
        let mut s = 3u64;
        for _ in 0..12 {
            let x: Vec<f64> = (0..3).map(|_| normal(&mut s)).collect();
            m.step(&x, &[Some(x[0] - x[1] + normal(&mut s))], 1.0, *unit);
        }
        assert!(!m.gate.start.is_closed(0), "{unit:e}");
        assert_eq!(ratio(&m), 1.0);
    }
}
