//! The accessors of an `Isotonic`: the fit it reports, the weight a read
//! between a hand and a step sees, and where a read is beyond its sample.

use super::fit::{interp, isotonic as pava_fit, pool_rows};
use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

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

/// The fit of `rows` (`x`, `y`, `w`) as scikit-learn forms it: sorted by
/// `(x, y)`, pooled, fitted, clipped; its distinct `x` and values.
fn batch_fit(rows: &[(f64, f64, f64)], c: &IsotonicCfg) -> (Vec<f64>, Vec<f64>) {
    let mut rows: Vec<_> = rows.iter().copied().filter(|r| r.2 > 0.0).collect();
    rows.sort_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap());
    let xs: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let ys: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let ws: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let (mut ux, mut uy, mut uw) = (vec![], vec![], vec![]);
    pool_rows(&xs, &ys, &ws, &mut ux, &mut uy, &mut uw);
    let (lo, hi) = c.clip();
    pava_fit(&mut uy, &mut uw, &mut vec![], c.increasing, lo, hi);
    (ux, uy)
}

fn rows(n: usize, levels: u32, seed: u64) -> Vec<(f64, f64, f64)> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let x = if levels == 0 {
                lcg(&mut s) * 10.0
            } else {
                (lcg(&mut s) * f64::from(levels)).floor() * 0.37
            };
            (x, 0.3 * x + lcg(&mut s) - 0.5, 0.25 + lcg(&mut s))
        })
        .collect()
}

#[test]
fn the_fit_a_model_reports_is_the_batch_fit_of_its_rows() {
    // Distinct `x` and the values there, each target, each form: no window
    // (a point a distinct `x`), a row window (ties pooled in the rows'
    // order), a decreasing fit and a clipped one.
    for (windowed, increasing, y_min, levels) in [
        (false, true, None, 0),
        (false, true, None, 9),
        (false, false, Some(-0.1), 9),
        (true, true, None, 0),
        (true, true, None, 6),
        (true, false, Some(0.0), 6),
    ] {
        let c = IsotonicCfg {
            window_rows: windowed.then_some(30),
            increasing,
            y_min,
            y_max: Some(2.0),
            n_targets: 2,
            ..cfg()
        };
        let data = rows(80, levels, 17);
        let mut m = Isotonic::new(c.clone()).unwrap();
        for r in &data {
            m.step(&[r.0], &[Some(r.1), Some(1.0 - r.1)], 1.0, r.2);
        }
        let kept = if windowed { &data[50..] } else { &data[..] };
        for j in 0..2 {
            let held: Vec<_> = kept
                .iter()
                .map(|r| (r.0, if j == 0 { r.1 } else { 1.0 - r.1 }, r.2))
                .collect();
            let (want_x, want_y) = batch_fit(&held, &c);
            let (fx, fy) = m.fit(j);
            assert!(!fx.is_empty());
            assert_eq!(
                fx, want_x,
                "windowed {windowed}, levels {levels}, target {j}"
            );
            assert_eq!(fy.len(), want_y.len());
            for (a, b) in fy.iter().zip(&want_y) {
                assert!((a - b).abs() <= 1e-14, "{a} against {b}");
            }
            // And the read at each of them is the value.
            for (x, v) in fx.iter().zip(&fy) {
                assert_eq!(interp(&fx, &fy, *x, OutOfBounds::Nan), *v);
            }
        }
    }
    // Before a row: nothing.
    let m = Isotonic::new(cfg()).unwrap();
    assert_eq!(m.fit(0), (vec![], vec![]));
}

#[test]
fn the_fit_of_a_window_holding_a_row_of_weight_zero_is_the_one_formed_in_full() {
    // A row window across a gap of thousands of half-lives: the rows' kept
    // weights fall to 0 as the origin moves, the fit is formed in full
    // without them, and `fit` reports that one.
    let c = IsotonicCfg {
        window_rows: Some(10),
        decay: Decay::Halflife(1.0),
        out_of_bounds: OutOfBounds::Clip,
        ..cfg()
    };
    let data = rows(40, 6, 41);
    let mut m = Isotonic::new(c).unwrap();
    let mut seen = false;
    for (i, r) in data.iter().enumerate() {
        m.step(
            &[r.0],
            &[Some(r.1)],
            if i == 25 { 3000.0 } else { 1.0 },
            r.2,
        );
        if let Some((fx, fy)) = m.targets[0].full.clone() {
            seen = true;
            assert_eq!(m.fit(0), (fx, fy));
        }
    }
    assert!(seen);
}

#[test]
fn a_read_between_a_hand_and_a_step_sees_the_window_at_the_handed_stamp() {
    // A clock window of span 4, rows stamped 1 to 4, weight 1 each.
    let mut m = Isotonic::new(IsotonicCfg {
        window_clock: Some(4.0),
        ..cfg()
    })
    .unwrap();
    for i in 1..=4 {
        m.stamp_next_on_rows(Stamp::from(f64::from(i)));
        m.step(&[f64::from(i)], &[Some(f64::from(i))], 1.0, 1.0);
    }
    assert_eq!(m.n_eff(), 4.0, "nothing handed");
    // Handed 4, no row has left; handed 5, the row at 1 has.
    m.stamp_next_on_rows(Stamp::from(4.0));
    assert_eq!(m.n_eff(), 4.0);
    m.stamp_next_on_rows(Stamp::from(5.0));
    assert_eq!(m.n_eff(), 3.0);
    // Handed far past every row: none left.
    m.stamp_next_on_rows(Stamp::from(100.0));
    assert_eq!(m.n_eff(), 0.0);
    // The model itself is not changed by the read: the step takes its own
    // stamp, and the rows were held until it did.
    assert_eq!(m.window_len(), 4);
}

#[test]
fn a_read_is_beyond_the_sample_only_outside_the_learned_range() {
    let mut m = Isotonic::new(cfg()).unwrap();
    m.step(&[1.0], &[Some(1.0)], 0.0, 1.0);
    m.step(&[2.0], &[Some(3.0)], 1.0, 1.0);
    // Both ends of the range are in it; the doubles beside them are not.
    assert!(!m.beyond_sample(1.0) && !m.beyond_sample(2.0));
    assert!(!m.beyond_sample(1.5));
    assert!(m.beyond_sample(1.0 - f64::EPSILON), "just below the range");
    assert!(m.beyond_sample(2.0 + 2.0 * f64::EPSILON), "just above it");
    assert!(m.beyond_sample(-5.0) && m.beyond_sample(9.0));
    // A target without a row is beyond everywhere, though the first's fit
    // reads: a read is beyond where any target's is.
    let mut two = Isotonic::new(IsotonicCfg {
        n_targets: 2,
        ..cfg()
    })
    .unwrap();
    two.step(&[1.0], &[Some(1.0), None], 0.0, 1.0);
    two.step(&[2.0], &[Some(3.0), None], 1.0, 1.0);
    assert!(two.beyond_sample(1.5));
    two.step(&[1.0], &[None, Some(0.5)], 1.0, 1.0);
    // The second has one distinct x: its fit reads everywhere.
    assert!(!two.beyond_sample(1.5));
    assert!(two.beyond_sample(2.5), "past the first target's range");
    // Under clipping a read is never beyond a fit that exists.
    let mut c = Isotonic::new(IsotonicCfg {
        out_of_bounds: OutOfBounds::Clip,
        ..cfg()
    })
    .unwrap();
    assert!(c.beyond_sample(0.0), "no row yet");
    c.step(&[1.0], &[Some(1.0)], 0.0, 1.0);
    c.step(&[2.0], &[Some(3.0)], 1.0, 1.0);
    assert!(!c.beyond_sample(-9.0) && !c.beyond_sample(9.0));
}
