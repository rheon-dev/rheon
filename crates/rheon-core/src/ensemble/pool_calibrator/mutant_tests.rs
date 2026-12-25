//! The posterior's means, what a sound state holds, and the rows that teach
//! it nothing.

use super::*;

fn learned() -> (PoolCalibrator, Vec<f64>) {
    let mut cal = PoolCalibrator::default();
    let mut s = Vec::new();
    assert!(PoolCalibrator::tempered_into(&[0.2, 0.8], &mut s));
    for _ in 0..30 {
        cal.learn(&s, 2, 0, 1.0);
    }
    (cal, s)
}

/// The means are the posterior's: `Σ π_ji b_j` and `Σ π_ji g_i`.
#[test]
fn the_means_are_the_posteriors() {
    let (cal, _) = learned();
    let pi = cal.posterior();
    let b: f64 = (0..NB)
        .map(|j| CALIBRATION_TEMPERATURES[j] * pi[j].iter().sum::<f64>())
        .sum();
    let g: f64 = (0..NG)
        .map(|i| CALIBRATION_CEILINGS[i] * pi.iter().map(|row| row[i]).sum::<f64>())
        .sum();
    let (got_b, got_g) = cal.means();
    assert!((got_b - b).abs() < 1e-12 * b, "{got_b} {b}");
    assert!((got_g - g).abs() < 1e-12 * g.max(1e-3), "{got_g} {g}");
    assert!(b > 0.5 && g > 0.005, "{b} {g}");
}

/// A state is sound where every weight is a positive number, they sum to 1
/// and the sums are finite and not negative.
#[test]
fn an_unsound_posterior_is_told() {
    let (cal, _) = learned();
    assert!(cal.sound());
    let mut zero = cal.clone();
    zero.pi[1][0] += zero.pi[0][0];
    zero.pi[0][0] = 0.0;
    assert!(!zero.sound());
    let mut infinite = cal.clone();
    infinite.pi[0][0] = f64::INFINITY;
    assert!(!infinite.sound());
    let mut short = cal.clone();
    short.pi[0][0] *= 0.5;
    assert!(!short.sound());
    for change in [
        (|c: &mut PoolCalibrator| c.w1 = -1.0) as fn(&mut PoolCalibrator),
        |c| c.n = f64::INFINITY,
    ] {
        let mut bad = cal.clone();
        change(&mut bad);
        assert!(!bad.sound());
    }
}

/// A row of weight 0, one whose squared weight underflows to 0, and one that
/// leaves no posterior mass at all leave the calibration as it was, to the
/// bit.
#[test]
fn a_row_of_no_weight_leaves_the_calibration_as_it_was() {
    let (mut cal, s) = learned();
    // A posterior whose sum is 1 only to rounding, which a renormalization
    // would move.
    let mut rows = 0;
    while cal.pi.iter().flatten().sum::<f64>() == 1.0 {
        cal.learn(&s, 2, rows % 2, 1.0);
        rows += 1;
        assert!(rows < 1000);
    }
    let before = cal.clone();
    cal.learn(&s, 2, 0, 0.0);
    assert_eq!(cal, before);
    let mut fresh = PoolCalibrator::default();
    fresh.learn(&s, 2, 0, 1e-200);
    assert_eq!(fresh, PoolCalibrator::default());

    // All the mass on a map with no ceiling, at a row whose class it gives
    // no probability: nothing is left to renormalize.
    let mut s = Vec::new();
    assert!(PoolCalibrator::tempered_into(&[0.0, 1.0], &mut s));
    let mut held = PoolCalibrator::default();
    for p in held.pi.iter_mut().flatten() {
        *p = f64::from_bits(1);
    }
    held.pi[0][0] = 1.0;
    assert!(held.sound());
    let before = held.clone();
    held.learn(&s, 2, 0, 1.0);
    assert_eq!(held, before);
}

/// Without the share returned to the prior the posterior is Bayes': the prior
/// times each row's likelihood under each map, `(1 − g_i) s_j[y] + g_i / K`,
/// normalized, for rows of the typical weight.
#[test]
fn without_the_share_the_posterior_is_bayes_rule() {
    let (mut cal, mut s) = (PoolCalibrator::default(), Vec::new());
    let mut want = *cal.posterior();
    for (p, y) in [([0.2, 0.8], 0), ([0.7, 0.3], 0), ([0.1, 0.9], 1)] {
        assert!(PoolCalibrator::tempered_into(&p, &mut s));
        cal.learn_without_share(&s, 2, y, 1.0);
        for (j, row) in want.iter_mut().enumerate() {
            for (v, g) in row.iter_mut().zip(CALIBRATION_CEILINGS) {
                *v *= (1.0 - g) * s[2 * j + y] + g / 2.0;
            }
        }
        let total: f64 = want.iter().flatten().sum();
        want.iter_mut().flatten().for_each(|v| *v /= total);
    }
    for (got, want) in cal.posterior().iter().flatten().zip(want.iter().flatten()) {
        assert!(
            (got - want).abs() <= 1e-12 * want.max(1e-12),
            "{got} {want}"
        );
    }
}
