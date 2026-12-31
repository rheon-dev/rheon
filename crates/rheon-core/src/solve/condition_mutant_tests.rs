//! The guards of the ridge's shortcut at their edges, and where the norm
//! estimate stops.

use super::*;

/// Whether the ridge alone holds a system of diagonal `diag` with the jitter
/// `delta`, over `rows` rows or a bound `Ê`.
fn holds(diag: &[f64], ridge: f64, delta: f64, behind: Behind) -> bool {
    let over = OverMoments { ridge, behind };
    ridge_holds(diag.iter().copied(), diag.len(), over, delta)
}

/// The shortcut needs a positive ridge and a diagonal of numbers: with none
/// it declines, whatever the jitter adds to the shift.
#[test]
fn the_shortcut_needs_a_ridge_and_a_finite_diagonal() {
    let rows = Behind::Rows(10);
    let diag = [1.0; 4];
    assert!(holds(&diag, 0.5, 1.0, rows));
    for ridge in [0.0, -0.0, -0.5] {
        assert!(!holds(&diag, ridge, 1.0, rows), "{ridge}");
    }
    assert!(!holds(&[1.0, f64::NAN, 1.0, 1.0], 0.5, 1.0, rows));
}

/// The largest diagonal entry must be within `2^±400`, both ends included.
#[test]
fn the_shortcut_reads_a_diagonal_within_its_range() {
    let two = |e: i32| 2f64.powi(e);
    for (e, inside) in [(-401, false), (-400, true), (400, true), (401, false)] {
        let d = two(e);
        assert_eq!(holds(&[d; 4], d, 0.0, Behind::Rows(10)), inside, "2^{e}");
    }
}

/// The slack may be up to `(ρ + δ)/2.5` and no more: at `ρ = 1`, a slack of
/// exactly 0.4 passes and a larger one does not. The bound's slack is
/// `Ê + 5u tr + (3k + 1) u (tr + kδ) + u (2t + δ)`, which at `k = 4`, `tr = 4`,
/// `t = 1`, `δ = 0` is `Ê + 74u`.
#[test]
fn the_slack_is_held_to_two_fifths_of_the_shift() {
    let u = 2f64.powi(-53);
    let e_hat = 0.4 - 74.0 * u;
    let diag = [1.0; 4];
    assert!(holds(&diag, 1.0, 0.0, Behind::Merged(e_hat)));
    assert!(!holds(&diag, 1.0, 0.0, Behind::Merged(e_hat + 1e-10)));
}

/// The last comparison reads the diagonal with the jitter added, `t + δ`: a
/// jitter that carries `2 √k (t + δ)/(ρ + δ)` to the limit declines, the
/// same jitter taken away would not.
#[test]
fn the_shortcut_counts_the_jitter_in_the_systems_size() {
    let k = 4;
    let limit = digit_limit(k);
    let diag = [1.0; 4];
    let behind = Behind::Merged(0.0);
    // `4 (1 + δ)/δ = 4/δ + 4`, past the limit at `δ = 4/L`.
    assert!(!holds(&diag, 1e-300, 4.0 / limit, behind));
    assert!(holds(&diag, 1e-300, 8.0 / limit, behind));
}

/// The estimate stops once the signs of a product repeat: for a positive
/// matrix they do at the first unit vector, after the vector of `1/k`, its
/// signs, that unit vector and the alternating vector: four products, and
/// the estimate its norm, the largest column sum.
#[test]
fn the_norm_estimate_stops_when_the_signs_repeat() {
    let b = [[2.0, 1.0], [1.0, 3.0]];
    let mut products = 0;
    let mut work = [0.0; 4];
    let est = norm1_estimate(2, &mut work, |x| {
        products += 1;
        let y = [
            b[0][0] * x[0] + b[0][1] * x[1],
            b[1][0] * x[0] + b[1][1] * x[1],
        ];
        x.copy_from_slice(&y);
    });
    assert_eq!(est, 4.0);
    assert_eq!(products, 4);
}

/// The pivots' shortcut reads a factor against the diagonal it was made
/// from, so it is for a system factorized as given. A jittered factor's
/// pivots hold the jitter, far above a column of small scale: against that
/// column's own entry they would say the system is inside the limit, where
/// the system with its jitter is past it.
#[test]
fn a_jittered_factor_is_not_judged_by_its_pivots() {
    // Enough columns that the norm's estimate, which such a pair misleads by
    // up to `3k / 4`, is past the limit too.
    let k = 60;
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        a[i * k + i] = if i < 2 { 1.0 } else { 1e-15 };
    }
    (a[1], a[k]) = (1.0, 1.0);
    let f = SpdFactor::of(&a, k).unwrap();
    assert!(f.jitter > 0.0);
    // `H` of the pair is `[1, c; c, 1]`, `c = 1 / (1 + δ)`: the largest
    // column of its inverse is `1 / (1 − c)`.
    let norm = (1.0 + f.jitter) / f.jitter;
    assert!(norm / (0.75 * k as f64) > digit_limit(k), "{norm:e}");
    assert!(pivots_hold((0..k).map(|i| (f.l[(i, i)], a[i * k + i])), k));
    assert!(f.carries_no_digit_over(&a, None));
}
