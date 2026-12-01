//! PLAN 584 (review M9): the readers of a row's influence share one form of
//! its coordinates and read the system its fit was solved from.

use super::*;
use crate::lincon::LinearConstraints;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(k: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(80.0),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// M9-1: **under an equality constraint the row's Gram leverage is the
/// projected system's on both of its paths.** Slopes that sum to 1, three
/// features whose spread moves with the first: the leverage read without
/// the vectors (Cook's distance alone) and with them (DFBETAS beside it)
/// is the same number, and the change of the fit a row makes, `H_c⁻¹ x`,
/// keeps the constraint, its slopes summing to 0. Unprojected, the second
/// path's leverage was 1.49 times the first's at the median row and the
/// change left the constraint.
#[test]
fn m9_1_the_leverage_under_a_constraint_is_the_projected_systems() {
    let mut c = cfg(3);
    c.constraints = Some(LinearConstraints {
        matrix: vec![vec![1.0, 1.0, 1.0]],
        rhs: vec![1.0],
    });
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    let mut s = 5u64;
    let mut rows = Vec::new();
    for _ in 0..120 {
        let x = [
            2.0 * lcg(&mut s) - 1.0,
            2.0 * lcg(&mut s) - 1.0,
            2.0 * lcg(&mut s) - 1.0,
        ];
        let y = 0.3 + 0.5 * x[0] + 0.2 * x[1] + 0.3 * x[2] + (1.0 + x[0]) * (lcg(&mut s) - 0.5);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        rows.push(x);
    }
    let (mut h0, mut h1, mut gx, mut dg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for x in rows.iter().take(40) {
        assert!(m.row_gram_leverage_into(x, 1.0, false, &mut h0, &mut a, &mut b));
        assert!(m.row_gram_leverage_into(x, 1.0, true, &mut h1, &mut gx, &mut dg));
        assert!(h0[0].is_finite() && h0[0] > 0.0);
        assert!(
            (h0[0] - h1[0]).abs() <= 1e-9 * h0[0],
            "{} vs {}",
            h0[0],
            h1[0]
        );
        let slope_sum: f64 = gx[1..4].iter().sum();
        let size = gx[1..4].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(slope_sum.abs() <= 1e-9 * size, "{gx:?}");
        assert!(dg.iter().all(|v| v.is_finite() && *v >= 0.0), "{dg:?}");
    }
}

/// M9-4: **the gate's sizes under `pairwise` are the view's, from the
/// weights alone.** Two targets, one present on about half the rows, with
/// no window and under a window of 60 rows that rolls over: on every row
/// each target's Kish size read from the weights and the Kish sums is the
/// one the full view gives, to the bit, a target with no row in the window
/// included.
#[test]
fn m9_4_pairwise_sizes_are_the_views() {
    for window in [None, Some(60.0)] {
        let mut c = cfg(3);
        c.n_targets = 2;
        c.target_gaps = TargetGaps::Pairwise;
        c.window = window;
        c.decay = if window.is_some() {
            Decay::Halflife(40.0)
        } else {
            Decay::Halflife(80.0)
        };
        let mut m = EwRidge::new(c).unwrap();
        let mut s = 9u64;
        for i in 0..400 {
            let x = [lcg(&mut s), lcg(&mut s) - 0.5, 2.0 * lcg(&mut s)];
            let y0 = x[0] + x[1] + lcg(&mut s);
            let y1 = (lcg(&mut s) < 0.5 || (150..230).contains(&i)).then(|| x[2] - x[0]);
            let y1 = if (150..230).contains(&i) { None } else { y1 };
            m.step(&x, &[Some(y0), y1], 1.0, 1.0);
            let want = m.error_sizes().0;
            let got = m.pairwise_sizes();
            assert_eq!(
                got.iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>(),
                want.iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>(),
                "window {window:?} row {i}: {got:?} vs {want:?}"
            );
        }
    }
}
