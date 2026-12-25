//! Which assembly the full relative-ridge system takes, and the bounded fit
//! of features that are all 0.

use super::*;

/// The SIMD lanes assemble the full system from 8 features on, the scalar
/// loop below that.
#[test]
fn the_lanes_assemble_from_eight_features() {
    for k in [2usize, 7, 8, 9, 16] {
        // The Gram as the model keeps it: the intercept's column first.
        let mut cov = EwCov::new(k + 1);
        for i in 0..3 * k {
            let x: Vec<f64> = std::iter::once(1.0)
                .chain((0..k).map(|a| (i as f64 * (a as f64 + 1.3)).sin()))
                .collect();
            cov.update(&x, 1.0, 1.0);
        }
        let inv_s: Vec<f64> = (1..=k).map(|a| 1.0 / cov.var(a).sqrt()).collect();
        let mut asub = vec![0.0; k * k];
        LANE_ASSEMBLIES.with(|n| n.set(0));
        EwRidge::fill_relative_centred_full(&cov, &inv_s, &mut asub, k, 0.5);
        assert_eq!(
            LANE_ASSEMBLIES.with(|n| n.get()),
            usize::from(k >= 8),
            "k {k}"
        );
        // Each way writes the correlations below the diagonal, 1 + ρ on it.
        for i in 0..k {
            for j in 0..i {
                let want = cov.cov(i + 1, j + 1) * inv_s[i] * inv_s[j];
                assert!(
                    (asub[i * k + j] - want).abs() <= 1e-12,
                    "k {k} {i},{j}: {} vs {want}",
                    asub[i * k + j]
                );
            }
            assert_eq!(asub[i * k + i], 1.5, "k {k} {i}");
        }
    }
}

/// A fit through the origin whose features are all 0, under a linear
/// constraint, cannot meet it: it is counted as failed and withheld; without
/// one the coefficients are 0.
#[test]
fn all_zero_features_under_a_constraint_fail_and_are_counted() {
    for constrained in [true, false] {
        let mut c = EwRidgeCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept: false,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: vec![0.5],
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
        };
        if constrained {
            c.constraints = Some(LinearConstraints {
                matrix: vec![vec![1.0, 1.0]],
                rhs: vec![1.0],
            });
        }
        let mut m = EwRidge::new(c).unwrap();
        m.set_ridge_relative(true).unwrap();
        for i in 0..3 {
            m.step(&[0.0, 0.0], &[Some(i as f64)], 1.0, 1.0);
        }
        let beta = &m.coefficients().unwrap()[0];
        assert_eq!(beta.iter().all(|b| b.is_nan()), constrained, "{beta:?}");
        assert_eq!(m.solve_failures > 0, constrained, "{}", m.solve_failures);
    }
}
