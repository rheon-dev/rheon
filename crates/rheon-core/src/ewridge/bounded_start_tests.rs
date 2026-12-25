//! The bounded solve of one state gives one answer, whatever fit came
//! before it: each path is solved again from fits it never had.

use super::*;
use crate::Constraint;

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn model(
    (sum, intercept, standardize): (bool, bool, bool),
    ridge: f64,
    prior: Option<f64>,
    total: Option<f64>,
) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(20.0),
        ridge: vec![ridge],
        standardize,
        ridge_scale: sum,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![f64::NEG_INFINITY, -20.0],
            hi: vec![0.4, 20.0],
            sum: total,
        }),
        prior_weight: prior,
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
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
        prior_include_intercept: true,
    })
    .unwrap()
}

/// The failures the last 20 of 40 rows count.
fn counted(sum: bool, intercept: bool, apart: f64, ridge: f64) -> u64 {
    let mut m = model((sum, intercept, false), ridge, None, None);
    let mut r = Draw(0x9E37_79B9_7F4A_7C15);
    let mut before = 0;
    for i in 0..40 {
        if i == 20 {
            before = m.solve_failures;
        }
        let a = r.unit() - 0.5;
        let x = [a, a + apart * (r.unit() - 0.5)];
        m.step(&x, &[Some(0.7 * a)], 1.0, 1.0);
    }
    m.solve_failures - before
}

/// A solve of equal columns with no ridge is counted as one the rows do not
/// decide, as often on the sum scale as on the mean; with a ridge, or columns
/// that part, none is.
#[test]
fn a_singular_bounded_solve_is_counted_on_both_scales() {
    for intercept in [false, true] {
        let mean = counted(false, intercept, 0.0, 0.0);
        assert!(mean >= 20, "{mean}");
        assert_eq!(counted(true, intercept, 0.0, 0.0), mean, "{intercept}");
        for sum in [false, true] {
            assert_eq!(counted(sum, intercept, 0.0, 1e-3), 0, "{sum} {intercept}");
            assert_eq!(counted(sum, intercept, 1.0, 0.0), 0, "{sum} {intercept}");
        }
    }
}

#[test]
fn a_bounded_fit_forgets_the_fit_before_it() {
    let mut cases = 0;
    for (sum, intercept, standardize) in [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, false),
        (true, true, false),
    ] {
        for (ridge, prior) in [
            (0.0, None),
            (1e-12, None),
            (1e-6, None),
            (1e-3, None),
            (0.0, Some(1e-12)),
            (0.0, Some(1e-6)),
            (1e-9, Some(1e-3)),
        ] {
            for apart in [0.0, 1e-7, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 0.1, 1.0] {
                for total in [None, Some(0.3)] {
                    let k = 2 + usize::from(intercept);
                    let mut m = model((sum, intercept, standardize), ridge, prior, total);
                    let mut r = Draw(0x9E37_79B9_7F4A_7C15);
                    for i in 0..60 {
                        let a = r.unit() - 0.5;
                        let x = [a, a + apart * (r.unit() - 0.5)];
                        if prior.is_some() {
                            m.set_dynamic_prior(Some(vec![vec![0.05; k]])).unwrap();
                        }
                        let y = 0.7 * a + 0.1 * (r.unit() - 0.5);
                        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                    }
                    if prior.is_some() {
                        m.set_dynamic_prior(Some(vec![vec![0.05; k]])).unwrap();
                    }
                    let from = |start: Option<[f64; 2]>| {
                        let mut m = m.clone();
                        m.beta = start.map(|s| {
                            let mut b = vec![0.0; k - 2];
                            b.extend(s);
                            crate::model::Fit(vec![b])
                        });
                        m.solve();
                        let b = &m.coefficients().unwrap()[0];
                        [b[k - 2], b[k - 1]]
                    };
                    let own = from(None);
                    let size = 1.0 + own[0].abs() + own[1].abs();
                    for start in [[0.4, -0.1], [-8.0, 8.3], [0.0, 0.3], [-20.0, 20.0]] {
                        let got = from(Some(start));
                        for (g, o) in got.iter().zip(&own) {
                            assert!(
                                (g - o).abs() <= 1e-4 * size,
                                "sum {sum} intercept {intercept} standardize {standardize} \
                                 ridge {ridge} prior {prior:?} apart {apart} total {total:?}: \
                                 {got:?} from {start:?}, {own:?} from none"
                            );
                            // Equal columns: no part of the start is left.
                            if apart == 0.0 && ridge < 1e-6 && prior.is_none_or(|p| p < 1e-6) {
                                assert_eq!(g.to_bits(), o.to_bits(), "{start:?}");
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 3000, "{cases}");
}

/// Between equal columns the split is the prior's on every path, whether it
/// comes from `prior_from`, from `coef_prior` or from both, and an earlier
/// fit moves no bit of it. Under a penalty of 1e-9 the solve itself finds the
/// split; under one of 1e-15 only the start holds it.
#[test]
fn the_split_between_equal_columns_is_the_priors() {
    for (sum, intercept, standardize) in [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, false),
        (true, true, false),
    ] {
        for (what, ridge, tau, c0) in [
            ("prior_from", 0.0, Some(1e-9), false),
            ("coef_prior", 1e-9, None, true),
            ("both", 1e-9, Some(1e-9), true),
            // So weak that the solver leaves the split where it starts.
            ("a weak prior_from", 0.0, Some(1e-15), false),
            ("a weak coef_prior", 1e-15, None, true),
            ("both weak", 1e-15, Some(1e-15), true),
        ] {
            let k = 2 + usize::from(intercept);
            let mut to = vec![0.0; k - 2];
            to.extend([0.1, 0.3]);
            let mut m = model((sum, intercept, standardize), ridge, tau, None);
            if c0 {
                let mut cfg = (*m.cfg).clone();
                cfg.coef_prior = Some(vec![to.clone()]);
                m = EwRidge::new(cfg).unwrap();
            }
            let mut r = Draw(0x9E37_79B9_7F4A_7C15);
            for i in 0..=60 {
                if tau.is_some() {
                    m.set_dynamic_prior(Some(vec![to.clone()])).unwrap();
                }
                if i == 60 {
                    break;
                }
                let a = r.unit() - 0.5;
                let y = 0.7 * a + 0.1 * (r.unit() - 0.5);
                m.step(&[a, a], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            let from = |start: Option<[f64; 2]>| {
                let mut m = m.clone();
                m.beta = start.map(|s| {
                    let mut b = vec![0.0; k - 2];
                    b.extend(s);
                    crate::model::Fit(vec![b])
                });
                m.solve();
                let b = &m.coefficients().unwrap()[0];
                [b[k - 2], b[k - 1]]
            };
            let tag = format!("{what} sum {sum} intercept {intercept} standardize {standardize}");
            let cold = from(None);
            assert!((cold[0] - cold[1] + 0.2).abs() < 1e-5, "{tag}: {cold:?}");
            let warm = from(Some([0.4, -0.1]));
            assert_eq!(warm.map(f64::to_bits), cold.map(f64::to_bits), "{tag}");
        }
    }
}
