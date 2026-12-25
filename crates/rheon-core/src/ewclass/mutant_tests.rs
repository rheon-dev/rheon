//! The diagonal classes under `reg_param` against their densities written
//! out, the pooled shrinkage at large magnitudes, variances of 0, and a row
//! of weight 0.

use super::*;

fn cfg(k: usize, nc: usize, covariance: Covariance, precision_prior: f64) -> EwClassCfg {
    EwClassCfg {
        n_features: k,
        n_classes: nc,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        covariance,
        precision_prior,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

fn reg(r: f64) -> EwClassOpts {
    EwClassOpts {
        reg_param: Some(r),
        ..Default::default()
    }
}

/// Rows of two classes, two features.
const ROWS: [([f64; 2], usize); 7] = [
    ([0.0, 1.0], 0),
    ([1.0, 3.0], 0),
    ([5.0, 4.0], 1),
    ([2.0, 2.0], 0),
    ([4.0, 8.0], 1),
    ([3.0, 2.0], 0),
    ([7.0, 6.0], 1),
];

/// The posteriors of `x` under per-class normals with independent features,
/// each variance `(1 − r)·var + r + prior/n_c`, the classes' shares as
/// their priors.
fn posteriors(x: [f64; 2], r: f64, prior: f64) -> [f64; 2] {
    let score = |c: usize| {
        let rows: Vec<[f64; 2]> = ROWS.iter().filter(|p| p.1 == c).map(|p| p.0).collect();
        let n = rows.len() as f64;
        let mut ell = (n / ROWS.len() as f64).ln();
        for i in 0..2 {
            let mean = rows.iter().map(|p| p[i]).sum::<f64>() / n;
            let var = rows.iter().map(|p| (p[i] - mean).powi(2)).sum::<f64>() / n;
            let v = (1.0 - r) * var + r + prior / n;
            ell -= 0.5 * v.ln() + 0.5 * (x[i] - mean).powi(2) / v;
        }
        ell
    };
    let (a, b) = (score(0).exp(), score(1).exp());
    [a / (a + b), b / (a + b)]
}

/// Diagonal classes under `reg_param` are the normals with each variance
/// shrunk toward 1 by it, the fading ridge beside.
#[test]
fn diagonal_classes_under_reg_param_are_the_shrunk_normals() {
    for (r, prior) in [(0.3, 0.5), (0.8, 2.0), (0.0, 0.25)] {
        let mut m = EwClass::with_opts(cfg(2, 2, Covariance::Diagonal, prior), reg(r)).unwrap();
        for (x, c) in ROWS {
            m.step(&x, &[Some(c as f64)], 1.0, 1.0);
        }
        for x in [[1.0, 2.0], [4.0, 5.0], [3.0, 4.0]] {
            let got = m.predict(&x, 1.0).pred;
            let want = posteriors(x, r, prior);
            for c in 0..2 {
                assert!(
                    (got[1 + c] - want[c]).abs() < 1e-12,
                    "r {r}, {x:?}: {got:?} {want:?}"
                );
            }
        }
    }
}

/// A class with a variance of 0 and no ridge takes the jitter the model
/// with no `reg_param` takes: `reg_param = 0` changes nothing.
#[test]
fn a_variance_of_zero_takes_the_jitter_under_reg_param_0() {
    let read = |opts: EwClassOpts| {
        let mut m = EwClass::with_opts(cfg(2, 2, Covariance::Diagonal, 0.0), opts).unwrap();
        // Each class holds one point.
        for c in [0usize, 1, 0, 1] {
            let x = [c as f64, 2.0 * c as f64];
            m.step(&x, &[Some(c as f64)], 1.0, 1.0);
        }
        m.predict(&[0.0, 0.0], 1.0).pred
    };
    let smoothed = read(EwClassOpts {
        var_smoothing: Some(0.0),
        ..Default::default()
    });
    let got = read(reg(0.0));
    assert_eq!(got, smoothed);
}

/// Positive variances are read as they are, with no jitter ladder: the
/// ladder's first rung gives the same bits, so only the count tells.
#[test]
fn positive_variances_take_no_jitter() {
    let smoothed = EwClassOpts {
        var_smoothing: Some(0.0),
        ..Default::default()
    };
    for opts in [smoothed, reg(0.0)] {
        let mut m = EwClass::with_opts(cfg(2, 2, Covariance::Diagonal, 0.0), opts).unwrap();
        for (x, c) in ROWS {
            m.step(&x, &[Some(c as f64)], 1.0, 1.0);
        }
        let before = JITTERED.with(|t| t.get());
        assert!(m.predict(&[1.0, 2.0], 1.0).pred[1].is_finite());
        assert_eq!(JITTERED.with(|t| t.get()), before);
    }
}

/// The pooled shrinkage is of the data's own size: features `2^300` larger
/// leave the posteriors as they are, though their fourth moments are past
/// any double.
#[test]
fn the_pooled_shrinkage_is_the_same_at_any_size() {
    let read = |scale: f64| {
        let mut c = cfg(2, 2, Covariance::Shared, 1e-300);
        c.shrinkage = Some(crate::Shrinkage::LedoitWolf);
        let mut m = EwClass::new(c).unwrap();
        for (x, class) in ROWS {
            let x = [x[0] * scale, x[1] * scale];
            m.step(&x, &[Some(class as f64)], 1.0, 1.0);
        }
        m.predict(&[3.0 * scale, 3.0 * scale], 1.0).pred
    };
    let (small, large) = (read(1.0), read(2f64.powi(300)));
    for c in 0..3 {
        assert!((small[c] - large[c]).abs() < 1e-9, "{small:?} {large:?}");
    }
}

/// A row of weight 0 leaves the model as the same row without a label: it
/// is learned by no class.
#[test]
fn a_row_of_weight_0_is_learned_by_no_class() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for window in [None, Some(100.0)] {
            let mut c = cfg(2, 2, covariance, 0.5);
            c.window = window;
            let mut m = EwClass::new(c).unwrap();
            for (x, class) in &ROWS[..4] {
                m.step(x, &[Some(*class as f64)], 1.0, 1.0);
            }
            let (mut labelled, mut bare) = (m.clone(), m.clone());
            labelled.step(&[9.0, 9.0], &[Some(1.0)], 1.0, 0.0);
            bare.step(&[9.0, 9.0], &[None], 1.0, 0.0);
            assert_eq!(labelled, bare, "{covariance:?} {window:?}");
        }
    }
}
