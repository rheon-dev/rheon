//! `glm`'s `standardize` (docs/PLAN.md task 607): the penalty's diagonal
//! under each of its three forms, read after every row against the
//! features' weighted moments written longhand, decay and weights
//! included; a feature constant for a stretch, on both sides of the row it
//! first varies; and a state of each form continuing to the bit.

use super::tests::{cfg_of, stream_of};
use super::*;

fn cfg(standardize: Option<bool>) -> GlmCfg {
    GlmCfg {
        decay: Decay::Lam(0.99),
        ridge: 1.5,
        standardize,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    }
}

/// The rows: the study's two features, the second at 4 plus its draw, and
/// constant at 4 over the first `flat` rows; weights from 0.5 to 1.5.
fn rows(flat: usize) -> Vec<(Vec<f64>, f64, f64)> {
    stream_of(GlmFamily::Poisson, 3, 200, 31)
        .into_iter()
        .enumerate()
        .map(|(t, (x, y))| {
            let x1 = if t < flat { 4.0 } else { 4.0 + x[1] };
            (vec![x[0], x1], y, 0.5 + (t % 3) as f64 * 0.5)
        })
        .collect()
}

/// After every row, each slope's penalty is `R` times its feature's
/// spread about its weighted mean (`True`), its weighted mean square
/// (`None`) or 1 (`False`), the moments decayed by `lam` a row, written
/// longhand: within 1e-12. Under `True`, a feature constant so far has a
/// spread of exactly 0 and takes `R` itself, to the row before it varies;
/// from the row it varies on, its spread.
#[test]
fn the_penalty_reads_the_moments_its_form_names() {
    let flat = 40;
    for standardize in [Some(true), None, Some(false)] {
        let mut m = Glm::new(cfg(standardize)).unwrap();
        let (mut w, mut s1, mut s2) = (0.0, [0.0; 2], [0.0; 2]);
        for (t, (x, y, wt)) in rows(flat).iter().enumerate() {
            m.step(x, &[Some(*y)], 1.0, *wt);
            w = 0.99 * w + wt;
            for i in 0..2 {
                s1[i] = 0.99 * s1[i] + wt * x[i];
                s2[i] = 0.99 * s2[i] + wt * x[i] * x[i];
            }
            let mut pen = Vec::new();
            penalties_into(&m.cfg, &m.x_square[..2], &mut pen);
            for i in 0..2 {
                let (mean, square) = (s1[i] / w, s2[i] / w);
                let want = match standardize {
                    Some(false) => 1.5,
                    None => 1.5 * square,
                    Some(true) if i == 1 && t < flat => {
                        assert_eq!(m.x_square[1], 0.0, "row {t}: a constant's spread");
                        1.5
                    }
                    // A single row, or every row alike so far, has no
                    // spread: the unit penalty, the longhand's spread 0 to
                    // its rounding.
                    Some(true) if m.x_square[i] == 0.0 => {
                        let spread = square - mean * mean;
                        assert!(spread.abs() <= 1e-12 * square, "row {t}: {spread}");
                        1.5
                    }
                    Some(true) => 1.5 * (square - mean * mean),
                };
                let got = pen[i + 1];
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1e-3),
                    "{standardize:?}, row {t}, feature {i}: {got} against {want}"
                );
            }
        }
    }
}

/// Each form saved and loaded mid-stream continues to the bit, and only
/// `True` beside an intercept keeps the features' means.
#[test]
fn each_form_continues_to_the_bit() {
    let data = rows(20);
    for standardize in [Some(true), None, Some(false)] {
        let mut a = Glm::new(cfg(standardize)).unwrap();
        assert_eq!(a.x_mean.is_empty(), standardize != Some(true));
        for (x, y, w) in &data[..90] {
            a.step(x, &[Some(*y)], 1.0, *w);
        }
        let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
        let mut b = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
        for (x, y, w) in &data[90..] {
            let (p, q) = (
                a.step(x, &[Some(*y)], 1.0, *w),
                b.step(x, &[Some(*y)], 1.0, *w),
            );
            assert_eq!(p.pred[0].to_bits(), q.pred[0].to_bits(), "{standardize:?}");
        }
        let mut bad = a.clone();
        if standardize == Some(true) {
            bad.x_mean.pop();
        } else {
            bad.x_mean.push(0.0);
        }
        assert!(Glm::restore(&bad.state()).is_err(), "{standardize:?}");
    }
}
