//! The Gram's own shape, the correlation form's dead columns, the warm-up's
//! arithmetic, a ridge's degrees of freedom and residuals, a merge with the
//! intercept off the first column, and the lasso path's weights and length.

use super::cd::warming_up;
use super::merge_tests::{Rows, close, gram_of, joined, rows};
use super::*;

#[test]
fn comoments_report_the_numbers_they_hold() {
    let full = Comoments::Full(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(full.len(), 4);
    assert!(!full.is_empty());
    assert!(!full.is_packed());
    assert!(Comoments::Full(&[]).is_empty());
    assert!(Comoments::Packed(&[1.0]).is_packed());
    assert!(Comoments::Packed32(&[1.0]).is_packed());
    assert!(!Comoments::Full32(&[1.0]).is_packed());
}

/// A column of no variance is dead: 1 on the diagonal and 0 off it.
#[test]
fn a_column_of_no_variance_is_dead() {
    let s = Scaling::of([4.0, 0.0].into_iter());
    assert_eq!(s.live, [true, false]);
    assert_eq!(s.scale, [2.0, 1.0]);

    let (means, comoments) = ([0.0; 3], [4.0, 0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5, 1.0]);
    let g = GramArrays {
        k: 3,
        means: &means,
        comoments: Comoments::Full(&comoments),
        cross_moments: &[0.0; 3],
        means_by_target: &[0.0; 3],
        cross_centred: &[0.0; 3],
        weight_sum: 1.0,
        target_weights: &[1.0],
        target_means: &[0.0],
        target_vars: &[0.0],
        target_n_kish: &[1.0],
        within: None,
    };
    let slots = [0, 1, 2];
    let r = GramRows::new(g, &slots, None);
    assert_eq!(CorrRows::order(&r), 3);
    let mut row = [0.0; 3];
    r.row(1, &mut row);
    assert_eq!(row, [0.0, 1.0, 0.0]);
    r.row(0, &mut row);
    assert_eq!(row, [1.0, 0.0, 0.5]);
}

/// The warm-up: at most `k` degrees of freedom leave only the penalty, the
/// intercept spends one, and the bound is met only below it.
#[test]
fn the_warm_up_is_the_bound_on_the_best_rate() {
    // 10 rows' worth less the intercept are 9 degrees of freedom for 9
    // features.
    assert!(warming_up(Some(10.0), 9, true, 0.0, (1000, 1e-6)));
    // No degree of freedom and no feature: the edge is 0, not 0/0.
    assert!(warming_up(Some(1.0), 0, true, 0.0, (10, 1e-6)));
    // Below the degrees of freedom the best rate is `l2 / (1 + l2)`, 0.5.
    let tol = (-15.0f64).exp();
    assert!(warming_up(Some(2.0), 5, false, 1.0, (10, tol)));
    // A need of exactly 1 sweeps is no warm-up: `need` must be below 1.
    let mut tol = (-2.0f64).exp();
    for _ in 0..1000 {
        let need = crate::ln_basic(1.0 / tol) / 2.0;
        if need == 1.0 {
            break;
        }
        tol = if need < 1.0 {
            tol.next_down()
        } else {
            tol.next_up()
        };
    }
    assert_eq!(crate::ln_basic(1.0 / tol) / 2.0, 1.0);
    assert!(!warming_up(Some(2.0), 5, false, 0.0, (1, tol)));
    assert!(warming_up(Some(2.0), 5, false, 0.0, (2, tol)));
}

/// One feature, no intercept: the residuals' variance is never below 0, and
/// no degree of freedom left gives no `sigma2`.
#[test]
fn a_ridge_fit_with_no_residual_left_and_one_with_no_freedom_left() {
    let fit = |target_var: f64| {
        let g = GramArrays {
            k: 1,
            means: &[0.0],
            comoments: Comoments::Full(&[1.0]),
            cross_moments: &[1.0],
            means_by_target: &[0.0],
            cross_centred: &[1.0],
            weight_sum: 1.0,
            target_weights: &[1.0],
            target_means: &[0.0],
            target_vars: &[target_var],
            target_n_kish: &[1.0],
            within: None,
        };
        ridge_fits(&g, &[0], &[0], None, 0.0, false).remove(0)
    };
    let over = fit(0.5);
    assert_eq!(over.resid_var, 0.0);
    let spent = fit(2.0);
    assert_eq!(spent.resid_var, 1.0);
    assert!(spent.sigma2.is_nan(), "{}", spent.sigma2);
}

/// The intercept's column moved to position 1: the merge is still the Gram
/// of the pooled rows.
#[test]
fn a_merge_with_the_intercept_second_is_the_gram_of_the_pooled_rows() {
    let parts: Vec<Rows> = (0..3)
        .map(|s| {
            let mut r = rows(s, 40 + 25 * s as usize, 3, 2.0);
            r.z.iter_mut().for_each(|z| z.swap(0, 1));
            r
        })
        .collect();
    let grams: Vec<OwnedGram> = parts.iter().map(gram_of).collect();
    let views: Vec<GramArrays<'_>> = grams.iter().map(OwnedGram::arrays).collect();
    let got = merge(&views, &[0, 1, 2, 3], Some(1));
    let want = gram_of(&joined(&parts.iter().collect::<Vec<_>>()));
    let tol = 1e-12;
    close(&got.comoments, &want.comoments, tol, "comoments");
    close(&got.cross_moments, &want.cross_moments, tol, "cross");
    close(&got.cross_centred, &want.cross_centred, tol, "centred");
    close(&got.target_vars, &want.target_vars, tol, "vars");
    close(&got.target_means, &want.target_means, tol, "means");
}

/// Penalty weights of 2 halve the penalties of the path, and a path has a
/// knot.
#[test]
fn a_weighted_path_takes_its_weights() {
    let r = [1.0, 0.25, 0.25, 1.0];
    let d = [1.0, 0.5];
    let rows = DenseRows { r: &r, k: 2 };
    let limits = LarsLimits {
        max_steps: None,
        max_active: None,
    };
    let path = lars_lasso_weighted(&rows, &d, &[true, true], &[2.0, 2.0], limits).unwrap();
    assert_eq!(path.penalties[0], 0.5);
    assert!(!path.is_empty());
    let none = LarsPath {
        penalties: Vec::new(),
        coefs: Vec::new(),
        active: Vec::new(),
        stop: LarsStop::End,
    };
    assert!(none.is_empty());
}
