//! The penalty a robust sandwich adds to its bread, against its definition
//! `lambda w D` (and the prior's `tau`) slot by slot, and the unread solve's
//! conditions.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{InflationForm, OnlineModel};

/// Each column's variance over `data`'s rows of target `t` at weight 2, or
/// its mean square through the origin.
fn d2(data: &[Row], t: usize, centred: bool) -> Vec<f64> {
    let rows: Vec<&Row> = data.iter().filter(|r| r.y[t].is_some()).collect();
    let n = rows.len() as f64;
    (0..3)
        .map(|i| {
            let mean = rows.iter().map(|r| r.x[i]).sum::<f64>() / n;
            let at = if centred { mean } else { 0.0 };
            rows.iter().map(|r| (r.x[i] - at).powi(2)).sum::<f64>() / n
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Plain,
    Standardized,
    Relative,
    Sum,
}

#[test]
fn each_slots_penalty_is_its_fits() {
    use Form::*;
    let mut data = rows(20, 3, 2, 51);
    for r in &mut data {
        r.x[1] *= 3.0;
        r.w = 2.0;
    }
    let w = 7.0;
    for fit in [Plain, Standardized, Relative, Sum] {
        // A prior's pooled intercept, one left out of it, and no prior.
        for prior in [None, Some(true), Some(false)] {
            for intercept in [true, false] {
                let grid = prior.is_none() && fit != Sum && fit != Relative;
                let sets: &[&[usize]] = if grid {
                    &[&[0, 1], &[1, 2]]
                } else {
                    &[&[0, 1, 2]]
                };
                let ridges: &[f64] = if fit == Sum || fit == Relative {
                    &[0.3]
                } else {
                    &[0.3, 0.9]
                };
                // No intercept to leave out of the prior.
                if !intercept && prior == Some(false) {
                    continue;
                }
                if fit == Relative && prior == Some(false) {
                    continue;
                }
                let mut c = cfg(3, 2);
                c.decay = Decay::Halflife(f64::INFINITY);
                c.fit_intercept = intercept;
                c.standardize = fit == Standardized;
                c.ridge_scale = fit == Sum;
                c.ridge = ridges.to_vec();
                if grid {
                    c.feature_sets = sets
                        .iter()
                        .map(|s| (format!("{s:?}"), s.to_vec()))
                        .collect();
                }
                c.prior_weight = prior.map(|_| 4.0);
                c.prior_include_intercept = prior != Some(false);
                let mut m = EwRidge::new(c).unwrap();
                m.set_ridge_relative(fit == Relative).unwrap();
                if prior.is_some() {
                    let n = 2 * (3 + usize::from(intercept));
                    m.set_dynamic_prior_flat(Some(&vec![0.5; n]));
                }
                feed(&mut m, &data);
                let nc = sets.len() * ridges.len();
                let off = usize::from(intercept);
                // The prior's pseudo-rows are of the rows' mean weight, 2,
                // and so is the sum scale's ridge.
                let tau = prior.map_or(0.0, |_| 8.0);
                let tau0 = if prior == Some(true) { tau } else { 0.0 };
                let mut out = vec![9.0; 7];
                for slot in 0..2 * nc {
                    let (j, c) = (slot / nc, slot % nc);
                    let (set, ridge) = (sets[c / ridges.len()], ridges[c % ridges.len()]);
                    assert!(m.bread_penalty_into(slot, w, &mut out), "{fit:?} {slot}");
                    let var = d2(&data, j, intercept);
                    let mut want = vec![0.0; 3 + off];
                    for &i in set {
                        let scale = |on: bool| if on { var[i] } else { 1.0 };
                        want[i + off] = if fit == Sum {
                            2.0 * ridge + tau
                        } else {
                            ridge * w * scale(fit == Standardized || fit == Relative)
                                + tau * scale(fit == Standardized)
                        };
                    }
                    if intercept {
                        want[0] = tau0 + if fit == Sum { 2.0 * ridge } else { 0.0 };
                    }
                    assert_eq!(out.len(), want.len());
                    for (at, (g, want)) in out.iter().zip(&want).enumerate() {
                        let what = format!(
                            "{fit:?} prior {prior:?} intercept {intercept} slot {slot} col {at}"
                        );
                        assert_close(*g, *want, 1e-12, &what);
                    }
                }
                for slot in [2 * nc, 2 * nc + 5] {
                    assert!(!m.bread_penalty_into(slot, w, &mut out), "{slot}");
                }
            }
        }
    }
}

/// A due solve is passed as unread only where nothing could read it: under
/// the bound, a plain model with no slot fit and every Gram short of its
/// rows; under a share, at a share of one half or less and a weight under
/// `(1 - share)` of the floor.
#[test]
fn a_solve_is_unread_only_where_nothing_could_read_it() {
    let bound = |prior: bool| {
        let mut c = cfg(2, 2);
        c.prior_weight = prior.then_some(1.0);
        let mut m = EwRidge::new(c).unwrap();
        m.set_inflation_form(InflationForm::Bound);
        m
    };
    assert!(bound(false).solve_is_unread(false));
    assert!(!bound(true).solve_is_unread(false));
    // Fitted slots, then one row so heavy the Gram is worth one row.
    let mut fitted = bound(false);
    feed(&mut fitted, &rows(10, 2, 2, 52));
    fitted.step(&[0.1, 0.2], &[Some(1.0), Some(2.0)], 1.0, 1e12);
    let mut forgotten = fitted.clone();
    forgotten.forget_coefficients();
    assert!(forgotten.solve_is_unread(false), "no slot holds a fit");

    for (share, unread) in [(0.25, true), (0.5, true), (0.75, false)] {
        let mut c = cfg(2, 1);
        c.min_weight = 50.0;
        c.solve_share = Some(share);
        let m = EwRidge::new(c).unwrap();
        assert_eq!(m.solve_is_unread(false), unread, "{share}");
    }
}
