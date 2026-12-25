//! `qp_solve` without a binding constraint against the ridge it states,
//! solved by faer's LU (`crate::oracle`).

use super::*;
use crate::gramfit::merge_tests::{gram_of, rows};
use crate::oracle;

#[test]
fn an_unconstrained_solve_is_the_ridge_on_the_gram() {
    let g = gram_of(&rows(3, 60, 3, 2.0));
    let arrays = g.arrays();
    let slots = [1, 2, 3];
    let free = Constraint {
        lo: vec![f64::NEG_INFINITY; 3],
        hi: vec![f64::INFINITY; 3],
        sum: None,
    };
    let k = g.k;
    let ridges = [0.1, 2.0];
    for standardize in [false, true] {
        let got = qp_solve(&arrays, 0, &slots, Some(0), &ridges, standardize, &free);
        assert_eq!(got.hit_max_iter, [false, false]);
        assert_eq!(got.coefs.len(), 2 * k);
        for (r, &ridge) in ridges.iter().enumerate() {
            let s: Vec<f64> = slots
                .iter()
                .map(|&i| {
                    if standardize {
                        g.comoments[i * k + i].sqrt()
                    } else {
                        1.0
                    }
                })
                .collect();
            let mut a = vec![0.0; 9];
            for (p, &i) in slots.iter().enumerate() {
                for (q, &j) in slots.iter().enumerate() {
                    a[p * 3 + q] = g.comoments[i * k + j] / (s[p] * s[q]);
                }
                a[p * 3 + p] += ridge;
            }
            let rhs: Vec<f64> = slots
                .iter()
                .enumerate()
                .map(|(p, &i)| g.cross_centred[i] / s[p])
                .collect();
            let b: Vec<f64> = oracle::solve(&a, &rhs)
                .iter()
                .zip(&s)
                .map(|(v, s)| v / s)
                .collect();
            let mean_part: f64 = slots
                .iter()
                .enumerate()
                .map(|(p, &i)| g.means_by_target[i] * b[p])
                .sum();
            let b0 = g.cross_moments[0] - mean_part;
            let row = &got.coefs[r * k..(r + 1) * k];
            for (p, &i) in slots.iter().enumerate() {
                assert!(
                    (row[i] - b[p]).abs() <= 1e-9,
                    "{standardize} ridge {ridge} slope {p}: {} vs {}",
                    row[i],
                    b[p]
                );
            }
            assert!((row[0] - b0).abs() <= 1e-9, "{} vs {b0}", row[0]);
        }
    }
}

/// A solve of one column with an intercept, one feature or two, is the ridge
/// slope on the centred co-moment and the intercept that carries the means.
#[test]
fn a_solve_of_one_slot_with_an_intercept_is_its_ridge_by_hand() {
    let free = Constraint {
        lo: vec![f64::NEG_INFINITY],
        hi: vec![f64::INFINITY],
        sum: None,
    };
    for features in [1, 2] {
        let g = gram_of(&rows(5, 40, features, 2.0));
        let arrays = g.arrays();
        let k = g.k;
        for slot in 1..k {
            let got = qp_solve(&arrays, 0, &[slot], Some(0), &[0.3], false, &free);
            let slope = g.cross_centred[slot] / (g.comoments[slot * k + slot] + 0.3);
            let icept = g.cross_moments[0] - g.means_by_target[slot] * slope;
            for (at, want) in [(slot, slope), (0, icept)] {
                assert!(
                    (got.coefs[at] - want).abs() <= 1e-10 * (1.0 + want.abs()),
                    "{features} {slot}: {} {want}",
                    got.coefs[at]
                );
            }
        }
    }
}
