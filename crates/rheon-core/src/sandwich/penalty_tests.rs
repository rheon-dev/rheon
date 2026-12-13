//! The fit's penalty in the bread (review 1211, LIN-02): `(B + P)⁻¹ M (B +
//! P)⁻¹` against its definition by faer's LU (`crate::oracle`), in the
//! features' own units, with a penalty on the slopes alone and with one on
//! the intercept too, which in the frame the sums are kept in (about the
//! first row) is not diagonal.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Rows of two features far from 0 (levels 30 and -7), and an error.
fn rows(n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            let x = vec![30.0 + lcg(&mut st), -7.0 + 2.0 * lcg(&mut st)];
            let e = lcg(&mut st) * (1.0 + x[0].abs() / 30.0);
            (x, e)
        })
        .collect()
}

/// `sqrt(diag((B + P)⁻¹ M (B + P)⁻¹))` over `z = [1, x]` in raw units.
fn definition(rows: &[(Vec<f64>, f64)], pen: &[f64]) -> Vec<f64> {
    let d = 3;
    let (mut b, mut m) = (vec![0.0; d * d], vec![0.0; d * d]);
    for (x, e) in rows {
        let z = [1.0, x[0], x[1]];
        for i in 0..d {
            for j in 0..d {
                b[i * d + j] += z[i] * z[j];
                m[i * d + j] += e * e * z[i] * z[j];
            }
        }
    }
    for i in 0..d {
        b[i * d + i] += pen[i];
    }
    let x = crate::oracle::solve_columns(&b, &m, d);
    let xt: Vec<f64> = (0..d * d).map(|n| x[(n % d) * d + n / d]).collect();
    let v = crate::oracle::solve_columns(&b, &xt, d);
    (0..d).map(|i| v[i * d + i].sqrt()).collect()
}

#[test]
fn the_penalty_is_added_to_the_bread_in_the_features_own_units() {
    let rows = rows(400, 1211);
    let mut s = Sandwich::new(2, true, 0);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    for pen in [[0.0, 40.0, 4.0], [25.0, 40.0, 4.0], [0.0, 0.0, 0.0]] {
        let got = s
            .standard_errors_penalized(&[0, 1], false, Some(&pen))
            .unwrap();
        let want = definition(&rows, &pen);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-9 * w,
                "{pen:?}, coefficient {i}: {g} against {w}"
            );
        }
    }
    // No penalty is the unpenalized read, to the bit.
    assert_eq!(
        s.standard_errors_penalized(&[0, 1], true, Some(&[0.0; 3])),
        s.standard_errors(&[0, 1], true)
    );
}

#[test]
fn a_bread_that_does_not_factor_does_under_a_penalty() {
    // The two features one column twice: `B` is singular, `B + P` is not.
    let rows: Vec<(Vec<f64>, f64)> = rows(200, 7)
        .into_iter()
        .map(|(x, e)| (vec![x[0], x[0]], e))
        .collect();
    let mut s = Sandwich::new(2, true, 0);
    for (x, e) in &rows {
        s.update(x, *e, 1.0, 1.0);
    }
    // Unpenalized, the factor drops the repeated column and reads its
    // coefficient as exact.
    let bare = s.standard_errors(&[0, 1], false).unwrap();
    assert!(bare.contains(&0.0), "{bare:?}");
    let se = s
        .standard_errors_penalized(&[0, 1], false, Some(&[0.0, 5.0, 5.0]))
        .unwrap();
    assert!(se.iter().all(|v| v.is_finite() && *v > 0.0), "{se:?}");
}

/// The weight sum is kept beside the bread where asked, at its decay; with
/// an intercept and a plain bread it is the bread's first entry, to the bit.
#[test]
fn the_weight_sum_is_the_breads_rows_at_its_decay() {
    let rows = rows(50, 3);
    let mut kept = Sandwich::new(2, false, 0).with_cover().with_weight_sum();
    let mut plain = Sandwich::new(2, true, 0).with_cover();
    let mut want = 0.0;
    for (t, (x, e)) in rows.iter().enumerate() {
        let (lam, w) = (0.97, 0.5 + (t % 3) as f64);
        kept.update_scored_ready(x, *e, 1.0, lam, w, 1.0, true);
        plain.update_scored_ready(x, *e, 1.0, lam, w, 1.0, true);
        want = want * lam + w;
    }
    assert_eq!(kept.weight_sum(true), Some(want));
    assert_eq!(plain.weight_sum(true), Some(want));
    assert_eq!(plain.weight_sum(false), None);
    assert_eq!(
        Sandwich::new(2, false, 0).with_cover().weight_sum(true),
        None
    );
}
