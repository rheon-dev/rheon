//! The point a bounded solve's penalties pull to, and where it starts.

use super::*;

/// Each coefficient's centre is `(r c0 + t bp) / (r + t)` of its own
/// weights, `c0` 0 where there is none, and 0 where neither pulls.
#[test]
fn the_penalties_centre_is_the_weighted_mean_of_their_targets() {
    let bp = [1.0, -2.0, 5.0, 3.0];
    let c0 = [10.0, 4.0, -1.0, 7.0];
    let weights = |i: usize| [(9.0, 9.0), (3.0, 1.0), (0.5, 1.5), (0.0, 0.0)][i];
    assert_eq!(
        penalty_centre(&bp, Some(&c0), 1..4, weights),
        [
            (3.0 * 4.0 + 1.0 * -2.0) / 4.0,
            (0.5 * -1.0 + 1.5 * 5.0) / 2.0,
            0.0,
        ]
    );
    // No target of the ridge's: its pull is to 0.
    assert_eq!(penalty_centre(&bp, None, 1..2, weights), [-2.0 / 4.0]);
    assert_eq!(
        penalty_centre(&bp, Some(&c0), 0..0, weights),
        Vec::<f64>::new()
    );
}

/// The solve starts at the fit before it, from coefficient `off` on, where
/// that is finite and the answer forgets it; else at the penalties' centre.
#[test]
fn the_solve_starts_at_the_fit_before_where_it_is_forgotten() {
    let prev = [7.0, 1.5, -2.5];
    let centre = vec![0.25, 0.5];
    let at = |prev: Option<&[f64]>, a: &[f64]| {
        let mut gram = Gram::new(false);
        let mut qp = QpWork::default();
        start(prev, 1, centre.clone(), a, |_| 0.0, &mut gram, &mut qp)
    };
    let definite = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(at(Some(&prev), &definite), [1.5, -2.5]);
    // Equal columns with no penalty: the answer keeps the start.
    assert_eq!(at(Some(&prev), &[1.0, 1.0, 1.0, 1.0]), centre);
    assert_eq!(at(Some(&[7.0, f64::NAN, 1.0]), &definite), centre);
    assert_eq!(at(Some(&[7.0, 1.0]), &definite), centre);
    assert_eq!(at(None, &definite), centre);
}
