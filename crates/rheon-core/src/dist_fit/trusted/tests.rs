use super::*;

#[test]
fn the_packed_index_runs_row_by_row() {
    let three: Vec<usize> = (0..3)
        .flat_map(|i| (i..3).map(move |j| packed_at(3, i, j)))
        .collect();
    assert_eq!(three, (0..6).collect::<Vec<_>>());
    let four: Vec<usize> = (0..4)
        .flat_map(|i| (i..4).map(move |j| packed_at(4, i, j)))
        .collect();
    assert_eq!(four, (0..10).collect::<Vec<_>>());
    let m = full::<3, 6>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(m, [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]]);
}

#[test]
fn solve_agrees_with_the_matrix_on_the_free_coordinates() {
    let m = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]];
    let b = [1.0, -2.0, 0.5];
    let x = solve(&m, &b, [true; 3]).unwrap();
    let back = mat_vec(&m, &x);
    for k in 0..3 {
        assert!((back[k] - b[k]).abs() < 1e-12, "{k}");
    }
    // Coordinate 1 held: the 2 × 2 system of the others, 0 in its place.
    let x = solve(&m, &b, [true, false, true]).unwrap();
    assert_eq!(x[1], 0.0);
    for k in [0, 2] {
        let r = m[k][0] * x[0] + m[k][2] * x[2];
        assert!((r - b[k]).abs() < 1e-12, "{k}");
    }
    assert!(solve(&[[0.0; 3]; 3], &b, [true; 3]).is_none());
}

/// Sums of a fit at the origin, the information the identity.
struct Sums {
    anchor: [f64; 3],
    g_t: [f64; 3],
    c_t: [f64; 6],
    w_t: f64,
}

impl Sums {
    fn new() -> Self {
        Self {
            anchor: [0.0; 3],
            g_t: [1.0, 2.0, 3.0],
            c_t: [5.0, 0.0, 0.0, 5.0, 0.0, 5.0],
            w_t: 5.0,
        }
    }
    fn trusted(&mut self) -> Trusted<'_, 3, 6> {
        Trusted {
            anchor: &mut self.anchor,
            g_t: &mut self.g_t,
            c_t: &mut self.c_t,
            w_t: &mut self.w_t,
        }
    }
}

const EYE: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0];

fn row(step: [f64; 3]) -> Row<3, 6> {
    Row {
        step,
        w: 1.0,
        score: [0.0; 3],
        curvature: EYE,
        moved: None,
    }
}

#[test]
fn the_trust_radius_is_read_from_each_side() {
    for (r2, restarts) in [
        (TRUST_RADIUS2 * (1.0 - 1e-9), false),
        (TRUST_RADIUS2 * (1.0 + 1e-9), true),
    ] {
        let mut s = Sums::new();
        let theta = [r2.sqrt(), 0.0, 0.0];
        let moved = s.trusted().take(&row(theta), &theta, &EYE);
        assert_eq!(moved, restarts, "radius² {r2}");
        if restarts {
            assert_eq!(s.anchor, theta);
            assert_eq!((s.g_t, s.c_t, s.w_t), ([0.0; 3], [0.0; 6], 0.0));
        } else {
            assert_eq!(s.anchor, [0.0; 3]);
            assert_eq!(s.w_t, 6.0);
            // G_T − C_T d: 1 − 5 √r2 on the moved coordinate.
            assert!((s.g_t[0] - (1.0 - 5.0 * r2.sqrt())).abs() < 1e-12);
        }
    }
}

#[test]
fn a_curvature_that_moves_with_the_fit_carries_the_score_by_its_two_ends() {
    let mut s = Sums::new();
    let d = [0.1, 0.0, 0.0];
    let mut r = row(d);
    // `W_T I` doubles on the moved coordinate over the step: `C_T` takes the
    // change, and `G_T` moves by the mean of the curvature at the two ends.
    r.moved = Some((
        [10.0, 0.0, 0.0, 5.0, 0.0, 5.0],
        [5.0, 0.0, 0.0, 5.0, 0.0, 5.0],
    ));
    s.trusted().take(&r, &d, &EYE);
    assert!((s.g_t[0] - (1.0 - 0.5 * (5.0 + 10.0) * 0.1)).abs() < 1e-15);
    assert_eq!(s.c_t[0], 10.0 + 1.0);
    // A fit that does not move leaves the curvature as it was, to the bit.
    let mut s = Sums::new();
    let mut r = row([0.0; 3]);
    r.moved = Some((EYE.map(|v| 5.0 * v), EYE.map(|v| 5.0 * v)));
    s.trusted().take(&r, &[0.0; 3], &EYE);
    assert_eq!(s.c_t, [6.0, 0.0, 0.0, 6.0, 0.0, 6.0]);
    assert_eq!(s.g_t, [1.0, 2.0, 3.0]);
}

#[test]
fn every_sum_decays_and_the_anchor_does_not() {
    let mut s = Sums::new();
    s.anchor = [1.0, 2.0, 3.0];
    s.trusted().decay(0.5);
    assert_eq!(s.anchor, [1.0, 2.0, 3.0]);
    assert_eq!((s.g_t, s.w_t), ([0.5, 1.0, 1.5], 2.5));
    assert_eq!(s.c_t, [2.5, 0.0, 0.0, 2.5, 0.0, 2.5]);
}

#[test]
fn the_verdict_reads_the_share_and_the_decrement_from_each_side() {
    // Unit weights, `W = 1`: `Σω²/W = 1`. One coordinate free, its
    // information 1: the statistic is `g² / W_T²`.
    let free = [true, false, false];
    let at = CHI2_95[0].sqrt();
    let g = |v: f64| [v, 0.0, 0.0];
    assert!(converged(&g(at * (1.0 - 1e-9)), 1.0, &EYE, 1.0, 1.0, free));
    assert!(!converged(&g(at * (1.0 + 1e-9)), 1.0, &EYE, 1.0, 1.0, free));
    // The trusted share: half the weight, and a hair under it.
    assert!(converged(&g(0.0), 0.5, &EYE, 1.0, 1.0, free));
    assert!(!converged(
        &g(0.0),
        0.5 * (1.0 - 1e-12),
        &EYE,
        1.0,
        1.0,
        free
    ));
    // No weight, or a weight that is not a number, is not converged.
    assert!(!converged(&g(0.0), 0.0, &EYE, 0.0, 0.0, free));
    assert!(!converged(&g(0.0), 1.0, &EYE, f64::NAN, 1.0, free));
    // Three free coordinates read against `χ²₃`.
    let all = [true; 3];
    let at3 = CHI2_95[2].sqrt();
    assert!(converged(&g(at3 * (1.0 - 1e-9)), 1.0, &EYE, 1.0, 1.0, all));
    assert!(!converged(&g(at3 * (1.0 + 1e-9)), 1.0, &EYE, 1.0, 1.0, all));
}
