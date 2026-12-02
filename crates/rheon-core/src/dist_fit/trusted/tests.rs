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

/// A coordinate a hair inside its bound whose score pushes it out: the
/// sample's maximum in the box is a hair away, so the fit is converged,
/// where the unbounded step past the bound (the verdict before the box)
/// read it as far from the maximum. From the other side, the same score
/// pushing it in is the unbounded step, not converged.
#[test]
fn a_step_that_crosses_a_bound_is_held_there() {
    let lo = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
    let hi = [f64::INFINITY, f64::INFINITY, 1.0];
    let theta = [0.0, 0.0, 1.0 - 1e-4];
    // Unit weights, `W = W_T = 1`; the bound for the two free coordinates
    // is `χ²₂`, for three `χ²₃`.
    let g = [0.5, -0.5, 100.0];
    let free = [true; 3];
    assert!(!converged(&g, 1.0, &EYE, 1.0, 1.0, free), "unbounded: 10⁴");
    assert!(converged_in(&g, 1.0, &EYE, 1.0, 1.0, &theta, &(lo, hi)));
    // Held at the bound: the step's gain there is the held coordinate's
    // `2 g ε − ε²` and the others' `½ + ½`.
    let (f, shift, stat) = box_step(&g, 1.0, &EYE, &theta, &(lo, hi)).unwrap();
    assert_eq!(f, [true, true, false]);
    assert_eq!(shift[2], 1.0 - theta[2]);
    let eps = shift[2];
    assert!(
        (stat - (0.5 + 2.0 * 100.0 * eps - eps * eps)).abs() < 1e-12,
        "{stat}"
    );
    // The score pushing in: the unbounded step stays in the box.
    let inward = [0.5, -0.5, -100.0];
    assert!(!converged_in(
        &inward,
        1.0,
        &EYE,
        1.0,
        1.0,
        &theta,
        &(lo, hi)
    ));
    // The gain at the bound against the noise, from each side: the
    // held coordinate's part is `2 g ε − ε²` with ε = 10⁻⁴.
    let room = CHI2_95[1] - 0.5;
    for (k, conv) in [(1.0 - 1e-6, true), (1.0 + 1e-6, false)] {
        let push = (room * k + eps * eps) / (2.0 * eps);
        let g = [0.5, -0.5, push];
        assert_eq!(
            converged_in(&g, 1.0, &EYE, 1.0, 1.0, &theta, &(lo, hi)),
            conv,
            "{k}"
        );
    }
}

/// Where the step stays in the box, or every held coordinate is held where
/// it stands, the box verdict is the free verdict to the bit: a fit inside
/// its bounds reads as before, and one at a bound with its score pushing out
/// holds that coordinate as before.
#[test]
fn inside_the_box_the_verdict_is_the_free_ones() {
    let lo = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
    let hi = [f64::INFINITY, f64::INFINITY, 1.0];
    // An information stiff enough that the step stays well inside the box.
    let info = [200.0, 30.0, 10.0, 150.0, 40.0, 80.0];
    let at = 10.0 * CHI2_95[2].sqrt();
    for scale in [0.5, 0.9, 1.1, 2.0] {
        let g = [at * scale * 0.6, -at * scale * 0.5, at * scale * 0.4];
        let theta = [0.0, 0.0, 0.5];
        let (free, shift, _) = box_step(&g, 1.0, &info, &theta, &(lo, hi)).unwrap();
        assert_eq!((free, shift), ([true; 3], [0.0; 3]));
        assert_eq!(
            converged_in(&g, 1.0, &info, 1.0, 1.0, &theta, &(lo, hi)),
            converged(&g, 1.0, &info, 1.0, 1.0, [true; 3]),
        );
        // At the bound, pushed out: held where it stands.
        let theta = [0.0, 0.0, 1.0];
        let g = [g[0], g[1], 5000.0];
        let (free, shift, _) = box_step(&g, 1.0, &info, &theta, &(lo, hi)).unwrap();
        assert_eq!((free, shift), ([true, true, false], [0.0; 3]));
        assert_eq!(
            converged_in(&g, 1.0, &info, 1.0, 1.0, &theta, &(lo, hi)),
            converged(&g, 1.0, &info, 1.0, 1.0, [true, true, false]),
        );
    }
    // A fixed coordinate, `lo = hi` at the fit, is held as the free
    // verdict's `false`.
    let theta = [0.25, 0.0, 0.5];
    let (lo, hi) = ([0.25, f64::NEG_INFINITY, 0.0], [0.25, f64::INFINITY, 1.0]);
    let g = [9.0, 0.5, 0.25];
    let (free, _, _) = box_step(&g, 1.0, &info, &theta, &(lo, hi)).unwrap();
    assert_eq!(free, [false, true, true]);
    assert_eq!(
        converged_in(&g, 1.0, &info, 1.0, 1.0, &theta, &(lo, hi)),
        converged(&g, 1.0, &info, 1.0, 1.0, [false, true, true]),
    );
}

/// The step in the box against `crate::oracle`'s projection (faer's LU on
/// each active set's optimality conditions, which no verdict runs), over
/// draws of the information, the score, the fit and the trusted share,
/// with two bounded coordinates, as the skewed t has: the gain to 10⁻⁹ of
/// its size, and the same coordinates left free.
#[test]
fn the_step_in_the_box_is_the_oracles() {
    let mut s = 7u64;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let lo = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, -0.9];
    let hi = [f64::INFINITY, f64::INFINITY, 0.45, 0.9];
    let mut held = 0;
    for _ in 0..400 {
        // A positive definite information: `L Lᵀ` plus the diagonal.
        let l: [f64; 16] = std::array::from_fn(|k| if k % 5 == 0 { 0.5 + u() } else { u() - 0.5 });
        let mut m = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                m[i][j] = 20.0 * (0..4).map(|k| l[i * 4 + k] * l[j * 4 + k]).sum::<f64>();
            }
        }
        let info: [f64; 10] = std::array::from_fn(|k| {
            let (mut i, mut r) = (0, k);
            while r >= 4 - i {
                r -= 4 - i;
                i += 1;
            }
            m[i][i + r]
        });
        let theta = [u(), u(), 0.45 * u(), 1.8 * u() - 0.9];
        let g: [f64; 4] = std::array::from_fn(|_| 6.0 * (u() - 0.5));
        let (w_t, w) = (0.5 + 0.5 * u(), 1.0 + u());
        let (free, _, stat) = box_step(&g, w_t, &info, &theta, &(lo, hi)).unwrap();
        // the step's gain per unit weight, at the sample's weight `w`
        let stat = stat * w;
        let big_g = g.map(|v| v * w / w_t);
        let (want, p) =
            exact_box_decrement(&big_g, &info.map(|v| v * w), &theta, &lo, &hi).unwrap();
        assert!(
            (stat - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{stat} vs {want}"
        );
        assert_eq!(free.iter().filter(|f| **f).count(), p, "{free:?}");
        held += usize::from(free.iter().any(|f| !f));
    }
    // Both kinds of draw: a step held at a bound, and one left free.
    assert!(held > 40 && held < 360, "{held} of 400 held");
}
