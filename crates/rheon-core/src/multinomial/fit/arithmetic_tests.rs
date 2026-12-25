//! A row's arithmetic against its definitions.

use super::*;

/// One row's Fisher information in the first class's frame is
/// `w p_a (1[a = b] − p_b) x̃x̃'` for the classes after the first, down to one
/// coefficient a class (an intercept alone, or one feature through the
/// origin).
#[test]
fn a_rows_information_in_the_first_classs_frame_is_its_definition() {
    for kt in 1..=3_usize {
        for nc in 2..=4_usize {
            let xt: Vec<f64> = (0..kt).map(|i| 1.0 + 0.5 * i as f64).collect();
            let raw: Vec<f64> = (0..nc).map(|c| 1.0 + c as f64).collect();
            let total: f64 = raw.iter().sum();
            let p: Vec<f64> = raw.iter().map(|v| v / total).collect();
            let m = (nc - 1) * kt;
            let mut info = vec![0.0; packed(m)];
            add_full_info(&p, &xt, 2.0, &mut info);
            for i in 0..m {
                for j in 0..=i {
                    let (a, b) = (i / kt + 1, j / kt + 1);
                    let d = f64::from(u8::from(a == b));
                    let want = 2.0 * p[a] * (d - p[b]) * xt[i % kt] * xt[j % kt];
                    assert!(
                        (info[at(i, j)] - want).abs() < 1e-15,
                        "kt {kt} nc {nc} ({i}, {j}): {} {want}",
                        info[at(i, j)]
                    );
                }
            }
        }
    }
}

/// The factor refuses a pivot that is not above the floor share (`1e-12`) of
/// its own diagonal: a matrix with no factor, one too near singular for its
/// digits, and a coordinate of no curvature at all.
#[test]
fn a_pivot_under_the_floor_of_its_diagonal_is_refused() {
    let mut l = Vec::new();
    // `[[1, b], [b, 1]]`, packed: the second pivot is `1 − b²`.
    let near = |share: f64| [1.0, (1.0 - share).sqrt(), 1.0];
    assert!(factor(&near(1e-11), 2, &mut l));
    assert!(!factor(&near(1e-13), 2, &mut l), "under the floor");
    assert!(!factor(&[1.0, 2.0, 1.0], 2, &mut l), "indefinite");
    assert!(!factor(&[1.0, 0.0, 0.0], 2, &mut l), "a zero diagonal");
}

/// The prior's blocks for the batch fit's preconditioner: each class's
/// `weight q_c (1 − q_c) x̄̃x̄̃' / s_cut` and the ridge on each slope's
/// diagonal, `q` the mean row's probabilities.
#[test]
fn the_priors_blocks_are_their_definition() {
    let kt = 3;
    let params = [0.4, -0.3, 0.2, -0.1, 0.5, 0.6, 0.0, 0.2, -0.7];
    let (mean, off, ridge) = ([0.8, -1.5], [0.2, -0.4, 0.1], [0.3, 0.7]);
    let prior = Prior {
        weight: 5.0,
        kappa: &[0.0, 0.0, 0.0],
        age: 1.0,
        mean: &mean,
        off: &off,
        ridge: &ridge,
    };
    let xt = [1.0, mean[0], mean[1]];
    let e: Vec<f64> = (0..3)
        .map(|c| {
            let z: f64 = (0..kt).map(|i| params[c * kt + i] * xt[i]).sum();
            (z + off[c]).exp()
        })
        .collect();
    let total: f64 = e.iter().sum();
    let mut blocks = vec![0.5; 3 * packed(kt)];
    prior.info_into(
        true,
        &params,
        kt,
        0.75,
        &mut Scratch::default(),
        &mut blocks,
    );
    for c in 0..3 {
        let q = e[c] / total;
        for i in 0..kt {
            for j in 0..=i {
                let mut want = 0.5 + 5.0 * q * (1.0 - q) * xt[i] * xt[j] / 0.75;
                if i == j && i > 0 {
                    want += ridge[i - 1];
                }
                let got = blocks[c * packed(kt) + at(i, j)];
                assert!(
                    (got - want).abs() < 1e-14,
                    "class {c} ({i}, {j}): {got} {want}"
                );
            }
        }
    }
}
