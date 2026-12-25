//! [`HalfSpaces::project`]: when its sweeps are taken and when the set is
//! solved exactly (the survivors of a mutation sweep, batch DP). The values
//! are `crate::oracle::project_qp`'s, which tries every active set with a
//! solve that shares no arithmetic with the sweeps or with
//! [`HalfSpaces::project_exact`].

use super::*;
use crate::oracle;

fn half_spaces(a: &[&[f64]], b: &[f64]) -> HalfSpaces {
    HalfSpaces {
        a: a.concat(),
        b: b.to_vec(),
        n: a[0].len(),
    }
}

/// `set.project(x)`, and whether its sweeps' end was solved again.
fn projected(set: &HalfSpaces, x: &[f64]) -> (Vec<f64>, bool) {
    PROJECTED.with(|c| c.set((0, 0)));
    let y = set.project(x);
    let (all, again) = PROJECTED.with(std::cell::Cell::get);
    assert_eq!(all, 1, "{x:?}");
    (y, again == 1)
}

/// The minimizer faer's solves find, in the Euclidean metric.
fn nearest(set: &HalfSpaces, x: &[f64]) -> Vec<f64> {
    let n = set.n;
    let eye: Vec<f64> = (0..n * n)
        .map(|e| f64::from(u8::from(e / n == e % n)))
        .collect();
    oracle::project_qp(&eye, x, &set.a, &set.b, 1e-12).unwrap()
}

/// A wedge of angle `10⁻³` with its apex at `(3, 2)`: 2,000 sweeps move a
/// point by the apex only a small part of the way, so the set is solved
/// exactly, in the Euclidean metric.
#[test]
fn sweeps_that_end_short_of_a_thin_wedges_apex_are_solved_exactly() {
    let th = 1e-3;
    let s = half_spaces(&[&[0.0, 1.0], &[th, -1.0]], &[2.0, 3.0 * th - 2.0]);
    for x in [[2.0, 2.5], [0.0, 4.0]] {
        let (y, again) = projected(&s, &x);
        assert!(again, "{x:?}");
        for (got, want) in y.iter().zip(nearest(&s, &x)) {
            assert!((got - want).abs() < 1e-9, "{x:?}: {y:?}");
        }
    }
}

/// Sets where the sweeps' stop turns on the size [`HalfSpaces::complementary`]
/// holds a slack or an increment to, each found by a random search: which
/// ends are taken as the nearest point, and which are solved again. Either
/// way the point is the nearest one.
#[test]
fn the_sweeps_end_is_judged_on_each_constraints_own_size() {
    // each row: the set, the point, solved again
    #[rustfmt::skip]
    let cases: &[(HalfSpaces, &[f64], bool)] = &[
        // increments past 10⁻¹² of the largest
        (half_spaces(&[&[-1.0, 0.710117264409204, -0.0046925208162874234], &[0.0, -1.0, 0.0], &[-1.0, -0.5130906093466374, -2707.65847504889], &[0.0, 0.0, -1.0]], &[-0.4404065532936283, -0.18468695854029216, -1.163246224508881e-08, 0.0]), &[-3.681282840598827e-13, -2.9675926658714537e-13, 3.233197784066918e-07], true),
        // a constraint's size where |a| and |y| differ
        (half_spaces(&[&[0.01922706670547956, -1.0, 0.0], &[-1.0, -1.0, -1.0], &[0.0, 1.0, 1.0], &[0.6944958326245201, 93.85746215027287, 1.0]], &[-0.07012504467812453, 0.0, 0.0, 0.0]), &[1.47264007742474e-08, -1.492086254290625e-08, 2.2858438632501245e-15], false),
        // coefficients far from 1
        (half_spaces(&[&[1.0, -0.2962581427256459, 1.0], &[0.769201762921542, 3805.408001408633, 0.0]], &[0.0, 0.9119128398073482]), &[-1410567.3367483828, 5.134966562558715, 8970799.459437437], false),
        // a constraint's size where |a| and |y| differ
        (half_spaces(&[&[-0.462971650488351, 0.0], &[-1.2875876229964101e-06, 0.0], &[-1.0, 1.0]], &[-4.389856356104207e-05, 0.0, 0.0]), &[64.98302404915398, 58850492.28977336], true),
        // increments past 10⁻¹² of the largest
        (half_spaces(&[&[0.8761383318638056, -4.240477215222731e-05], &[0.2652524163442673, 0.0]], &[0.0, 0.0]), &[-6.054906185106321e-07, -4.217137610187454e-07], true),
        // coefficients far from 1
        (half_spaces(&[&[0.0, -0.7093095069039601, -1.0], &[-1.0, 0.16288953652185523, 1.0], &[-1.0, 5846.450247096721, 5905.329587169049]], &[-376416.74978532235, 0.0, 0.0]), &[-224605917.07922098, 175460768.68867686, -294825531.54388136], false),
        // offsets of 0
        (half_spaces(&[&[0.0, 8215.39561905612], &[0.0008058868237695658, -59.08279433161146]], &[0.0, 0.0]), &[2.2873370735379997e-08, -2.6012839540993446e-08], false),
    ];
    for (i, (set, x, again)) in cases.iter().enumerate() {
        let (y, got) = projected(set, x);
        assert_eq!(got, *again, "case {i}: {y:?}");
        // held to the size of `x`, since a point of `10⁻⁷` within `10⁻⁶` of
        // the answer could be `x` itself
        let size = x.iter().fold(0.0f64, |t, v| t.max(v.abs()));
        for (p, want) in y.iter().zip(nearest(set, x)) {
            assert!(
                (p - want).abs() < 1e-5 * size,
                "case {i}: {y:?}, {:?}",
                nearest(set, x)
            );
        }
    }
}
