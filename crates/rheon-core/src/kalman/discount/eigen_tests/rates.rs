//! The step under unequal half-lives against its definition in mpmath
//! ([`REFERENCE`]), and against what holds of it without one.

use super::reference::REFERENCE;
use super::*;

/// One step from its definition: `upper` and `want` are the covariance's upper
/// triangle before and after the gap.
pub(super) struct Reference {
    pub what: &'static str,
    pub half: &'static [f64],
    pub phi: &'static [f64],
    pub upper: &'static [f64],
    pub gap: f64,
    pub cap: f64,
    pub want: &'static [f64],
}

fn full(upper: &[f64], k: usize) -> Matrix {
    let mut p = zeros(k, k);
    let mut at = upper.iter();
    for i in 0..k {
        for j in i..k {
            p[i][j] = *at.next().unwrap();
            p[j][i] = p[i][j];
        }
    }
    p
}

/// Where the upper triangle holds entry `[i][i]`.
fn at(i: usize, k: usize) -> usize {
    i * (2 * k - i + 1) / 2
}

/// The largest `|got − want|` as a share of `sqrt(want_ii want_jj)`: a slow
/// slot's variance is held as tightly as a fast one's.
fn off(got: &Matrix, want: &Matrix) -> f64 {
    let k = got.len();
    let mut worst = 0.0f64;
    for i in 0..k {
        for j in 0..k {
            let by = want[i][i].sqrt() * want[j][j].sqrt();
            let e = (got[i][j] - want[i][j]).abs() / by;
            assert!(!e.is_nan(), "[{i}][{j}] {got:?}");
            worst = worst.max(e);
        }
    }
    worst
}

fn both(case: &Case) -> [(&'static str, Matrix); 2] {
    [
        ("covariance", run::<false>(case, None).1),
        ("square root", run::<true>(case, None).1),
    ]
}

/// Every gap of a night, a weekend and past them, in both forms, with slots
/// that never forget and without. The bound is a few roundings, times the
/// condition of the covariance as a correlation matrix, which is 1e6 at the
/// one near-collinear pair and under 10 elsewhere, and past them the rounding
/// of `e = d / 2h` where a slot under the cap forgets by `2^e`.
#[test]
fn a_step_under_unequal_half_lives_is_its_definition() {
    for r in REFERENCE {
        let k = r.half.len();
        let mut case = plain(r.half.to_vec(), full(r.upper, k), r.gap, r.cap);
        case.phi = r.phi.to_vec();
        let collinear = r.what.starts_with("features correlated");
        let doublings = (0..k)
            .filter(|&i| r.want[at(i, k)] < r.cap && r.half[i].is_finite())
            .map(|i| r.gap / (2.0 * r.half[i]))
            .fold(0.0, f64::max);
        let bound = if collinear { 5e-11 } else { 2e-15 } + f64::EPSILON * doublings;
        for (form, got) in both(&case) {
            let e = off(&got, &full(r.want, k));
            assert!(e <= bound, "{} at {} ({form}): {e:e}", r.what, r.gap);
        }
    }
}

/// The slots' order is a matter of naming: with the slots taken in another
/// order the step is the same one, reordered.
#[test]
fn the_order_of_the_slots_does_not_matter() {
    for r in REFERENCE {
        let k = r.half.len();
        let p = full(r.upper, k);
        let order: Vec<usize> = (0..k).map(|i| (i + 1) % k).rev().collect();
        let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let swap = |m: &Matrix| -> Matrix { order.iter().map(|&i| pick(&m[i])).collect() };
        let mut case = plain(r.half.to_vec(), p.clone(), r.gap, r.cap);
        case.phi = r.phi.to_vec();
        let mut other = plain(pick(r.half), swap(&p), r.gap, r.cap);
        other.phi = pick(r.phi);
        let bound = if r.what.starts_with("features correlated") {
            8e-11
        } else {
            8e-15
        };
        for ((form, a), (_, b)) in both(&case).iter().zip(both(&other)) {
            let e = off(&b, &swap(a));
            assert!(e <= bound, "{} at {} ({form}): {e:e}", r.what, r.gap);
        }
    }
}

/// The two forms hold one covariance: over random ones of up to 8 slots,
/// variances four decades apart and gaps to 3,000 of the fastest half-life
/// they agree, whatever slots never forget.
#[test]
fn the_two_forms_make_the_same_step() {
    let mut rng = Rng(23);
    for round in 0..300 {
        let k = 2 + round % 7;
        // `U Uᵀ + I` of a random `U`: a matrix well away from singular.
        let u: Matrix = (0..k)
            .map(|_| (0..k).map(|_| rng.range(-0.7, 0.7)).collect())
            .collect();
        let mut p = mul(&u, &tr(&u));
        let sd: Vec<f64> = (0..k).map(|_| 10f64.powf(rng.range(-3.0, 0.3))).collect();
        for i in 0..k {
            p[i][i] += 1.0;
        }
        for i in 0..k {
            for j in 0..k {
                p[i][j] *= sd[i] * sd[j];
            }
        }
        let mut half: Vec<f64> = (0..k).map(|_| 10f64.powf(rng.range(0.0, 2.5))).collect();
        if round % 3 == 0 && k > 3 {
            half[k - 1] = half[0];
        }
        if round % 4 == 1 && k > 2 {
            half[1] = f64::INFINITY;
        }
        let fast = half.iter().copied().fold(f64::INFINITY, f64::min);
        let gap = fast * 10f64.powf(rng.range(-0.5, 3.5));
        let mut case = plain(half, p, gap, 2.0);
        case.phi = (0..k).map(|_| rng.range(0.3, 1.0)).collect();
        let [(_, a), (_, b)] = both(&case);
        let e = off(&b, &a);
        assert!(e <= 2e-14, "round {round} k {k}: {e:e}");
    }
}

/// Where the fast slot has forgotten `2^1500` times more than the slow one,
/// the slow one's variance is its variance given the fast one, `P_22 −
/// P_12²/P_11`, times its own `f² = 4`, to the bit: no trace of the fast
/// slot's factor is left in it, and the two are uncorrelated.
#[test]
fn a_slot_past_every_exponent_leaves_the_others_their_variance_given_it() {
    let p = vec![vec![4.0, 2.0], vec![2.0, 5.0]];
    let case = plain(vec![1.0, 1500.0], p, 3000.0, 1024.0);
    let want = [1024.0, 0.0, 0.0, 16.0];
    let (_, got) = run::<false>(&case, None);
    assert_eq!(got.concat(), want);
    let (_, got) = run::<true>(&case, None);
    for (g, w) in got.concat().iter().zip(want) {
        assert!((g - w).abs() <= 1e-15 * w, "{g} {w}");
    }
}

/// Past the gap at which every slot has filled, the covariance is `cap I` to
/// the bit, whatever the gap.
#[test]
fn a_gap_that_fills_every_slot_leaves_the_prior() {
    for gap in [60_000.0, 1e6, 1e9, 1e15, 1e300] {
        let p = full(&[0.0031, -0.0025, -0.002, 0.0085, -0.0005, 0.0084], 3);
        let case = plain(vec![900.0, 130.0, 100.0], p, gap, 4.0);
        for (form, got) in both(&case) {
            assert_eq!(flat(&got), flat(&diagonal(&[4.0; 3])), "{form} at {gap}");
        }
    }
}

/// The dense form scales a covariance whole only while the product of two
/// factors is a number: past it, a covariance of exact zeros between the slots
/// is still taken to the cap, not to infinity.
#[test]
fn uncorrelated_slots_fill_to_the_cap_where_the_factors_product_overflows() {
    for half in [[1.0, 1.1], [1.0, 1.9]] {
        let case = plain(half.to_vec(), diagonal(&[1.0, 1.0]), 1200.0, 4.0);
        for (form, got) in both(&case) {
            assert_eq!(flat(&got), flat(&diagonal(&[4.0, 4.0])), "{form} {half:?}");
        }
    }
}

/// On each side of the cap: a slot that comes to it from below keeps its own
/// variance, one a hair past is cut to it, and the other slot is untouched by
/// which.
#[test]
fn a_slot_on_either_side_of_the_cap() {
    // `f² = 4` and `2`; the first slot reaches 4 times its variance.
    for (var, want) in [
        (1.0 - 1e-9, 4.0 * (1.0 - 1e-9)),
        (1.0 - 1e-13, 4.0 * (1.0 - 1e-13)),
        (1.0 + 1e-13, 4.0),
        (1.0 + 1e-9, 4.0),
    ] {
        let case = plain(vec![3.0, 6.0], diagonal(&[var, 0.25]), 6.0, 4.0);
        for (form, got) in both(&case) {
            assert!(
                (got[0][0] - want).abs() <= 2e-15 * want,
                "{form} {var}: {got:?}"
            );
            assert!((got[1][1] - 0.5).abs() <= 1e-15, "{form} {var}: {got:?}");
        }
    }
}
