//! The sandwich's clock part, coverage sums, many-meat solves and Wald test
//! (the survivors of a mutation sweep, 2026-12-24).

use super::*;
use crate::{HacKernel, LagKernel};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// A sandwich on the clock keeps its lag part, and a set saved without one
/// takes a fresh, empty one.
#[test]
fn a_sandwich_keeps_its_clock_part_and_adopts_one() {
    let lags = || crate::ClockLags::Buckets(crate::ClockBuckets::new(4.0, None, 3, 8));
    let fresh = Sandwich::new(2, true, 0).with_clock(lags());
    assert!(fresh.clock().is_some());
    let mut old = Sandwich::new(2, true, 0);
    assert!(old.clock().is_none());
    old.adopt_clock(&fresh);
    assert!(old.clock().is_some());
    assert!(old.clock_fits(&fresh));
}

/// The coverage sums' `Σω` is the decayed sum of the rows' weights, through
/// the origin, where the bread's first entry is not that sum; a step of the
/// clock alone decays it.
#[test]
fn the_weight_sum_is_the_decayed_sum_of_the_weights() {
    let mut s = Sandwich::new(2, false, 0).with_cover().with_weight_sum();
    let mut st = 3u64;
    let mut want = 0.0;
    for _ in 0..40 {
        let x = [1.0 + lcg(&mut st), lcg(&mut st)];
        let (e, lam, w) = (lcg(&mut st), 0.9, 1.0 + lcg(&mut st));
        // A row before the fit is ready folds into the bread alone.
        s.update_scored_ready(&x, e, w, lam, w, f64::NAN, false);
        want = want * lam + w;
    }
    let got = s.weight_sum(false).expect("a weight sum");
    assert!((got - want).abs() < 1e-12 * want, "{got} {want}");
    s.age(0.5);
    let got = s.weight_sum(false).unwrap();
    assert!((got - 0.5 * want).abs() < 1e-12 * want, "{got}");
}

const H: usize = 3;

/// A sandwich of `k` features with a truncated horizon window, or with
/// Bartlett's alone, fed 300 rows.
fn fed(k: usize, intercept: bool, window: bool) -> Sandwich {
    let mut s = Sandwich::new(k, intercept, 2 * H);
    if window {
        s = s.with_kernel(LagKernel {
            kernel: HacKernel::Truncated,
            horizon: H,
        });
    }
    let mut st = 11u64;
    for _ in 0..300 {
        let x: Vec<f64> = (0..k).map(|i| lcg(&mut st) + 0.1 * i as f64).collect();
        let e = lcg(&mut st) + 0.3 * x[0];
        s.update(&x, e, 1.0, 1.0);
    }
    s
}

fn bits(v: &Option<Vec<f64>>) -> Vec<u64> {
    v.as_ref()
        .expect("a read")
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Past the order the batched solve matches each meat alone (16), the three
/// meats of a windowed read are solved one at a time, each to the bit what
/// its own call returns; at and under it they are solved together.
#[test]
fn a_large_windowed_read_solves_each_meat_alone() {
    let count = || SOLVED_ALONE.with(std::cell::Cell::get);
    for (k, alone) in [(5usize, 0), (16, 0), (17, 6), (20, 6)] {
        let s = fed(k, false, true);
        let idx: Vec<usize> = (0..k).collect();
        let before = count();
        let (plain, hac) = s.standard_errors_both(&idx, true, None);
        assert_eq!(count() - before, alone, "{k} features");
        assert_eq!(bits(&plain), bits(&s.standard_errors(&idx, false)), "{k}");
        assert_eq!(bits(&hac), bits(&s.standard_errors(&idx, true)), "{k}");
    }
}

/// `d' (V_pick)⁻¹ d` by faer's LU.
fn quad(v: &[f64], p: usize, pick: &[usize], d: &[f64]) -> f64 {
    let sub: Vec<f64> = pick
        .iter()
        .flat_map(|&i| pick.iter().map(move |&j| v[i * p + j]))
        .collect();
    let x = crate::oracle::solve(&sub, d);
    x.iter().zip(d).map(|(a, b)| a * b).sum()
}

/// A windowed Wald test is the smaller of the window's and Bartlett's
/// statistics, `d' V⁻¹ d` over the picked coefficients, with and without an
/// intercept, past the small form's order of 8, over all of the coefficients
/// or some of them, the intercept among them or not.
#[test]
fn a_windowed_wald_test_is_its_quadratic_form() {
    for intercept in [false, true] {
        let k = 9;
        let p = k + usize::from(intercept);
        let windowed = fed(k, intercept, true);
        let plain = fed(k, intercept, false);
        let idx: Vec<usize> = (0..k).collect();
        let vw = windowed.covariance(&idx, true).expect("the window's");
        let vb = plain.covariance(&idx, true).expect("Bartlett's");
        let every: Vec<usize> = (0..p).collect();
        for pick in [vec![0, 3], vec![2, 5], vec![0], every] {
            let d: Vec<f64> = (0..pick.len()).map(|i| 0.1 + 0.05 * i as f64).collect();
            let want = quad(&vw, p, &pick, &d).min(quad(&vb, p, &pick, &d));
            let got = windowed.wald(&idx, true, &pick, &d).expect("a statistic");
            assert!(
                (got - want).abs() < 1e-8 * want.abs(),
                "intercept {intercept}, {pick:?}: {got} {want}"
            );
        }
    }
}
