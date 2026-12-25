//! When a prior is re-sized, and which sizes a state writes.

use super::*;

/// A prior is re-sized where `√δ · t · |m − sized| / m` is above
/// `RESIZE_SHARE · √rows`, and not on the line: both sides of it, the weight
/// above and below the size the prior is held at.
#[test]
fn a_prior_is_resized_past_its_share_of_the_noise() {
    // √9 · 0.25 · |4 − 1| / 4 = 0.5625, which 1e-3 · √rows reaches at
    // 316,406.25 rows.
    assert!(resize_due(9.0, 0.25, 4.0, 1.0, 316_000.0));
    assert!(!resize_due(9.0, 0.25, 4.0, 1.0, 317_000.0));
    // √4 · 1 · |1 − 4| / 1 = 6, reached at 36,000,000 rows.
    assert!(resize_due(4.0, 1.0, 1.0, 4.0, 35_900_000.0));
    assert!(!resize_due(4.0, 1.0, 1.0, 4.0, 36_100_000.0));
    // 1 on each side, to the bit.
    assert!(!resize_due(1.0, 1.0, 1.0, 2.0, 1e6));
}

/// A state writes no sizes while every one is 1.
#[test]
fn sizes_are_unit_only_while_every_one_is_one() {
    assert!(unit(&[]));
    assert!(unit(&[1.0, 1.0]));
    assert!(!unit(&[1.0, 2.0]));
    assert!(!unit(&[0.5]));
}

/// A target whose size was never kept reads 1; setting 1 keeps none, setting
/// anything else sizes the list to the targets and leaves the others at 1.
#[test]
fn sizes_are_kept_only_once_one_leaves_1() {
    assert_eq!(of(&[], 2), 1.0);
    assert_eq!(of(&[2.0, 3.0], 1), 3.0);
    let mut v = Vec::new();
    set(&mut v, 3, 1, 1.0);
    assert!(v.is_empty());
    set(&mut v, 3, 1, 2.0);
    assert_eq!(v, [1.0, 2.0, 1.0]);
    set(&mut v, 3, 0, 5.0);
    set(&mut v, 3, 1, 1.0);
    assert_eq!(v, [5.0, 1.0, 1.0]);
}

/// A saved list of sizes is none, or one finite size above 0 a target.
#[test]
fn only_sizes_a_stream_writes_fit() {
    assert!(fits(&[], 2));
    assert!(fits(&[1.0, 2.0], 2));
    assert!(!fits(&[1.0, 2.0], 3));
    assert!(!fits(&[1.0], 2));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(!fits(&[1.0, bad], 2), "{bad}");
    }
}

/// `got` within `ulps` doubles of `want`.
fn near(got: f64, want: f64, ulps: u64) -> bool {
    got.to_bits().abs_diff(want.to_bits()) <= ulps
}

/// Rows of weight 1, a gap that decays them below the rounding of 1, then
/// rows of weight about `1e-20`: the mean goes to the new rows' scale at the
/// first of them and is the decayed mean at every later one, a row learned
/// late included. The reference is the mean's definition, its two sums of
/// positive terms.
#[test]
fn the_mean_follows_the_weights_to_a_smaller_scale() {
    let lam: f64 = 0.99;
    let (mut u, mut w_sum) = (1.0, 0.0);
    for _ in 0..1000 {
        u = after(u, lam * w_sum, 1.0);
        w_sum = lam * w_sum + 1.0;
    }
    // Ninety half-lives.
    let (mut num, mut den) = (w_sum, w_sum);
    for s in [&mut w_sum, &mut num, &mut den] {
        *s *= 2f64.powi(-90);
    }
    for i in 0..300 {
        let w = 1e-20 * f64::from(1 + i % 3);
        (num, den) = (lam * num + w, lam * den + 1.0);
        u = after(u, lam * w_sum, w);
        w_sum = lam * w_sum + w;
        assert!(near(u, num / den, 40), "row {i}: {u} {}", num / den);
    }
    // The same gap, and the first row after it learned late.
    let held = 100.0 * 2f64.powi(-90);
    let u = after_late(1.0, held, 0.5 * 1e-20, 0.5);
    let want = (held + 0.5e-20) / (held + 0.5);
    assert!(near(u, want, 2), "{u} {want}");
}

/// One step at weights across the range a weight may take, `1e-100` to
/// `1e100`, against the step `(λW + w) / (λW/m + 1)` in exact rationals of
/// the same doubles (Python's `fractions`), rounded once.
#[test]
fn a_step_is_the_exact_mean_at_every_scale() {
    for (m, held, w, want) in [
        (1.0, 1e-20, 1e-20, 2e-20),
        (1.0, 1e-10, 3e-11, 1.29999999987e-10),
        (1.0, 1e-300, 1e-100, 1e-100),
        (3.0, 0.75, 1e-100, 0.6),
        (1e100, 1e-100, 1e-100, 2e-100),
        (1e100, 2.5, 1e-100, 2.5),
        (1e100, 3e99, 1e-100, 2.307692307692308e99),
        (1e-100, 1e-100, 1e100, 5e99),
        (1e-100, 7e-99, 3e-100, 1.0281690140845071e-100),
    ] {
        let u = after(m, held, w);
        assert!(near(u, want, 2), "{m} {held} {w}: {u} {want}");
    }
    for (m, held, w, age, want) in [
        (1.0, 1e-20, 1e-20 * 0.5, 0.5, 2.9999999999999997e-20),
        (1.0, 1e-10, 3e-11 * 0.001, 0.001, 1.0002998999700101e-7),
        (3.0, 0.75, 1e-100 * 0.5, 0.5, 1.0),
        (1e100, 1e-100, 1e-100 * 1e-5, 1e-5, 1.00001e-95),
        (1e100, 2.5, 1e-100 * 0.25, 0.25, 10.0),
        (1e-100, 7e-99, 1e100 * 0.75, 0.75, 1.060070671378092e98),
    ] {
        let u = after_late(m, held, w, age);
        assert!(near(u, want, 3), "{m} {held} {w} {age}: {u} {want}");
    }
}

/// The step is taken from `m` down to half of it, and past that the mean is
/// read as the quotient of its sums: on rows where the two forms part in the
/// last bit, on either side of the half and on it, each is the exact mean
/// rounded once (Python's `fractions`).
#[test]
fn the_form_changes_where_the_mean_halves() {
    for (held, w, want) in [
        (0.759, 0.121, 0.5002842524161455),
        (0.576, 0.212, 0.5),
        (0.397, 0.301, 0.49964209019327127),
    ] {
        // Every weight times 4 is the mean times 4, the half with it.
        for by in [1.0, 4.0] {
            let u = after(by, by * held, by * w);
            assert_eq!(u.to_bits(), f64::to_bits(by * want), "{held} by {by}");
        }
    }
    for (held, w, want) in [
        (0.307, 0.222, 0.5004730368968779),
        (0.572, 0.089, 0.5),
        (0.649, 0.05, 0.49964260185847037),
    ] {
        for by in [1.0, 4.0] {
            let u = after_late(by, by * held, by * w, 0.75);
            assert_eq!(u.to_bits(), f64::to_bits(by * want), "late, {held} by {by}");
        }
    }
}
