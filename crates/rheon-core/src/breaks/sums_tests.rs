//! The breaks' sums ([`super`]) against their definitions at the edges: what
//! they are shaped by, how they age, what each read withholds, and the two
//! fits' sandwiches at unequal weights.

use super::*;

/// A row kept for the twin's sums: its features and its three weights.
type Kept = (Vec<f64>, f64, f64, f64);

fn normal(g: &mut crate::SplitMix64) -> f64 {
    let u = 1.0 - g.uniform();
    let v = g.uniform();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A state saved before a horizon on the clock was read takes a fresh clock
/// set's empty ring: the clock is read from then on, the factor restarts and
/// every other sum goes on.
#[test]
fn a_state_without_a_clock_ring_adopts_a_fresh_ones() {
    let mut b = Breaks::with_lags(3);
    let mut g = crate::SplitMix64::new(3);
    for _ in 0..30 {
        b.update(normal(&mut g), 0.9, 1.0, None);
    }
    let before = b.clone();
    assert!(b.clock().is_none() && b.clock_mut().is_none());
    let fresh = Breaks::with_clock(2.0, None, u64::MAX);
    b.adopt_clock(&fresh);
    assert_eq!(b.clock(), fresh.clock());
    assert_eq!(b.clock_mut().map(|c| c.clone()), fresh.clock().cloned());
    assert_eq!(b.clock().cloned(), fresh.clock().cloned());
    assert!(b.has_shape_clock(2.0, None), "{b:?}");
    assert_eq!(
        (b.s1, b.s2, b.z1, b.z2, b.z4, b.w4),
        (
            before.s1, before.s2, before.z1, before.z2, before.z4, before.w4
        )
    );
    assert!(b.fw.iter().all(|v| *v == 0.0) && b.long_run().is_none());
}

/// A window is read inverted only where lags or a clock are read: with a
/// horizon of no lag there is none.
#[test]
fn no_lags_and_no_clock_keep_no_window() {
    let flat = crate::HacKernel::Truncated;
    assert!(Breaks::with_lags(0).with_window(flat).window().is_none());
    assert!(Breaks::with_lags(2).with_window(flat).window().is_some());
}

/// Every sum of a state that is read and folded is finite and not negative:
/// the slow kurtosis's `Σ ω_s z²` among them.
#[test]
fn a_slow_square_sum_that_is_negative_or_infinite_is_no_state() {
    let mut b = Breaks::new();
    let mut g = crate::SplitMix64::new(4);
    for _ in 0..30 {
        b.update(normal(&mut g), 0.9, 1.0, None);
    }
    assert!(b.has_shape(0));
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        let mut c = b.clone();
        c.z2s = Some(bad);
        assert!(!c.has_shape(0), "{bad}");
    }
}

/// On a quantile fit under lags the studentized residuals' weighted sum
/// `Σ ω z` is kept beside the indicators', ageing with the other first-order
/// sums.
#[test]
fn the_studentized_sum_ages_with_the_weights() {
    let mut b = Breaks::with_lags(2).with_indicator(true);
    let mut g = crate::SplitMix64::new(9);
    let mut rows: Vec<(f64, f64)> = Vec::new();
    let (lam, mut t) = (0.875, 0);
    for i in 0..40 {
        let v = normal(&mut g) + 0.2;
        let w = if i % 3 == 0 { 2.0 } else { 0.5 };
        let z = b.studentized(v);
        b.update(v, lam, w, Some(1.0));
        rows.iter_mut().for_each(|r| r.0 *= lam);
        if let Some(z) = z {
            rows.push((w, z));
            t += 1;
        }
    }
    assert!(t > 30);
    let want: f64 = rows.iter().map(|r| r.0 * r.1).sum();
    let got = b.zz.unwrap();
    assert!(
        (got - want).abs() < 1e-12 * (1.0 + want.abs()),
        "{got} against {want}"
    );
    b.age(0.5);
    assert_eq!(b.zz.unwrap().to_bits(), (got * 0.5).to_bits());
}

/// A studentized residual needs a spread that holds rows: a weight sum and a
/// weight-square sum above 0.
#[test]
fn a_spread_that_holds_no_row_studentizes_nothing() {
    let held = Breaks {
        v1: 1.0,
        v2: 1.0,
        vq: 1.0,
        ..Breaks::default()
    };
    assert!(held.studentized(1.0).is_some());
    // No weight: no row's.
    let none = Breaks {
        v1: 0.0,
        ..held.clone()
    };
    assert!(none.has_shape(0));
    assert_eq!(none.studentized(1.0), None);
    // No squared weight: the Kish size is not a number of rows.
    let no_squares = Breaks { v2: 0.0, ..held };
    assert!(no_squares.has_shape(0));
    assert_eq!(no_squares.studentized(1.0), None);
}

/// A row whose weighted square the sum cannot hold is scored nothing and
/// only ages: the spread's sum stays finite.
#[test]
fn a_row_the_spreads_sum_cannot_hold_only_ages_it() {
    let folded = |rows: &[(f64, f64)]| {
        let mut b = Breaks::new();
        for &(v, w) in rows {
            b.update(v, 1.0, w, None);
        }
        assert!(b.vq.is_finite(), "{b:?}");
        (b.v1, b.vq)
    };
    // The second square would pass the doubles.
    let got = folded(&[(1e154, 1.0), (1e154, 1.0)]);
    assert_eq!(got, (1.0, 1e154_f64 * 1e154));
    // A large weight on a large residual passes them too.
    assert_eq!(folded(&[(1e150, 1e10)]), (0.0, 0.0));
    // Two squares whose product would pass them, each held, are both folded.
    assert_eq!(folded(&[(1e100, 1.0), (1e100, 1.0)]).0, 2.0);
}

/// The CUSUM reads through the long-run factor's `t` only over a null share
/// above 0.
#[test]
fn no_cusum_reads_over_a_null_share_of_zero() {
    let mut b = Breaks::with_lags(2);
    let mut g = crate::SplitMix64::new(17);
    for _ in 0..60 {
        b.update(normal(&mut g) + 0.3, 0.97, 1.0, None);
    }
    assert!(b.cusum(1.0).is_some());
    assert_eq!(b.cusum(0.0), None);
    assert_eq!(b.cusum(-1.0), None);
}

/// The CUSUM of squares' denominator `r f (β* − 1)` must be a finite number.
#[test]
fn a_null_share_past_the_doubles_reads_no_cusum_of_squares() {
    let base = Breaks {
        s1: 1.0,
        s2: 1.0,
        z2: 2.0,
        z4: 3.0,
        w4: 1.0,
        ..Breaks::default()
    };
    assert_eq!(base.fourth_excess(), 8.0);
    assert!(base.cusum_sq(1.0).is_some());
    assert_eq!(base.cusum_sq(f64::MAX), None);
}

/// Each fit's sandwich keeps `Σ` of the rows' decayed `ω_a ω_b z zᵀ`, `z =
/// (1, x − c)` at the first row's `x`: the fast one at its own weights and
/// decay, the slow one at its, and their cross term at one of each.
#[test]
fn the_sandwiches_keep_each_fits_weights_at_an_older_rows_discount() {
    let k = 2;
    let d = k + 1;
    let mut twin = TwinFit::new(k);
    let mut rows: Vec<(Vec<f64>, f64, f64, f64)> = Vec::new();
    let mut g = crate::SplitMix64::new(31);
    let mut origin = Vec::new();
    for i in 0..20 {
        let x: Vec<f64> = (0..k).map(|_| 3.0 + normal(&mut g)).collect();
        if origin.is_empty() {
            origin.clone_from(&x);
        }
        let lam: f64 = if i % 4 == 0 { 0.5 } else { 0.875 };
        let w = 0.25 + g.uniform();
        // Every third row is older than the newest, at its own discounts.
        let w_slow = if i % 3 == 2 { w * 1.5 } else { w };
        twin.update_aged(&x, normal(&mut g), lam, (w, w_slow));
        let slow = slow_factor(lam);
        for r in &mut rows {
            r.1 *= lam * lam;
            r.2 *= slow * slow;
            r.3 *= lam * slow;
        }
        let mut z = vec![1.0];
        z.extend(x.iter().zip(&origin).map(|(v, c)| v - c));
        rows.push((z, w * w, w_slow * w_slow, w * w_slow));
    }
    for i in 0..d {
        for j in 0..d {
            let sum = |pick: fn(&Kept) -> f64| -> f64 {
                rows.iter().map(|r| pick(r) * r.0[i] * r.0[j]).sum()
            };
            for (name, got, want) in [
                ("fast", twin.hff[i * d + j], sum(|r| r.1)),
                ("slow", twin.hss[i * d + j], sum(|r| r.2)),
                ("cross", twin.hfs[i * d + j], sum(|r| r.3)),
            ] {
                assert!(
                    (got - want).abs() < 1e-13 * want.abs().max(1.0),
                    "{name} {i} {j}: {got} against {want}"
                );
            }
        }
    }
}

/// A row's largest product `ω² z z` must be a double: it is tested on the
/// distance from the first row's `x`, the origin of `z`, not on `x` itself.
#[test]
fn a_rows_products_are_bounded_from_the_origin_of_z() {
    let rows = |xs: [f64; 2], w: f64| {
        let mut twin = TwinFit::new(1);
        for x in xs {
            twin.update_aged(&[x], 0.0, 1.0, (w, w));
        }
        twin.fast.n_eff()
    };
    // Far from 0 but at the origin: z = 0 and the products stay.
    assert_eq!(rows([1e100, 1e100], 1e80), 2e80);
    // An origin of 0 and a row away from it.
    assert_eq!(rows([0.0, 2.0], 1.0), 2.0);
}

/// A thread keeps the Wald read's buffers for orders under [`KEPT_ORDER`],
/// and frees them for larger ones.
#[test]
fn the_wald_reads_buffers_are_kept_for_small_orders_only() {
    let kept = |k: usize| {
        let mut twin = TwinFit::new(k);
        let mut g = crate::SplitMix64::new(77);
        for _ in 0..3 * (k + 1) {
            let x: Vec<f64> = (0..k).map(|_| normal(&mut g)).collect();
            twin.update(&x, normal(&mut g), 0.999, 1.0);
        }
        let idx: Vec<usize> = (0..k).collect();
        twin.wald(&idx, false, 1.0);
        lend_wald(|sc| !sc.row.is_empty())
    };
    assert!(kept(2));
    assert!(!kept(KEPT_ORDER));
}
