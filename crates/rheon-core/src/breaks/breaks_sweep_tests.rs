//! What the breaks' sums are shaped by, how they age, what a row adds to the
//! long-run factor and its ring, and what the CUSUM of squares withholds, each
//! at its edge.

use super::*;

fn normal(g: &mut crate::SplitMix64) -> f64 {
    let u = 1.0 - g.uniform();
    let v = g.uniform();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// `b` after `n` standard normal residuals at unit weight and no decay.
fn fed(mut b: Breaks, n: usize) -> Breaks {
    let mut g = crate::SplitMix64::new(11);
    for _ in 0..n {
        b.update(normal(&mut g), 1.0, 1.0, None);
    }
    b
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{a} against {b}");
}

/// A state reads a long-run factor where lags or a clock are read, and holds
/// one where its sums are there, one reference weight a group. Without a
/// horizon there is nothing to hold.
#[test]
fn a_factor_is_held_where_a_horizon_reads_one() {
    assert!(Breaks::new().has_factor());
    let lags = fed(Breaks::with_lags(2), 10);
    assert!(lags.has_factor());
    assert!(fed(Breaks::with_lags(2).with_indicator(true), 10).has_factor());
    let mut none = lags.clone();
    none.fw.clear();
    assert!(!none.has_factor(), "saved before the factor was kept");
    let mut short = lags;
    short.w_ref.clear();
    assert!(!short.has_factor(), "no reference weight");
}

/// Under lags a group's reference weight is finite and not negative, and a
/// group without one has folded nothing: all of its sums are 0, whatever the
/// other group holds.
#[test]
fn a_reference_weight_is_checked_against_its_groups_sums() {
    let empty = Breaks::with_lags(2);
    assert!(empty.has_shape(2));
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        let mut b = empty.clone();
        b.w_ref[0] = bad;
        assert!(!b.has_shape(2), "{bad}");
    }
    let mut b = empty.clone();
    b.fw[0] = 1.0;
    assert!(!b.has_shape(2), "sums without a reference weight");
    b.w_ref[0] = 1.0;
    assert!(b.has_shape(2));

    // A quantile fit's first row has no studentized residual: only the
    // indicators' group folds it.
    let mut q = Breaks::with_lags(2).with_indicator(true);
    q.update(0.7, 1.0, 1.0, Some(1.0));
    assert!(q.w_ref[0] > 0.0 && q.w_ref[1] == 0.0);
    assert!(q.fw[..factor::GROUP_SUMS].iter().any(|v| *v > 0.0));
    assert!(q.has_shape(2), "{q:?}");
    q.w_ref[0] = 0.0;
    assert!(!q.has_shape(2));
}

/// Without a horizon there is no factor: none of its sums, no ring and no
/// studentized sum.
#[test]
fn without_a_horizon_no_factor_sum_is_a_state() {
    let flat = fed(Breaks::new(), 10);
    assert!(flat.has_shape(0));
    let edits: [fn(&mut Breaks); 5] = [
        |b| b.fw.push(0.0),
        |b| b.fs.push(0.0),
        |b| b.w_ref.push(0.0),
        |b| b.fring.push_back(0.0),
        |b| b.zz = Some(0.0),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut b = flat.clone();
        edit(&mut b);
        assert!(!b.has_shape(0), "{i}");
    }
}

/// The inversion's sums of the rows' spacing are held on the clock under a
/// window, and only there, each finite and at least 0.
#[test]
fn spacing_sums_belong_to_a_window_on_the_clock() {
    let flat = crate::HacKernel::Truncated;
    let mut both = Breaks::with_clock(2.0, None, u64::MAX).with_window(flat);
    for i in 0..8 {
        both.hand_clock(0.5, None);
        both.update(f64::from(i % 3) - 0.8, 1.0, 1.0, None);
    }
    assert!(both.geo.is_some());
    assert!(both.has_shape_clock(2.0, None), "{both:?}");
    let mut zero = both.clone();
    zero.geo = Some([0.0; 3]);
    assert!(zero.has_shape_clock(2.0, None), "0 is a sum");
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        for at in 0..3 {
            let mut b = both.clone();
            b.geo.as_mut().unwrap()[at] = bad;
            assert!(!b.has_shape_clock(2.0, None), "{bad} at {at}");
        }
    }
    let mut no_window = Breaks::with_clock(2.0, None, u64::MAX);
    assert!(no_window.has_shape_clock(2.0, None));
    no_window.geo = Some([1.0; 3]);
    assert!(!no_window.has_shape_clock(2.0, None), "no window");
    let mut no_clock = Breaks::with_lags(2).with_window(flat);
    assert!(no_clock.has_shape(2));
    no_clock.geo = Some([1.0; 3]);
    assert!(!no_clock.has_shape(2), "no clock");
}

/// A step's decay scales the ring's weights and scores with every other sum.
#[test]
fn the_ring_ages_with_the_step() {
    let mut b = fed(Breaks::with_lags(3), 10);
    let before = b.fring.clone();
    assert!(before.iter().any(|v| *v != 0.0));
    b.age(0.5);
    let want: Vec<f64> = before.iter().map(|v| 0.5 * v).collect();
    assert_eq!(Vec::from(b.fring), want);
}

/// A row whose studentized residual's fourth power the slow sums cannot hold,
/// at the larger of its two weights, adds no term; one they can hold does.
#[test]
fn a_fourth_power_past_the_doubles_is_no_term() {
    let base = fed(Breaks::new(), 50);
    let v = 5.0;
    let z = base.studentized(v).unwrap();
    assert!(z > 1.5, "{z}");

    // `w z^4` passes the doubles and `w z^3` does not.
    let heavy = f64::MAX / z.powf(3.5);
    let mut b = base.clone();
    b.update_aged(v, 1.0, (1.0, heavy), None);
    assert_eq!(
        (b.s1, b.s2, b.z2, b.z4),
        (base.s1, base.s2, base.z2, base.z4)
    );
    assert_eq!(b.w4, base.w4);
    assert_eq!(b.v1, base.v1 + 1.0, "the spread takes the row");
    assert!(b.has_shape(0));

    let held = f64::MAX / z.powf(4.5);
    let mut b = base.clone();
    b.update_aged(v, 1.0, (1.0, held), None);
    assert_eq!(b.s1, base.s1 + 1.0);
    assert!(b.z4.is_finite() && b.z4 > base.z4);
}

/// The clock ring's cap is asked only of a row the sums will fold: a row of
/// weight 0, or one with nothing to add, ages a state whose ring is full.
#[test]
fn a_row_with_nothing_to_fold_is_not_held_to_the_rings_cap() {
    let width = factor::layout(false).width;
    let cap = crate::ClockKernel::bytes_for(2, width, false);
    let mut full = Breaks::with_clock(1e6, None, cap);
    let mut g = crate::SplitMix64::new(5);
    for i in 0..21 {
        full.hand_clock(1.0, Some(crate::Stamp::from(f64::from(i))));
        if i < 20 {
            full.update(normal(&mut g), 0.9, 1.0, None);
        }
    }
    let mut refused = full.clone();
    refused.update(5.0, 0.5, 1.0, None);
    assert_eq!(refused.s1, full.s1, "the ring is full");

    let mut zero = full.clone();
    zero.update(5.0, 0.5, 0.0, None);
    assert_eq!(zero.s1, 0.5 * full.s1, "weight 0");

    // No studentized residual (its fourth power is past the doubles at the
    // slow weight), and no indicator to sum on a fit that is not a quantile's.
    let mut nothing = full.clone();
    assert!(full.studentized(5.0).unwrap() > 1.5);
    nothing.update_aged(5.0, 0.5, (1.0, f64::MAX), Some(1.0));
    assert_eq!(nothing.s1, 0.5 * full.s1, "nothing to fold");
}

/// A group whose scaled weight is past the doubles does not fold the row, and
/// the other group still does.
#[test]
fn a_scaled_weight_past_the_doubles_leaves_the_other_group_its_row() {
    let mut b = Breaks::with_lags(2).with_indicator(true);
    b.update(0.7, 1.0, 1.0, None);
    // The residuals' group takes its reference weight from a tiny row.
    b.update(-0.4, 1.0, 1e-180, None);
    assert!(b.w_ref[1] > 0.0 && b.w_ref[0] == 0.0, "{:?}", b.w_ref);
    let residuals = b.fw[factor::GROUP_SUMS..].to_vec();
    b.update(0.3, 1.0, 1e150, Some(1.0));
    assert!(b.w_ref[0] > 0.0);
    assert!(b.fw[0] > 0.0, "the indicators' group folds the row");
    assert_eq!(b.fw[factor::GROUP_SUMS], residuals[0]);
}

/// A ring entry is each group's weight over its reference weight, then its
/// channels' scores at that weight: the indicator `c`, the studentized
/// residuals' `z² − 1` and, on a quantile fit, their `z`.
#[test]
fn a_ring_entry_holds_the_rows_weight_and_scores() {
    let w = 1.5;
    for indicator in [false, true] {
        let mut b = Breaks::with_lags(2).with_indicator(indicator);
        let mut g = crate::SplitMix64::new(17);
        for _ in 0..30 {
            b.update(normal(&mut g), 1.0, w, indicator.then_some(1.0));
        }
        let v = 2.5;
        let z = b.studentized(v).unwrap();
        assert!((z * z - 2.0).abs() > 0.5);
        b.update(v, 1.0, w, indicator.then_some(3.0));
        let front: Vec<f64> = b
            .fring
            .iter()
            .take(factor::factor_width(indicator))
            .copied()
            .collect();
        // The reference weight of `1.5` is 1.
        let want = if indicator {
            vec![w, w * 3.0, w, w * (z * z - 1.0), w * z]
        } else {
            vec![w, w * z, w * (z * z - 1.0)]
        };
        assert_eq!(front, want, "{indicator}");
    }
}

/// On the clock under a window the inversion reads, over the folded rows and
/// decayed with them: their number, the Bartlett mass of the rows before each
/// within the bandwidth, and each one's spacing from the row before it as a
/// share of the bandwidth, at most 1.
#[test]
fn the_spacing_sums_are_those_of_the_folded_rows() {
    let (band, lam) = (5.0, 0.875);
    let gaps: [f64; 10] = [1.0, 0.5, 2.0, 1.25, 0.25, 7.0, 0.5, 3.0, 6.0, 1.0];
    let mut b = Breaks::with_clock(band, None, u64::MAX).with_window(crate::HacKernel::Truncated);
    let mut at = 0.0;
    let mut folded: Vec<f64> = Vec::new();
    let mut want = [0.0f64; 3];
    for (i, &gap) in gaps.iter().enumerate() {
        at += gap;
        b.hand_clock(gap, None);
        b.update(
            0.3 + f64::from(u8::try_from(i % 3).unwrap()),
            lam,
            1.0,
            None,
        );
        want.iter_mut().for_each(|s| *s *= lam);
        // The first row has no studentized residual, so it is not folded.
        if i == 0 {
            continue;
        }
        want[0] += 1.0;
        want[1] += folded
            .iter()
            .map(|p| (1.0 - (at - p) / band).max(0.0))
            .sum::<f64>();
        want[2] += folded.last().map_or(1.0, |p| ((at - p) / band).min(1.0));
        folded.push(at);
    }
    let got = b.geo.unwrap();
    for (g, w) in got.iter().zip(want) {
        near(*g, w, 1e-12);
    }
}

/// Under a window on rows the factor is Bartlett's inverted for `M = L + 1`
/// evenly spaced rows.
#[test]
fn a_window_on_rows_is_inverted_at_the_lags_and_one() {
    let mut taper = Breaks::with_lags(3);
    let mut flat = Breaks::with_lags(3).with_window(crate::HacKernel::Truncated);
    let mut g = crate::SplitMix64::new(23);
    let mut v = 0.0;
    for _ in 0..200 {
        v = 0.7 * v + normal(&mut g);
        taper.update(v, 0.99, 1.0, None);
        flat.update(v, 0.99, 1.0, None);
    }
    let (f, nu) = taper.long_run().unwrap();
    let want = crate::invert_ratio(f, 4.0, 1.0);
    for other in [2.0, 3.0] {
        assert!((crate::invert_ratio(f, other, 1.0) - want).abs() > 1e-3);
    }
    let (got, got_nu) = flat.long_run().unwrap();
    near(got, want, 1e-14);
    assert_eq!(got_nu, nu);
}

/// The chi-square form of the CUSUM of squares, `Φ⁻¹(G_K'(K' Z2 / S1))` with
/// `K' = 2 S1² / (r (β* − 1) S2)`, at the hundreds of degrees of freedom
/// where the quantile is read from the ratio's distance to 1, on both sides
/// of 1 and with sums of weights below it.
#[test]
fn the_cusum_of_squares_at_many_degrees_of_freedom_is_its_chi_square() {
    for spread in [1.3, 0.75] {
        let mut b = Breaks::new();
        let mut g = crate::SplitMix64::new(29);
        for i in 0..2000 {
            let v = if i < 1500 { 1.0 } else { spread };
            b.update(v * normal(&mut g), 1.0, 1.0 / 4096.0, None);
        }
        let k = 2.0 * b.s1 * b.s1 / (b.fourth_excess() * b.s2);
        assert!(k > 500.0 && b.s1 < 1.0, "{k}");
        let want = pit::chi2_as_normal(k * (b.z2 / b.s1), k);
        assert!(want.abs() > 1.0, "{want}");
        near(b.cusum_sq(1.0).unwrap(), want, 1e-9);
    }
}

/// Where `K'` passes the doubles the chi-square transform is its limit,
/// `(Z2 − S1) / sqrt(r (β* − 1) S2)`.
#[test]
fn the_cusum_of_squares_past_the_degrees_the_doubles_hold_is_linear() {
    let b = fed(Breaks::new(), 40);
    let r = 3e-308;
    let excess = b.fourth_excess();
    assert_eq!(2.0 * b.s1 * b.s1 / (r * excess * b.s2), f64::INFINITY);
    assert!((b.z2 - b.s1).abs() > 0.5 && (b.s2 - 1.0).abs() > 1.0);
    let want = (b.z2 - b.s1) / (r * excess * b.s2).sqrt();
    near(b.cusum_sq(r).unwrap() / want, 1.0, 1e-12);
}

/// The CUSUM of squares is withheld before the first nonzero studentized
/// residual, and where the slow memory holds no weight.
#[test]
fn the_cusum_of_squares_waits_for_a_nonzero_residual_and_a_slow_weight() {
    let mut zeros = Breaks::new();
    zeros.update(1.0, 1.0, 1.0, None);
    for _ in 0..30 {
        zeros.update(0.0, 1.0, 1.0, None);
    }
    assert!(zeros.s1 > 0.0 && zeros.w4 > 0.0 && zeros.z2 == 0.0);
    assert_eq!(zeros.cusum_sq(1.0), None);
    assert_eq!(zeros.cusum_sq(3e-308), None, "at any null share");

    let mut no_slow = Breaks::new();
    let mut g = crate::SplitMix64::new(31);
    for _ in 0..30 {
        no_slow.update_aged(normal(&mut g), 1.0, (1.0, 0.0), None);
    }
    assert!(no_slow.z2 > 0.0 && no_slow.w4 == 0.0);
    assert_eq!(no_slow.cusum_sq(1.0), None);
}

/// Once the sum of squared weights has decayed to 0 there is no Kish size to
/// read the kurtosis at: 2, the Gaussian's, though the slow sums still hold.
#[test]
fn without_a_kish_size_the_excess_is_the_gaussians() {
    let mut b = fed(Breaks::new(), 40);
    b.age(1e-200);
    assert!(b.s2 == 0.0 && b.w4 > 0.0 && b.z4 > 0.0, "{b:?}");
    assert_eq!(b.fourth_excess(), 2.0);
}

/// [`factor::pow2_ref`] is the power of two at or below a positive weight,
/// subnormal ones included, so the weight over it lies in `[1, 2)`.
#[test]
fn a_reference_weight_is_the_power_of_two_below_the_first_weight() {
    let subnormal = [
        f64::from_bits(1),
        f64::from_bits(3),
        f64::from_bits(1 << 51),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        1e-310,
    ];
    let normal = [f64::MIN_POSITIVE, 1e-100, 0.75, 1.0, 1.5, 6.0, 1e300];
    for w in subnormal.into_iter().chain(normal) {
        let r = factor::pow2_ref(w);
        let bits = r.to_bits();
        let one_bit = if r.is_normal() {
            bits & 0x000f_ffff_ffff_ffff == 0
        } else {
            bits.count_ones() == 1
        };
        assert!(r > 0.0 && one_bit, "{w:e}: {r:e}");
        assert!((1.0..2.0).contains(&(w / r)), "{w:e}: {r:e}");
    }
}
