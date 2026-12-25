//! The sums past the largest double and the window's sums summed again
//! (PLAN 578j, TEST-10's `realized`), each on both sides of its threshold.

use super::*;

#[test]
fn a_sum_is_held_at_the_largest_double_and_not_before() {
    let p = |k| libm::scalbn(1.0, k);
    let (mut hi, mut lo) = (p(1022), 0.0);
    add(&mut hi, &mut lo, p(1022));
    assert_eq!((hi, lo), (p(1023), 0.0));
    add(&mut hi, &mut lo, 0.75 * p(1023));
    assert_eq!((hi, lo), (1.75 * p(1023), 0.0), "below it, the sum");
    add(&mut hi, &mut lo, 0.25 * p(1023));
    assert_eq!((hi, lo), (f64::MAX, 0.0), "2^1024 is past it");
    // Held, it stays held, and nothing goes into `lo`.
    add(&mut hi, &mut lo, 1.0);
    assert_eq!((hi, lo), (f64::MAX, 0.0));
    let (mut hi, mut lo) = (-0.75 * f64::MAX, 0.0);
    add(&mut hi, &mut lo, -0.5 * f64::MAX);
    assert_eq!((hi, lo), (-f64::MAX, 0.0));
    // Below it, TwoSum as it was: the rounding of 1 + 2^-60 kept in `lo`.
    let (mut hi, mut lo) = (1.0, 0.0);
    add(&mut hi, &mut lo, libm::scalbn(1.0, -60));
    assert_eq!((hi, lo), (1.0, libm::scalbn(1.0, -60)));
}

#[test]
fn a_sum_left_with_less_than_its_rounding_is_lost() {
    assert!(!lost(1.0, f64::EPSILON));
    assert!(lost(1.0, 0.5 * f64::EPSILON));
    assert!(lost(-1.0, -0.5 * f64::EPSILON));
    assert!(!lost(0.0, 0.0));
    assert!(!lost(1e300, 1e285));
    assert!(lost(1e300, 1e283));
}

/// A series in a window of `n` returns, the window's rows numbered from 0.
fn windowed(returns: &[(f64, f64)]) -> Series {
    let mut s = Series::new(None);
    for (seq, &(r, w)) in returns.iter().enumerate() {
        s.learn(r, w, Some(seq as u64), None);
    }
    s
}

/// Every sum summed again from the window's terms is the sum the window
/// kept as its rows went in and out, to its rounding: a return's own terms
/// from each, a product from the second on, a triple from the third on.
#[test]
fn a_sum_summed_again_is_the_windows_sum() {
    let mut s = 9u64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let rows: Vec<(f64, f64)> = (0..40).map(|_| (u(), 1.0 + u())).collect();
    // Before any row leaves: the second return's one product (it had one
    // return before it) and the third's first triple.
    let mut whole = windowed(&rows);
    let kept = whole.clone();
    for k in 0..SUMS {
        whole.rebuild(k);
        let (got, want) = (whole.sum(k), kept.sum(k));
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want.abs(),
            "sum {k}, nothing left: {got} summed again, {want} kept"
        );
    }
    let mut series = windowed(&rows);
    // Five rows leave, so the front's product and triple have left too.
    for seq in 0..5 {
        series.drop_front(seq);
    }
    let kept = series.clone();
    for k in 0..SUMS {
        series.rebuild(k);
        let (got, want) = (series.sum(k), kept.sum(k));
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want.abs(),
            "sum {k}: {got} summed again, {want} kept"
        );
    }
    // Each sum by hand, over the 35 rows left.
    let left = &rows[5..];
    let a: Vec<f64> = left.iter().map(|&(r, _)| r.abs()).collect();
    let w: Vec<f64> = left.iter().map(|&(_, w)| w).collect();
    let bv: f64 = (1..35).map(|i| w[i] * (a[i] * a[i - 1])).sum();
    let pw: f64 = w[1..].iter().sum();
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-13 * want.abs();
    assert!(near(series.sum(BV), bv));
    assert!(near(series.sum(PW), pw));
    assert!(near(series.sum(NW), w.iter().sum()));
}

/// A term taken back from a sum held at the largest double: one of a unit
/// in its last place or more sums it again, a smaller one leaves it.
#[test]
fn a_held_sum_is_summed_again_where_a_term_leaving_can_move_it() {
    let ulp = f64::MAX * f64::EPSILON;
    let mut s = windowed(&[(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
    s.hi[RV] = f64::MAX;
    s.lo[RV] = 0.0;
    let mut again = [false; SUMS];
    s.take(RV, 0.5 * ulp, &mut again);
    assert!(!again[RV]);
    assert_eq!(s.hi[RV], f64::MAX, "nothing taken from a held sum");
    s.take(RV, ulp, &mut again);
    assert!(again[RV]);
    // Below the largest double a term is taken, and marked only where it
    // leaves too little.
    let mut again = [false; SUMS];
    let before = s.sum(NW);
    s.take(NW, 1.0, &mut again);
    assert_eq!(s.sum(NW), before - 1.0);
    assert!(!again[NW]);
    s.take(NW, 2.0, &mut again);
    assert!(again[NW], "what is left, 0, is less than the rounding of 2");
}

/// A quarticity term past the largest double is held at it; one whose
/// weight brings it back is kept, the weight going in first.
#[test]
fn a_quarticity_past_the_largest_double_is_held_at_it() {
    let mut s = Series::new(None);
    for r in [1e100, 1e100, 1e100] {
        s.learn(r, 1.0, None, None);
    }
    assert_eq!(s.sum(TQ), f64::MAX);
    assert!(s.sum(TV).is_finite() && s.sum(TV) > 0.0);
    let mut s = Series::new(None);
    for r in [1e100, 1e100, 1e100] {
        s.learn(r, 1e-100, None, None);
    }
    // t = 1e100: w t⁴ = 1e300, where t⁴ alone is past a double.
    let tq = s.sum(TQ);
    assert!((tq / 1e300 - 1.0).abs() < 1e-13, "{tq}");
}

/// Lee and Mykland's window sums its products again where one leaving
/// leaves less than its rounding, or leaves a held sum.
#[test]
fn lee_and_myklands_window_is_summed_again_where_it_must_be() {
    let mut ring = LmRing::new();
    for (wp, w) in [(1e300, 1e100), (1e-200, 1.0), (2e-200, 1.0)] {
        ring.push(wp, w, 5);
    }
    ring.push(3e-200, 1.0, 5);
    // The product of 1e300 has left: what is left is the three small ones.
    assert_eq!(ring.products.len(), 3);
    assert!(
        (ring.variance() - 2e-200).abs() < 1e-214,
        "{}",
        ring.variance()
    );
    assert_eq!(ring.weight(), 3.0);
    // A product that dwarfs the rest leaving at an ordinary weight: the
    // products' sum is lost and the weights' is not, and the ring is
    // summed again for the one.
    let mut ring = LmRing::new();
    for (wp, w) in [(1e300, 1.0), (1e-200, 1.0), (2e-200, 1.0)] {
        ring.push(wp, w, 5);
    }
    ring.push(3e-200, 1.0, 5);
    assert!(
        (ring.variance() - 2e-200).abs() < 1e-214,
        "{}",
        ring.variance()
    );
    // And a weight that dwarfs the rest leaving beside ordinary products.
    let mut ring = LmRing::new();
    for (wp, w) in [(1.0, 1e100), (2.0, 1.0), (4.0, 1.0)] {
        ring.push(wp, w, 5);
    }
    ring.push(6.0, 1.0, 5);
    assert_eq!(ring.weight(), 3.0);
    assert_eq!(ring.variance(), 4.0);
    let mut ring = LmRing::new();
    ring.p_hi = f64::MAX;
    ring.products.extend([(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
    ring.w_hi = 3.0;
    ring.push(4.0, 1.0, 5);
    assert_eq!(ring.p_hi + ring.p_lo, 9.0, "a held sum is summed again");
    // Ordinary products leave as they always did.
    let mut ring = LmRing::new();
    for wp in [1.0, 2.0, 3.0, 4.0, 5.0] {
        ring.push(wp, 1.0, 5);
    }
    assert_eq!((ring.p_hi, ring.p_lo), (12.0, 0.0));
}

/// Regression for TEST-10 proptest: a return at `INPUT_BOUND` (`1e100`)
/// followed by a row of weight `1e100` makes `W * TQ_SCALE * s_tq` overflow
/// `f64::MAX`. The output withholds `tq` (`NaN`) rather than emitting `+inf`.
#[test]
fn tq_overflow_at_the_input_bound_is_withheld_rather_than_infinite() {
    let mut s = Series::new(Some(8));
    let mut out = Vec::new();
    let f = 0.5f64.powf(1.0 / 20.0);
    for (i, (r, w)) in [
        (-2.3478388214752632, 1.0),
        (1e100, 1.0),
        (0.27643524372979317, 1e100),
    ]
    .into_iter()
    .enumerate()
    {
        if i > 0 {
            s.decay(f);
        }
        s.learn(r, w, None, Some(8));
    }
    s.read(None, 3.0, s.weight(), 0.99, true, &mut out);
    assert!(
        out.iter().all(|v| !v.is_infinite()),
        "no output may be infinite: {out:?}"
    );
    assert!(out[3].is_nan(), "overflowed tq is withheld: {}", out[3]);
    assert!(out[0].is_finite() && out[1].is_finite() && out[2].is_finite());
    assert!(out[4].is_finite(), "bns z stays finite: {}", out[4]);
}

fn resums() -> usize {
    RESUMS.with(std::cell::Cell::get)
}

/// A ring of `K` reads its last `K − 2` products: `σ²` their weighted mean,
/// their weight and Kish's count of them, and an empty ring counts none.
#[test]
fn lee_and_myklands_window_reads_the_products_it_holds() {
    assert_eq!(LmRing::new().count(), 0.0);
    let mut ring = LmRing::new();
    let k = 5;
    let items: Vec<(f64, f64)> = (0..12)
        .map(|i| (0.5 + 0.25 * f64::from(i), 1.0 + f64::from(i % 4)))
        .collect();
    for (i, &(wp, w)) in items.iter().enumerate() {
        ring.push(wp, w, k);
        let held = &items[(i + 1).saturating_sub(k - 2)..=i];
        let weight: f64 = held.iter().map(|h| h.1).sum();
        let squares: f64 = held.iter().map(|h| h.1 * h.1).sum();
        let products: f64 = held.iter().map(|h| h.0).sum();
        assert_eq!(ring.weight(), weight, "row {i}");
        assert!((ring.variance() - products / weight).abs() <= 1e-15 * ring.variance());
        assert_eq!(ring.count(), weight * weight / squares, "row {i}");
    }
}

/// Each sum is read as `hi + lo`: what the pair keeps of terms too small to
/// move `hi` alone.
#[test]
fn lee_and_myklands_window_reads_what_its_pairs_keep() {
    let (half, tiny) = (libm::scalbn(1.0, -53), libm::scalbn(1.0, -27));
    let mut ring = LmRing::new();
    ring.push(1.0, 1.0, 9);
    ring.push(half, tiny, 9);
    ring.push(half, tiny, 9);
    assert_eq!(ring.variance(), (1.0 + 2.0 * half) / (1.0 + 2.0 * tiny));
    let mut ring = LmRing::new();
    ring.push(1.0, 1.0, 9);
    for _ in 0..4 {
        ring.push(1.0, tiny, 9);
    }
    assert_eq!(ring.weight(), 1.0 + 4.0 * tiny);
    // Σw² = 1 + 4·2^-54 = 1 + 2^-52.
    let squares = 1.0 + libm::scalbn(1.0, -52);
    assert_eq!(ring.count(), ring.weight() * ring.weight() / squares);
    // Weights of 1 and twice 2^-53: the pair keeps the two that a plain
    // sum drops, and the weight, the mean and the count read them.
    let mut ring = LmRing::new();
    ring.push(1.0, 1.0, 9);
    ring.push(0.0, half, 9);
    ring.push(0.0, half, 9);
    let weight = 1.0 + libm::scalbn(1.0, -52);
    assert_eq!(ring.weight(), weight);
    assert_eq!(ring.variance(), 1.0 / weight);
    assert_eq!(ring.count(), weight * weight);
}

/// The window is summed again only where taking a product back loses one of
/// its sums: a products' sum alone, or the squares' alone, and not as
/// ordinary or tiny weights leave.
#[test]
fn lee_and_myklands_window_is_summed_again_only_where_a_sum_is_lost() {
    let count = |first: (f64, f64), rest: (f64, f64)| {
        let mut ring = LmRing::new();
        let start = resums();
        ring.push(first.0, first.1, 5);
        for _ in 0..3 {
            ring.push(rest.0, rest.1, 5);
        }
        (resums() - start, ring)
    };
    assert_eq!(count((2.0, 1.0), (4.0, 1.0)).0, 0, "ordinary products");
    assert_eq!(count((2.0, 1.0), (4.0, 3.0)).0, 0);
    assert_eq!(count((1e-20, 1e-20), (1e-20, 1e-20)).0, 0, "tiny weights");
    let (n, ring) = count((1e20, 1.0), (1.0, 1.0));
    assert_eq!(n, 1, "the products' sum alone");
    assert_eq!(ring.variance(), 1.0);
    let (n, ring) = count((1.0, 1e10), (1.0, 1.0));
    assert_eq!(n, 1, "the squares' sum alone");
    assert_eq!(ring.weight(), 3.0);
    assert_eq!(ring.count(), 3.0);
    // Summed again at weights other than 1, the squares are the squares.
    let (n, ring) = count((1e20, 3.0), (1.0, 3.0));
    assert_eq!(n, 1);
    assert_eq!(ring.weight(), 9.0);
    assert_eq!(ring.count(), 3.0);
}

/// A sum is judged lost by its value, `hi + lo`, not by `hi` or `lo`: a
/// pair whose halves cancel to 0 is summed again.
#[test]
fn a_pair_that_cancels_is_summed_again() {
    for which in 0..3 {
        let mut ring = LmRing::new();
        ring.products.push_back((4.0, 4.0));
        (ring.p_hi, ring.w_hi, ring.w2_hi) = (4.0, 4.0, 16.0);
        match which {
            0 => ring.p_lo = -1.0,
            1 => ring.w_lo = -1.0,
            _ => ring.w2_lo = -1.0,
        }
        let start = resums();
        // Pushes a product of 1 and weight 1 and drops the 4: the pair chosen
        // is then (1, -1), its halves cancelling.
        ring.push(1.0, 1.0, 3);
        assert_eq!(resums(), start + 1, "pair {which}");
        assert_eq!((ring.p_hi + ring.p_lo, ring.weight()), (1.0, 1.0));
    }
}

/// The relative variance of a mean of products: from `E|Z| = √(2/π)` and
/// `E Z² = 1`, `Var(|a b|) = 1 − μ^4` and the covariance with the next
/// product, which shares a return, `μ² − μ^4`, twice over, all over `μ^4`.
#[test]
fn the_products_relative_variance_is_from_the_normals_moments() {
    let mu = std::f64::consts::FRAC_2_PI.sqrt();
    let m4 = mu.powi(4);
    let want = (1.0 - m4 + 2.0 * (mu * mu - m4)) / m4;
    assert!((PRODUCT_REL_VAR / want - 1.0).abs() < 1e-14, "{want}");
}

/// Under a decay the sums of squared weights forget at `f²`, their
/// compensation with them: after weights near 1e8 and then 200 rows of
/// weight 1 at a factor of one half a row, each is the sum of the squares
/// of the weights as decayed, the returns' and the products'.
#[test]
fn the_sums_of_squared_weights_forget_the_old_weights_entirely() {
    let mut s = Series::new(None);
    let mut u = 5u64;
    let mut ws: Vec<f64> = (0..20)
        .map(|_| {
            u = u
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            1e8 * (1.0 + (u >> 11) as f64 / (1u64 << 53) as f64)
        })
        .collect();
    ws.extend(std::iter::repeat_n(1.0, 200));
    for &w in &ws {
        s.decay(0.5);
        s.learn(0.01, w, None, None);
    }
    let n = ws.len();
    let squares = |from: usize| -> f64 {
        (from..n)
            .map(|j| (ws[j] * libm::scalbn(1.0, -((n - 1 - j) as i32))).powi(2))
            .sum()
    };
    for (k, want) in [(W2, squares(0)), (PW2, squares(1))] {
        let got = s.sum(k);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "{k}: {got} against {want}"
        );
    }
}

/// A sum is summed again only where taking a term back loses it: not as
/// ordinary returns leave, and as returns of 1e20 and 1e10 leave three small
/// ones, whose squares then sum to exactly `0.25 + 0.0625 + 0.015625`.
#[test]
fn a_window_sum_is_summed_again_only_where_the_term_leaving_outweighs_the_rest() {
    let rebuilds = || REBUILDS.with(std::cell::Cell::get);
    // Eight returns, so that every sum keeps terms after two have left.
    let eight: Vec<(f64, f64)> = (1..=8).map(|i| (f64::from(i), 1.0)).collect();
    let mut s = windowed(&eight);
    let start = rebuilds();
    s.drop_front(0);
    s.drop_front(1);
    assert_eq!(rebuilds(), start, "ordinary terms");
    let mut s = windowed(&[
        (1e20, 1.0),
        (1e10, 1.0),
        (0.5, 1.0),
        (0.25, 1.0),
        (0.125, 1.0),
    ]);
    s.drop_front(0);
    s.drop_front(1);
    assert!(rebuilds() > start);
    assert_eq!(s.sum(RV), 0.25 + 0.0625 + 0.015625);
}

/// A restored series whose window returns are out of order, held twice, of
/// no row the window holds or with more than two products is refused.
#[test]
fn a_window_of_returns_of_the_wrong_shape_is_refused_each_way_alone() {
    let rows: VecDeque<Held> = (0..4)
        .map(|seq| Held {
            seq,
            w: 1.0,
            stamp: None,
        })
        .collect();
    let good = windowed(&[(0.1, 1.0), (0.2, 1.0), (0.3, 1.0), (0.4, 1.0)]);
    assert!(good.has_shape(None, Some(&rows)));
    let wrong = |edit: &dyn Fn(&mut Series)| {
        let mut s = good.clone();
        edit(&mut s);
        !s.has_shape(None, Some(&rows))
    };
    assert!(wrong(&|s| s.held.swap(1, 2)), "out of order");
    assert!(wrong(&|s| s.held[2].seq = s.held[1].seq), "a row twice");
    assert!(wrong(&|s| s.held[3].seq = 9), "a row the window lacks");
    assert!(wrong(&|s| s.held[1].links = 3), "three products");
}

/// A bipower sum whose products' weight has decayed to nothing, the sum of
/// returns near the bound having outlived it, is read without the
/// weight-ratio factor, finite.
#[test]
fn a_bipower_sum_that_outlives_its_weight_is_read_without_the_ratio() {
    let mut s = Series::new(None);
    s.learn(1e100, 1.0, None, None);
    s.learn(1e100, 1.0, None, None);
    s.decay(libm::scalbn(1.0, -1000));
    s.decay(libm::scalbn(1.0, -75));
    assert_eq!(s.sum(PW), 0.0);
    assert!(s.sum(BV) > 0.0);
    let mut out = Vec::new();
    s.read(None, 0.0, s.weight(), 0.99, true, &mut out);
    assert_eq!(out[1], BV_SCALE * s.sum(BV));
}

fn nonfinite_reads() -> usize {
    NONFINITE_READS.with(std::cell::Cell::get)
}

/// The series' seven outputs for a row of return `r`.
fn read(s: &Series, r: f64) -> Vec<f64> {
    let mut out = Vec::new();
    s.read(Some(r), 0.0, s.weight(), 0.99, true, &mut out);
    out
}

/// A row whose values are all finite takes no more care than that, even
/// where they are near the largest double: three equal returns with `r⁴` of
/// `3e307` make `rv`, `bv`, `tv`, `tq` and `bns` finite, though the product
/// of two of them is not.
#[test]
fn a_row_of_huge_finite_values_is_read_without_a_second_look() {
    let r = 3e307_f64.sqrt().sqrt();
    let mut s = Series::new(None);
    for _ in 0..3 {
        s.learn(r, 1.0, None, None);
    }
    let start = nonfinite_reads();
    let out = read(&s, r);
    assert_eq!(nonfinite_reads(), start);
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    assert!(out[0] * out[1] == f64::INFINITY && out[1] * out[2] == f64::INFINITY);
    assert!(out[3] * out[4].abs() == f64::INFINITY);
}

/// A value past the largest double is read as `NaN` and no output is
/// infinite: `tv`, `tq` or `bns` alone.
#[test]
fn a_value_past_the_largest_double_is_read_as_nan_each_alone() {
    let mut base = Series::new(None);
    for r in [1.0, -2.0, 3.0, -1.0] {
        base.learn(r, 1.0, None, None);
    }
    type Case<'a> = (&'a dyn Fn(&mut Series), usize);
    let cases: [Case; 3] = [
        (&|s| s.hi[TV] = f64::MAX, 2),
        (&|s| s.hi[TQ] = f64::MAX, 3),
        (
            &|s| {
                s.hi[RV] = 1e-300;
                s.hi[BV] = 1e300;
            },
            4,
        ),
    ];
    for (edit, at) in cases {
        let mut s = base.clone();
        edit(&mut s);
        let start = nonfinite_reads();
        let out = read(&s, 1.0);
        assert_eq!(nonfinite_reads(), start + 1, "output {at}");
        assert!(out[at].is_nan(), "output {at}: {out:?}");
        assert!(out.iter().all(|v| !v.is_infinite()), "{out:?}");
    }
}
