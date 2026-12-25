//! What a set of rows sums to, held to the rows themselves: the weights, the
//! means under `w` and `w^2`, the slope of the loss along a change and its
//! `F`, and the refusals at the ends of the doubles' range.

use super::*;

/// `(gradient, Hessian, weight)`.
type Row = (f64, f64, f64);

fn rows(n: usize, shift: f64, scale: f64) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            let g = shift + scale * ((1.7 * t).sin() + 0.3 * (0.4 * t).cos());
            let h = 0.1 + 0.15 * (0.9 * t).cos().powi(2);
            let w = 0.3 + (2.3 * t).sin().powi(2) * 1.4;
            (g, h, w)
        })
        .collect()
}

/// Every moment from the rows, two passes each.
fn defined(rows: &[Row]) -> GradHessStats {
    let n: f64 = rows.iter().map(|r| r.2).sum();
    let w2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    if n == 0.0 {
        return GradHessStats::default();
    }
    let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * f(r)).sum::<f64>() / n;
    let mean2 = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.2 * r.2 * f(r)).sum::<f64>() / w2;
    let g_mean2 = mean2(&|r| r.0);
    let h_mean2 = mean2(&|r| r.1);
    GradHessStats {
        n,
        w2,
        g_mean: mean(&|r| r.0),
        h_mean: mean(&|r| r.1),
        g_mean2,
        h_mean2,
        g_var2: mean2(&|r| (r.0 - g_mean2).powi(2)),
        h_var2: mean2(&|r| (r.1 - h_mean2).powi(2)),
        gh_cov2: mean2(&|r| (r.0 - g_mean2) * (r.1 - h_mean2)),
        // Rows whose own Hessian serves a step either way.
        up: mean(&|r| r.1),
        down: mean(&|r| r.1),
    }
}

fn fed(rows: &[Row]) -> GradHessStats {
    let mut s = GradHessStats::default();
    for &(g, h, w) in rows {
        s.update(g, h, w);
    }
    s
}

fn fed_grad(rows: &[Row]) -> GradStats {
    let mut s = GradStats::default();
    for &(g, h, w) in rows {
        s.take(g, h.into(), w);
    }
    s
}

fn fields(s: &GradHessStats) -> [f64; 11] {
    [
        s.n, s.w2, s.g_mean, s.h_mean, s.g_mean2, s.h_mean2, s.g_var2, s.h_var2, s.gh_cov2, s.up,
        s.down,
    ]
}

fn close(a: GradHessStats, b: GradHessStats) {
    for (i, (x, y)) in fields(&a).into_iter().zip(fields(&b)).enumerate() {
        assert!(
            (x - y).abs() <= 1e-12 * y.abs().max(1.0),
            "field {i}: {a:?} {b:?}"
        );
    }
}

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-11 * want.abs().max(1e-3),
        "{got} {want}"
    );
}

#[test]
fn the_moments_are_those_of_the_rows() {
    for (n, shift, scale) in [
        (1, 0.4, 1.0),
        (2, -0.3, 2.0),
        (41, 0.7, 1.0),
        (60, -5.0, 3.0),
    ] {
        let r = rows(n, shift, scale);
        close(fed(&r), defined(&r));
        // A leaf whose rows have one Hessian holds the gradient's part.
        let mut one = r.clone();
        one.iter_mut().for_each(|x| x.1 = 0.21);
        close(fed_grad(&one).full(0.21.into()), defined(&one));
    }
}

#[test]
fn a_row_adds_its_share_of_the_weight_or_nothing() {
    let r = rows(5, 0.2, 1.0);
    let (mut s, mut g) = (fed(&r), fed_grad(&r));
    let (w, gw) = (s.n, g.n);
    assert_eq!(s.take(1.0, 1.0.into(), 2.0), 2.0 / (w + 2.0));
    assert_eq!(
        BinStats::take(&mut g, 1.0, 1.0.into(), 2.0),
        2.0 / (gw + 2.0)
    );
    // A row refused changes nothing. The least weight whose square is a normal
    // double is 2^-511.
    let least = 2f64.powi(-511);
    assert_eq!(least * least, f64::MIN_POSITIVE);
    for bad in [0.0, -1.0, least / 2.0, 1e200, f64::NAN, f64::INFINITY] {
        let (before, gbefore) = (s, g);
        assert_eq!(s.take(1.0, 1.0.into(), bad), 0.0, "{bad}");
        assert_eq!(BinStats::take(&mut g, 1.0, 1.0.into(), bad), 0.0, "{bad}");
        assert_eq!(s, before, "{bad}");
        assert_eq!(g, gbefore, "{bad}");
    }
    for (a, b) in [(f64::INFINITY, 0.0), (0.0, f64::NAN), (1e308, 1e308)] {
        let before = s;
        assert_eq!(s.take(a, b.into(), 1.0), 0.0);
        assert_eq!(s, before);
    }
    // A gradient and Hessian whose product, not whose sum, leaves the range.
    let mut t = GradHessStats::default();
    assert_eq!(t.take(1e200, 1e200.into(), 1.0), 1.0);
    // The bin of one Hessian never reads a row's own.
    assert_eq!(BinStats::take(&mut g, f64::NAN, 1.0.into(), 1.0), 0.0);
    assert!(BinStats::take(&mut g, 1.0, f64::NAN.into(), 1.0) > 0.0);
    let mut s = GradHessStats::default();
    assert_eq!(s.take(1.0, 1.0.into(), least), 1.0);
    let mut g = GradStats::default();
    assert_eq!(BinStats::take(&mut g, 1.0, 1.0.into(), least), 1.0);
}

#[test]
fn rows_at_the_ends_of_the_range_saturate_the_spread() {
    let big = [(1e200, 1.0, 1.0), (-1e200, 1.0, 1.0)];
    let s = fed(&big);
    assert_eq!(s.g_var2, f64::MAX);
    assert_eq!(fed_grad(&big).g_var2, f64::MAX);
    assert_eq!(s.g_var(), f64::MAX);
    let big_h = [(1.0, 1e200, 1.0), (1.0, -1e200, 1.0)];
    assert_eq!(fed(&big_h).h_var2, f64::MAX);
    // A cross moment past the range keeps the last finite one.
    let s = fed(&[(0.0, 0.0, 1.0), (1.0, 1.0, 1.0)]);
    let mut t = s;
    t.update(1e200, 1e200, 1.0);
    assert_eq!(t.gh_cov2, s.gh_cov2);
    assert!(t.gh_cov2.is_finite());
    // Both ends at once still average: `b - a` alone leaves the range.
    assert_eq!(toward(-1.7e308, 1.7e308, 0.5), 0.0);
    assert_eq!(toward(3.0, 3.0, 0.3), 3.0);
    assert_eq!(toward(1.0, 2.0, 0.25), 1.25);
}

#[test]
fn a_merge_is_the_moments_of_both_sets_of_rows() {
    let all = rows(37, 0.3, 2.0);
    for cut in [1, 2, 11, 36] {
        let (a, b) = all.split_at(cut);
        close(fed(a).merge(fed(b)), defined(&all));
        let mut one = all.clone();
        one.iter_mut().for_each(|x| x.1 = 0.21);
        let (a, b) = one.split_at(cut);
        close(
            BinStats::merge(fed_grad(a), fed_grad(b)).full(0.21.into()),
            defined(&one),
        );
    }
    let (empty, some) = (GradHessStats::default(), fed(&rows(3, 0.1, 1.0)));
    assert_eq!(some.merge(empty), some);
    assert_eq!(empty.merge(some), some);
    let (empty, some) = (GradStats::default(), fed_grad(&rows(3, 0.1, 1.0)));
    assert_eq!(BinStats::merge(some, empty), some);
    assert_eq!(BinStats::merge(empty, some), some);
}

#[test]
fn a_merge_past_the_range_keeps_the_first_side() {
    let huge = |n: f64, w2: f64| GradHessStats {
        n,
        w2,
        g_mean: 1.0,
        g_mean2: 1.0,
        ..Default::default()
    };
    let grad = |n: f64, w2: f64| GradStats {
        n,
        w2,
        g_mean: 1.0,
        g_mean2: 1.0,
        g_var2: 0.0,
    };
    for (n, w2) in [(1e308, 1.0), (1.0, 1e308)] {
        let (a, b) = (huge(n, w2), huge(n, w2));
        assert_eq!(a.merge(b), a, "{n} {w2}");
        let (a, b) = (grad(n, w2), grad(n, w2));
        assert_eq!(BinStats::merge(a, b), a, "{n} {w2}");
    }
}

#[test]
fn a_step_is_the_regularized_newton_step_of_the_means() {
    let s = GradHessStats {
        n: 4.0,
        w2: 4.0,
        g_mean: 1.5,
        h_mean: 0.5,
        ..Default::default()
    };
    near(s.delta_pred(0.25), -1.5 / 0.75);
    // A negative mean Hessian counts as 0.
    let t = GradHessStats { h_mean: -2.0, ..s };
    near(t.delta_pred(0.25), -1.5 / 0.25);
    // A step past the range is no step. At no curvature and a `lambda_value`
    // of 0 a smaller `g` still gives a step of `-g` over the least normal
    // double, which a leaf cannot use (PLAN 1076); no test holds that.
    let t = GradHessStats {
        g_mean: 1e10,
        h_mean: 0.0,
        ..s
    };
    assert_eq!(t.delta_pred(0.0), 0.0);
}

#[test]
fn the_gradient_variance_is_about_the_weighted_mean() {
    for r in [rows(2, 0.3, 1.0), rows(25, -1.0, 4.0)] {
        let d = defined(&r);
        let n = d.n * d.n / d.w2;
        let about: f64 = r.iter().map(|x| x.2 * x.2 * (x.0 - d.g_mean).powi(2)).sum();
        near(fed(&r).kish_n(), n);
        near(fed(&r).g_var(), about / d.w2 / (1.0 - 1.0 / n));
        let mut one = r.clone();
        one.iter_mut().for_each(|x| x.1 = 0.2);
        near(
            fed_grad(&one).full(0.2.into()).g_var(),
            about / d.w2 / (1.0 - 1.0 / n),
        );
    }
    assert_eq!(fed(&[(1.0, 1.0, 3.0)]).g_var(), 0.0);
    assert_eq!(GradHessStats::default().g_var(), 0.0);
}

#[test]
fn moments_read_in_a_unit_are_those_of_the_read_rows() {
    let r = rows(23, 0.6, 2.0);
    let (shift, unit) = (0.45, 2.5);
    let read: Vec<Row> = r.iter().map(|x| ((x.0 - shift) * unit, x.1, x.2)).collect();
    close(fed(&r).read_in(shift, unit), defined(&read));
}

/// `u` and `v` are steps of the leaf's score; a row's loss changes along `v - u`
/// by `(v - u)(g + u h)` to first order.
#[test]
fn a_loss_change_and_its_slope_are_the_means_of_the_rows() {
    let r = rows(31, 0.4, 1.5);
    let s = fed(&r);
    let n: f64 = r.iter().map(|x| x.2).sum();
    let w2: f64 = r.iter().map(|x| x.2 * x.2).sum();
    for (v, u) in [(0.7, 0.0), (-1.2, 0.3), (0.25, -0.8)] {
        let mean = |f: &dyn Fn(&Row) -> f64| r.iter().map(|x| x.2 * f(x)).sum::<f64>() / n;
        near(
            s.loss_change(v, u, 0.0),
            mean(&|x| (v - u) * x.0 + (v * v - u * u) * x.1 / 2.0),
        );
        near(s.slope(v, u), mean(&|x| (v - u) * (x.0 + u * x.1)));
        for about in [0.0, 0.3, s.slope(v, u)] {
            let want = r
                .iter()
                .map(|x| (x.2 * ((v - u) * (x.0 + u * x.1) - about)).powi(2))
                .sum::<f64>()
                / w2;
            near(s.slope_scatter(v, u, about), want);
        }
        // The spread of `g + u h` about its weighted mean, under `w^2`.
        let mr = mean(&|x| x.0 + u * x.1);
        let want = r
            .iter()
            .map(|x| (x.2 * (x.0 + u * x.1 - mr)).powi(2))
            .sum::<f64>()
            / w2;
        near(s.scatter_at(u), want);
    }
}

#[test]
fn the_f_of_a_change_is_the_squared_mean_slope_over_its_variance() {
    let sides = [(rows(19, -0.4, 1.0), 0.6), (rows(12, 0.9, 2.0), -0.7)];
    for u in [0.0, 0.35, -1.1] {
        let fitted: Vec<_> = sides.iter().map(|(r, v)| (fed(r), *v)).collect();
        let w: f64 = sides.iter().flat_map(|s| &s.0).map(|x| x.2).sum();
        let w2: f64 = sides.iter().flat_map(|s| &s.0).map(|x| x.2 * x.2).sum();
        let d: Vec<(f64, f64)> = sides
            .iter()
            .flat_map(|(r, v)| r.iter().map(move |x| ((v - u) * (x.0 + u * x.1), x.2)))
            .collect();
        let mean = d.iter().map(|x| x.1 * x.0).sum::<f64>() / w;
        let n = w * w / w2;
        let var =
            d.iter().map(|x| (x.1 * (x.0 - mean)).powi(2)).sum::<f64>() / (w * w * (1.0 - 1.0 / n));
        let (got_mean, got_f) = GradHessStats::slope_f(&fitted, u).unwrap();
        near(got_mean, mean);
        near(got_f, mean * mean / var);
        // A side of no rows counts for nothing.
        let mut with_none = fitted.clone();
        with_none.insert(1, (GradHessStats::default(), 3.0));
        assert_eq!(
            GradHessStats::slope_f(&with_none, u),
            GradHessStats::slope_f(&fitted, u)
        );
    }
}

#[test]
fn a_change_has_no_f_without_two_effective_rows_or_a_finite_slope() {
    let one = fed(&[(1.0, 1.0, 2.0)]);
    assert_eq!(GradHessStats::slope_f(&[(one, 1.0)], 0.0), None);
    assert_eq!(GradHessStats::slope_f(&[], 0.0), None);
    let two = fed(&[(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]);
    // Two rows alike: the slope does not vary.
    assert_eq!(
        GradHessStats::slope_f(&[(two, 1.0)], 0.0),
        Some((1.0, f64::INFINITY))
    );
    assert_eq!(GradHessStats::slope_f(&[(two, f64::INFINITY)], 0.0), None);
    // Moments whose spread is no number are refused, not called certain.
    let odd = GradHessStats {
        g_mean2: f64::NAN,
        ..two
    };
    assert_eq!(GradHessStats::slope_f(&[(odd, 1.0)], 0.0), None);
}

#[test]
fn sides_as_one_law_pool_their_scatter_on_n_minus_k() {
    let groups = [rows(5, 0.1, 1.0), rows(9, 0.8, 0.5), rows(4, -0.3, 2.0)];
    for u in [0.0, -0.4] {
        let (mut s2, mut w, mut w2, mut k) = (0.0, 0.0, 0.0, 0.0);
        for g in &groups {
            let n: f64 = g.iter().map(|x| x.2).sum();
            let mean = g.iter().map(|x| x.2 * (x.0 + u * x.1)).sum::<f64>() / n;
            s2 += g
                .iter()
                .map(|x| (x.2 * (x.0 + u * x.1 - mean)).powi(2))
                .sum::<f64>();
            w += n;
            w2 += g.iter().map(|x| x.2 * x.2).sum::<f64>();
            k += 1.0;
        }
        let kish = w * w / w2;
        let mut sides: Vec<_> = groups.iter().map(|g| fed(g)).collect();
        sides.push(GradHessStats::default());
        let (n, var) = GradHessStats::one_law_var(&sides, u);
        near(n, kish);
        near(var, s2 / w2 / (1.0 - k / kish));
    }
    // As many effective rows as sides leave nothing to pool.
    let ones = [fed(&[(1.0, 1.0, 1.0)]), fed(&[(2.0, 1.0, 1.0)])];
    assert_eq!(GradHessStats::one_law_var(&ones, 0.0), (2.0, f64::INFINITY));
}

#[test]
fn a_summary_is_sound_only_with_finite_means_and_matching_weights() {
    let good = fed(&rows(6, 0.2, 1.0));
    assert!(good.is_valid() && GradHessStats::default().is_valid());
    assert!(fed_grad(&rows(6, 0.2, 1.0)).is_valid());
    assert!(GradStats::default().is_valid());
    let set = |i: usize, v: f64| {
        let mut f = fields(&good);
        f[i] = v;
        GradHessStats {
            n: f[0],
            w2: f[1],
            g_mean: f[2],
            h_mean: f[3],
            g_mean2: f[4],
            h_mean2: f[5],
            g_var2: f[6],
            h_var2: f[7],
            gh_cov2: f[8],
            up: f[9],
            down: f[10],
        }
    };
    // The weights and the variances are no less than 0.
    for i in [0, 1, 6, 7] {
        for v in [-1.0, f64::INFINITY, f64::NAN] {
            assert!(!set(i, v).is_valid(), "{i} {v}");
        }
    }
    for i in [2, 3, 4, 5, 8, 9, 10] {
        for v in [f64::INFINITY, f64::NAN] {
            assert!(!set(i, v).is_valid(), "{i} {v}");
        }
        assert!(set(i, -1.0).is_valid(), "{i}");
    }
    // Weights and squared weights are both none or both some.
    assert!(!set(0, 0.0).is_valid());
    assert!(!set(1, 0.0).is_valid());
    let g = fed_grad(&rows(6, 0.2, 1.0));
    assert!(
        !GradStats {
            g_mean: f64::NAN,
            ..g
        }
        .is_valid()
    );
    assert!(!GradStats { g_var2: -1.0, ..g }.is_valid());
}

#[test]
fn a_bin_of_gradients_gives_back_its_weight_and_hessians() {
    let r = rows(8, 0.2, 1.0);
    let g = fed_grad(&r);
    let n: f64 = r.iter().map(|x| x.2).sum();
    near(g.weight(), n);
    near(BinStats::weight(&fed(&r)), n);
    let full = g.full(0.3.into());
    assert_eq!((full.h_mean, full.h_mean2), (0.3, 0.3));
    assert_eq!((full.h_var2, full.gh_cov2), (0.0, 0.0));
    assert!(BinStats::is_valid(&fed(&r)));
    assert!(!BinStats::is_valid(&GradHessStats {
        n: 1.0,
        ..Default::default()
    }));
}

/// A score's move takes the same amount from every gradient where rows have one
/// Hessian, and leaves the spread alone.
#[test]
fn a_moved_bin_of_gradients_keeps_its_spread() {
    let mut s = fed_grad(&rows(9, 0.2, 1.0));
    let was = s;
    s.moved(ScoreMove { v: 9.0, g: -0.75 });
    assert_eq!(s.g_mean, was.g_mean - 0.75);
    assert_eq!(s.g_mean2, was.g_mean2 - 0.75);
    assert_eq!(s.g_var2, was.g_var2);
    assert_eq!((s.n, s.w2), (was.n, was.w2));
}

/// A move of each row by `v h` cannot make the spread negative.
#[test]
fn a_moved_spread_is_never_negative() {
    let mut s = GradHessStats {
        n: 2.0,
        w2: 2.0,
        g_var2: 1.0,
        h_var2: 1.0,
        gh_cov2: -1.0 - 1e-9,
        ..Default::default()
    };
    s.moved(ScoreMove { v: 1.0, g: 0.0 });
    assert_eq!(s.g_var2, 0.0);
}

/// A side of one effective row has no spread of its own to be tested with,
/// however far its value.
#[test]
fn one_effective_row_is_no_change() {
    let many = fed(&[
        (0.0, 1.0, 1.0),
        (0.1, 1.0, 1.0),
        (-0.1, 1.0, 1.0),
        (0.05, 1.0, 1.0),
    ]);
    let one = fed(&[(100.0, 1.0, 3.0)]);
    assert!(!one.differs(&many, 0.5));
    assert!(!many.differs(&one, 0.5));
    assert!(fed(&[(100.0, 1.0, 1.0), (100.1, 1.0, 1.0)]).differs(&many, 0.5));
}

/// Two constants differ or do not, whatever their rows' weights: here the two
/// together are fewer than two effective rows, which pools no variance.
#[test]
fn two_constants_are_told_apart_without_a_variance() {
    let heavy = fed(&[(1.0, 1.0, 10.0), (1.0, 1.0, 1.0)]);
    let light = |g: f64| fed(&[(g, 1.0, 1e-3), (g, 1.0, 1e-3)]);
    assert!(heavy.differs(&light(2.0), 0.5));
    assert!(light(2.0).differs(&heavy, 0.5));
    assert!(!heavy.differs(&light(1.0), 0.5));
}

/// A change needs both p values under the level: one equal to it is not under.
/// The levels here are the two tests' own p values, to the bit.
#[test]
fn a_p_value_at_the_level_is_no_change() {
    let unit = |g: &[f64]| fed(&g.iter().map(|&g| (g, 1.0, 1.0)).collect::<Vec<_>>());
    // The fewer rows nearly alike: the test of one law has the larger p.
    let a = unit(&[0.0, 0.25, 0.0, 0.25, 0.0]);
    let b = unit(&[
        1.5, -0.5, 2.0, 0.25, 3.0, 1.0, 0.75, -1.0, 2.5, 1.25, 0.5, 2.25,
    ]);
    let (n, var) = GradHessStats::one_law_var(&[a, b], 0.0);
    let t = (a.g_mean - b.g_mean) / (var * (1.0 / a.kish_n() + 1.0 / b.kish_n())).sqrt();
    let one = f_sf(t * t, 1.0, n - 2.0);
    assert!(!a.differs(&b, one));
    assert!(a.differs(&b, one.next_up()));
    // The fewer rows the noisier: Welch's has the larger p.
    let a = unit(&[4.0, -1.0, 3.5, 1.0]);
    let b = unit(&[
        0.0, 0.25, -0.25, 0.5, 0.0, 0.25, -0.5, 0.25, 0.0, -0.25, 0.5, 0.25,
    ]);
    let (na, nb) = (a.kish_n(), b.kish_n());
    let (va, vb) = (a.g_var() / na, b.g_var() / nb);
    let t = (a.g_mean - b.g_mean) / (va + vb).sqrt();
    let (sa, sb) = (va / (va + vb), vb / (va + vb));
    let df = 1.0 / (sa * sa / (na - 1.0) + sb * sb / (nb - 1.0));
    let welch = f_sf(t * t, 1.0, df);
    assert!(!a.differs(&b, welch));
    assert!(a.differs(&b, welch.next_up()));
}

/// A side of no rows is passed over before its step is read: one that is no
/// number changes nothing.
#[test]
fn an_empty_sides_step_is_never_read() {
    let two = fed(&[(1.0, 1.0, 1.0), (3.0, 1.0, 1.0)]);
    let want = GradHessStats::slope_f(&[(two, 1.0)], 0.0);
    assert!(want.is_some());
    let none = (GradHessStats::default(), f64::INFINITY);
    assert_eq!(GradHessStats::slope_f(&[none, (two, 1.0)], 0.0), want);
    assert_eq!(GradHessStats::slope_f(&[(two, 1.0), none], 0.0), want);
}

/// Weights so uneven that Kish's count rounds to 1 are one effective row, and
/// no variance is read from them.
#[test]
fn a_count_that_rounds_to_one_row_has_no_f() {
    let heavy = fed(&[(1.0, 1.0, 1.0)]);
    let light = fed(&[(5.0, 1.0, 1e-20)]);
    let n = (1.0 + 1e-20_f64) * (1.0 + 1e-20) / (1.0 + 1e-40);
    assert_eq!(n, 1.0);
    let sides = [(heavy, 1.0), (light, -1.0)];
    assert_eq!(GradHessStats::slope_f(&sides, 0.0), None);
}

/// F is infinite where the slope does not vary, a slope of 0 included.
#[test]
fn a_change_of_nothing_that_never_varies_has_an_infinite_f() {
    let two = fed(&[(1.0, 1.0, 1.0), (3.0, 1.0, 1.0)]);
    assert_eq!(
        GradHessStats::slope_f(&[(two, 0.5)], 0.5),
        Some((0.0, f64::INFINITY))
    );
}
