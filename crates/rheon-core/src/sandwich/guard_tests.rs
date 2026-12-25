//! Which rows the fold takes: a row with an argument out of range, or one
//! that would carry some diagonal past `f64`, only ages every sum (it
//! "teaches nothing"); any other row is folded, at sums however large.

use super::*;

/// The sandwich after a row that must teach nothing is the one aged.
fn refused(s: &Sandwich, f: impl Fn(&mut Sandwich), lam: f64, what: &str) {
    let mut got = s.clone();
    f(&mut got);
    let mut want = s.clone();
    want.age(lam);
    assert_eq!(got, want, "{what}");
}

fn taken(s: &Sandwich, f: impl Fn(&mut Sandwich), lam: f64, what: &str) -> Sandwich {
    let mut got = s.clone();
    f(&mut got);
    let mut aged = s.clone();
    aged.age(lam);
    assert_ne!(got, aged, "{what}");
    assert!(
        got.bread
            .iter()
            .chain(&got.meat)
            .chain(got.variants.iter().flat_map(|v| &v.meat_hc2))
            .all(|v| v.is_finite()),
        "{what}"
    );
    got
}

fn all_members(cover: bool) -> Sandwich {
    let types = [RobustSeType::Hc0, RobustSeType::Hc2, RobustSeType::Cluster];
    let s = Sandwich::with_types(1, false, 1, &types);
    if cover { s.with_cover() } else { s }
}

/// Each argument out of range, alone, teaches nothing; a bread weight of 0
/// is in range.
#[test]
fn a_row_with_an_argument_out_of_range_only_ages() {
    for cover in [false, true] {
        let mut s = all_members(cover);
        for i in 0..4 {
            s.update_scored(&[1.0 + f64::from(i)], 0.5, 1.0, 0.9, 1.0, 1.0);
        }
        let lam = 0.9;
        for (what, x, e, bread_w, w) in [
            ("bread weight NaN", vec![2.0], 0.5, f64::NAN, 1.0),
            ("bread weight inf", vec![2.0], 0.5, f64::INFINITY, 1.0),
            ("bread weight below 0", vec![2.0], 0.5, -1.0, 1.0),
            ("weight 0", vec![2.0], 0.5, 1.0, 0.0),
            ("weight below 0", vec![2.0], 0.5, 1.0, -1.0),
            ("weight NaN", vec![2.0], 0.5, 1.0, f64::NAN),
            ("too few features", vec![], 0.5, 1.0, 1.0),
            ("too many features", vec![2.0, 1.0], 0.5, 1.0, 1.0),
            ("a feature NaN", vec![f64::NAN], 0.5, 1.0, 1.0),
            ("a feature inf", vec![f64::INFINITY], 0.5, 1.0, 1.0),
        ] {
            refused(
                &s,
                |s| s.update_scored(&x, e, bread_w, lam, w, 1.0),
                lam,
                what,
            );
        }
        if !cover {
            refused(
                &s,
                |s| s.update_scored(&[2.0], f64::NAN, 1.0, lam, 1.0, 1.0),
                lam,
                "no residual and no cover",
            );
        }
        let got = taken(
            &s,
            |s| s.update_scored(&[2.0], 0.5, 0.0, lam, 1.0, 1.0),
            lam,
            "a bread weight of 0",
        );
        assert_ne!(got.meat, {
            let mut a = s.clone();
            a.age(lam);
            a.meat
        });
        // An inflation that is not finite, or below 1, only ages the hc2
        // meat.
        for infl in [f64::NAN, f64::INFINITY, 0.999] {
            let got = taken(
                &s,
                |s| s.update_scored(&[2.0], 0.5, 1.0, lam, 1.0, infl),
                lam,
                "inflation",
            );
            let (v, before) = (got.variants.as_ref().unwrap(), s.variants.as_ref().unwrap());
            assert_eq!(v.meat_folded, before.meat_folded, "{infl}");
            for (a, b) in v.meat_hc2.iter().zip(&before.meat_hc2) {
                assert_eq!(*a, b * (lam * lam), "{infl}");
            }
        }
    }
}

/// The bread and the meat are each held to their own diagonals after the
/// row, as its decay leaves them.
#[test]
fn a_row_past_f64_in_the_bread_or_the_meat_only_ages() {
    let fresh = Sandwich::new(1, false, 0);
    let fold = |x: f64, e: f64, bread_w: f64, lam: f64, w: f64| {
        move |s: &mut Sandwich| s.update_scored(&[x], e, bread_w, lam, w, 1.0)
    };
    // The bread alone reaches the top.
    let big = taken(&fresh, fold(1e154, 0.0, 1.0, 1.0, 1.0), 1.0, "bread 1e308");
    refused(&big, fold(1e154, 0.0, 1.0, 1.0, 1.0), 1.0, "bread 2e308");
    let kept = taken(&big, fold(1e154, 0.0, 1.0, 0.5, 1.0), 0.5, "bread decayed");
    assert_eq!(kept.bread[0], 1e154 * 1e154 * 0.5 + 1e154 * 1e154);
    // The meat alone.
    let big = taken(&fresh, fold(1.0, 1e154, 1.0, 1.0, 1.0), 1.0, "meat 1e308");
    refused(&big, fold(1.0, 1e154, 1.0, 1.0, 1.0), 1.0, "meat 2e308");
    let kept = taken(&big, fold(1.0, 1e154, 1.0, 0.5, 1.0), 0.5, "meat decayed");
    assert_eq!(kept.meat[0], 1e154 * 1e154 * 0.25 + 1e154 * 1e154);
    // Large sums whose product would pass `f64` are folded.
    let big = taken(&fresh, fold(1e100, 1.0, 1.0, 1.0, 1.0), 1.0, "1e200");
    let twice = taken(&big, fold(1e100, 1.0, 1.0, 1.0, 1.0), 1.0, "2e200");
    assert_eq!(twice.bread[0], 2e100 * 1e100);
    assert_eq!(twice.meat[0], 2e100 * 1e100);
    // The bread's term is `w bread_w x²`: 4 · ¼ · 1e308, though `w x²` is
    // past the top.
    taken(&fresh, fold(1e154, 0.0, 0.25, 1.0, 4.0), 1.0, "w bread_w");
    refused(&fresh, fold(1e154, 0.0, 0.5, 1.0, 4.0), 1.0, "2e308 term");
}

/// The cluster's sums are held to their own diagonals: the closed sum and
/// the open cluster's score after the row, both at their decays.
#[test]
fn a_row_past_f64_in_a_cluster_sum_only_ages() {
    let fresh = Sandwich::with_types(1, false, 0, &[RobustSeType::Cluster]);
    let row =
        |e: f64, lam: f64| move |s: &mut Sandwich| s.update_scored(&[1.0], e, 1.0, lam, 1.0, 1.0);
    let open = |s: &Sandwich| s.more().unwrap().cluster.as_ref().unwrap().open[0];
    let closed = |s: &Sandwich| s.more().unwrap().cluster.as_ref().unwrap().closed[0];
    // Three rows of one sign: the open score is three times each, its square
    // nine times, where the meat's three squares are far under the top.
    let mut s = fresh.clone();
    for _ in 0..3 {
        s = taken(&s, row(4e153, 1.0), 1.0, "a row of the cluster");
    }
    refused(&s, row(4e153, 1.0), 1.0, "open squared past f64");
    let halved = taken(&s, row(4e153, 0.5), 0.5, "open decayed");
    assert_eq!(open(&halved), open(&s) * 0.5 + 4e153);
    // A closed cluster beside the next rows.
    let o = open(&s);
    s.close_cluster();
    assert_eq!(closed(&s), o * o);
    refused(&s, row(9e153, 1.0), 1.0, "closed + open squared past f64");
    let next = taken(&s, row(9e153, 0.5), 0.5, "closed decayed");
    assert_eq!(closed(&next), closed(&s) * 0.25);
    assert_eq!(open(&next), 9e153);
    // Sums far under the top whose product would pass it.
    let mut s = taken(&fresh, row(1e100, 1.0), 1.0, "1e100");
    s.close_cluster();
    let both = taken(&s, row(1e100, 1.0), 1.0, "closed 1e200 and open 1e100");
    assert_eq!((closed(&both), open(&both)), (1e200, 1e100));
}

/// The `hc2` meat is held to its own diagonals, its score the row's over its
/// inflation. No folded sum can exceed the plain meat's, so the state here
/// is a restored one.
#[test]
fn a_row_past_f64_in_the_hc2_meat_only_ages() {
    let fresh = Sandwich::with_types(1, false, 0, &[RobustSeType::Hc2]);
    let row =
        |e: f64, infl: f64| move |s: &mut Sandwich| s.update_inflated(&[1.0], e, 1.0, 1.0, infl);
    let mut s = taken(&fresh, row(1.0, 1.0), 1.0, "one row");
    let v = s.variants.as_mut().unwrap();
    v.meat_hc2[0] = 1.7e308;
    refused(&s, row(4e153, 1.0), 1.0, "past f64");
    let got = taken(&s, row(4e153, 2.0), 1.0, "halved score");
    let hc2 = got.variants.as_ref().unwrap().meat_hc2[0];
    assert_eq!(hc2, 1.7e308 + 2e153 * 2e153);
    // Large sums whose product would pass `f64` are folded.
    let s = taken(&fresh, row(1e100, 1.0), 1.0, "1e200");
    let twice = taken(&s, row(1e100, 1.0), 1.0, "2e200");
    let hc2 = twice.variants.as_ref().unwrap().meat_hc2[0];
    assert_eq!(hc2, 2e100 * 1e100);
}

/// Each member's check reads the diagonal of the feature it is for, after the
/// step's decay: here the second feature's, the only one past `f64`.
#[test]
fn a_member_is_held_to_each_features_diagonal_after_the_decay() {
    let types = [RobustSeType::Hc2, RobustSeType::Cluster];
    let row =
        |lam: f64| move |s: &mut Sandwich| s.update_inflated(&[1.0, 4e153], 1.0, lam, 1.0, 1.0);
    for member in [0, 1] {
        let mut s = Sandwich::with_types(2, false, 0, &types);
        s = taken(
            &s,
            |s| s.update_inflated(&[1.0, 1.0], 1.0, 1.0, 1.0, 1.0),
            1.0,
            "one",
        );
        let v = s.variants.as_mut().unwrap();
        if member == 0 {
            v.meat_hc2[3] = 1.7e308;
        } else {
            v.more.as_mut().unwrap().cluster.as_mut().unwrap().closed[3] = 1.7e308;
        }
        refused(&s, row(1.0), 1.0, "the second diagonal past f64");
        let got = taken(&s, row(0.5), 0.5, "the decayed diagonal");
        let v = got.variants.as_ref().unwrap();
        let big = if member == 0 {
            v.meat_hc2[3]
        } else {
            v.more.as_ref().unwrap().cluster.as_ref().unwrap().closed[3]
        };
        let want = if member == 0 {
            1.7e308 * 0.25 + 4e153 * 4e153
        } else {
            1.7e308 * 0.25
        };
        assert_eq!(big, want, "{member}");
    }
}

/// Under a window, a coefficient's variance that is not a number stays one:
/// Bartlett's, the floor, does not stand in for it. The window's meat here
/// overflows where Bartlett's does not (a restored state), and moving the
/// intercept to the features' own units then takes `inf - inf`.
#[test]
fn a_windows_variance_that_is_not_a_number_is_not_floored_away() {
    let lags = 4;
    let mut s = Sandwich::new(1, true, lags).with_kernel(crate::LagKernel {
        kernel: crate::HacKernel::Truncated,
        horizon: 2,
    });
    s.origin = vec![-5.0];
    s.bread = vec![20.0, 1.0, 1.0, 20.0];
    s.meat = vec![1e307, 0.0, 0.0, 1e307];
    s.gammas[0] = vec![0.89e308, 0.0, 0.0, 0.89e308];
    let mut bartlett = s.clone();
    bartlett.kernel = None;
    let bart = bartlett.standard_errors(&[0], true).unwrap();
    assert!(bart.iter().all(|v| v.is_finite()), "{bart:?}");
    let mut sc = CovScratch::default();
    s.floored_covariance(&mut sc, &[0], None).unwrap();
    assert!(sc.outs[4].is_nan(), "{:?}", sc.outs);
    assert!(sc.out[0].is_nan(), "a NaN variance floored: {:?}", sc.out);
    assert_eq!(s.standard_errors(&[0], true), None);
}

/// A bread with an infinite diagonal entry does not factorize, so there is no
/// statistic, of a coefficient the entry is not among either (a restored
/// state: no fold leaves one).
#[test]
fn an_infinite_bread_gives_no_statistic() {
    let mut s = Sandwich::new(2, false, 2).with_kernel(crate::LagKernel {
        kernel: crate::HacKernel::Truncated,
        horizon: 1,
    });
    s.bread = vec![4.0, 1.0, 1.0, 4.0];
    s.meat = vec![1.0, 0.0, 0.0, 1.0];
    assert!(s.wald(&[0, 1], true, &[0], &[1.0]).is_some());
    s.bread[3] = f64::INFINITY;
    for hac in [true, false] {
        assert_eq!(s.wald(&[0, 1], hac, &[0], &[1.0]), None, "{hac}");
    }
}

/// A windowed test statistic is none where a tested coefficient's variance is
/// not a finite number above 0, in whichever place among those tested: one
/// past `f64` here, and one below 0 (restored states).
#[test]
fn a_tested_variance_that_is_not_finite_and_above_0_gives_no_statistic() {
    let mut s = Sandwich::new(3, false, 2).with_kernel(crate::LagKernel {
        kernel: crate::HacKernel::Truncated,
        horizon: 1,
    });
    s.bread = vec![1e-5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    s.meat = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let picks: [&[usize]; 6] = [&[0], &[0, 1], &[1, 0], &[0, 1, 2], &[1, 0, 2], &[1, 2, 0]];
    let read =
        |s: &Sandwich, pick: &[usize]| s.wald(&[0, 1, 2], true, pick, &vec![1.0; pick.len()]);
    for pick in picks {
        assert!(read(&s, pick).is_some(), "{pick:?}");
    }
    s.meat[0] = 1e300;
    for pick in picks {
        assert_eq!(read(&s, pick), None, "past f64: {pick:?}");
    }
    s.meat[0] = -1.0;
    assert_eq!(read(&s, &[0]), None, "below 0");
}

/// A windowed test of more picks than the stack form holds, each of one
/// coefficient again, goes to the general form, whose picked covariance is
/// singular: no statistic. One row, so every entry of it is exactly 4 (the
/// bread is 1 and the residual 2) and the second pivot exactly 0, on every CPU.
#[test]
fn a_windowed_test_of_nine_picks_of_one_coefficient_gives_no_statistic() {
    let mut s = Sandwich::new(1, false, 2).with_kernel(crate::LagKernel {
        kernel: crate::HacKernel::Truncated,
        horizon: 1,
    });
    s.update(&[1.0], 2.0, 1.0, 1.0);
    assert_eq!(s.wald(&[0], true, &[0], &[1.0]), Some(0.25));
    assert_eq!(s.wald(&[0], true, &[0; 9], &[1.0; 9]), None);
}
