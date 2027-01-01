//! What a restored sandwich must hold, the words that name its members, the
//! bytes it reserves, and the settings it reports.

use super::*;
use crate::{ClockKernel, ClockLags, HacKernel, LagKernel};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

const ALL: [RobustSeType; 3] = [RobustSeType::Hc0, RobustSeType::Hc2, RobustSeType::Cluster];
const TAU: f64 = 0.3;

/// A quantile fit's sandwich with every member, its lags full and two
/// clusters closed.
fn full() -> Sandwich {
    let mut s = Sandwich::with_types(2, true, 2, &ALL)
        .with_quantile(TAU)
        .with_cover()
        .with_weight_sum();
    let mut st = 8u64;
    for t in 0..80 {
        let x = [2.0 + lcg(&mut st), lcg(&mut st)];
        let e = lcg(&mut st);
        s.update_quantile(&x, e, x[0] + e, 0.99, 1.0);
        if t % 13 == 12 {
            s.close_cluster();
        }
    }
    s
}

fn holds(s: &Sandwich) -> bool {
    s.has_shape_full(2, true, 2, Some(&ALL), Some(TAU))
}

fn variants(s: &mut Sandwich) -> &mut SandwichVariants {
    s.variants.as_mut().unwrap()
}

fn cluster(s: &mut Sandwich) -> &mut ClusterMeat {
    variants(s).more.as_mut().unwrap().cluster.as_mut().unwrap()
}

fn density(s: &mut Sandwich) -> &mut QuantileDensity {
    variants(s).more.as_mut().unwrap().density.as_mut().unwrap()
}

/// Each sum of each member, broken one at a time, is refused.
#[test]
fn each_member_of_a_restored_sandwich_is_checked_alone() {
    let s = full();
    assert!(holds(&s));
    type Edit<'a> = (&'a str, &'a dyn Fn(&mut Sandwich));
    let broken: [Edit; 27] = [
        ("hc2 short", &|s| {
            variants(s).meat_hc2.pop();
        }),
        ("hc2 long", &|s| variants(s).meat_hc2.push(0.0)),
        ("hc2 NaN", &|s| variants(s).meat_hc2[4] = f64::NAN),
        ("hc2 inf", &|s| variants(s).meat_hc2[8] = f64::INFINITY),
        ("closed short", &|s| {
            cluster(s).closed.pop();
        }),
        ("closed long", &|s| cluster(s).closed.push(0.0)),
        ("open short", &|s| {
            cluster(s).open.pop();
        }),
        ("open long", &|s| cluster(s).open.push(0.0)),
        ("closed NaN", &|s| cluster(s).closed[5] = f64::NAN),
        ("open inf", &|s| cluster(s).open[2] = f64::INFINITY),
        ("no cluster", &|s| {
            variants(s).more.as_mut().unwrap().cluster = None;
        }),
        ("no density", &|s| {
            variants(s).more.as_mut().unwrap().density = None;
        }),
        ("another level", &|s| density(s).tau = 0.4),
        ("kde", &|s| density(s).kde = f64::NAN),
        ("kde_w", &|s| density(s).kde_w = f64::INFINITY),
        ("w", &|s| density(s).w = f64::NAN),
        ("w2", &|s| density(s).w2 = f64::NAN),
        ("y_mean", &|s| density(s).y_mean = f64::NAN),
        ("y_ss", &|s| density(s).y_ss = f64::NAN),
        ("positive sketch", &|s| density(s).pos.age(1e6)),
        ("negative sketch", &|s| density(s).neg.age(1e6)),
        ("cover all", &|s| s.cover.as_mut().unwrap().all = -1.0),
        ("cover ready", &|s| {
            s.cover.as_mut().unwrap().ready = f64::NAN
        }),
        ("cover hc2", &|s| s.cover.as_mut().unwrap().hc2 = -1.0),
        ("cover w", &|s| s.cover.as_mut().unwrap().w = Some(-1.0)),
        ("cover w inf", &|s| {
            s.cover.as_mut().unwrap().w = Some(f64::INFINITY);
        }),
        ("no members", &|s| s.variants = None),
    ];
    for (what, edit) in broken {
        let mut t = s.clone();
        edit(&mut t);
        assert!(!holds(&t), "{what}");
    }
    // A cover of 0s and one without a weight sum both hold.
    let mut t = s.clone();
    *t.cover.as_mut().unwrap() = Cover::default();
    assert!(holds(&t));
    t.cover = None;
    assert!(holds(&t));
}

/// The members a restored sandwich keeps are the ones asked for, no more and
/// no fewer: `hc2`, the cluster sums, the density's level.
#[test]
fn a_restored_sandwich_keeps_exactly_the_members_asked_for() {
    let types = |hc2: bool, cluster: bool| {
        let mut v = vec![RobustSeType::Hc0];
        if hc2 {
            v.push(RobustSeType::Hc2);
        }
        if cluster {
            v.push(RobustSeType::Cluster);
        }
        v
    };
    for kept_hc2 in [false, true] {
        for kept_cluster in [false, true] {
            for kept_tau in [None, Some(TAU)] {
                let mut s = Sandwich::with_types(2, true, 0, &types(kept_hc2, kept_cluster));
                if let Some(t) = kept_tau {
                    s = s.with_quantile(t);
                }
                assert_eq!(s.is_quantile(), kept_tau.is_some());
                for hc2 in [false, true] {
                    for cluster in [false, true] {
                        for tau in [None, Some(TAU), Some(0.5)] {
                            let want =
                                hc2 == kept_hc2 && cluster == kept_cluster && tau == kept_tau;
                            let got = s.has_shape_full(2, true, 0, Some(&types(hc2, cluster)), tau);
                            assert_eq!(
                                got, want,
                                "kept {kept_hc2} {kept_cluster} {kept_tau:?}, asked {hc2} {cluster} {tau:?}"
                            );
                        }
                    }
                }
            }
        }
    }
    // A member sum that asks for nothing: empty members, or a folded count
    // of an `hc2` meat that is not kept.
    let mut s = Sandwich::with_types(2, true, 0, &[RobustSeType::Cluster]);
    assert!(s.has_shape_full(2, true, 0, Some(&[RobustSeType::Cluster]), None));
    variants(&mut s).meat_folded = 1;
    assert!(!s.has_shape_full(2, true, 0, Some(&[RobustSeType::Cluster]), None));
    let mut s = Sandwich::new(2, true, 0);
    s.variants = Some(SandwichVariants::new(3, false));
    assert!(!s.has_shape(2, true, 0), "a member set with no member");
    s.variants = Some(SandwichVariants {
        meat_hc2: Vec::new(),
        meat_folded: 0,
        more: Some(Box::new(SandwichMore {
            cluster: None,
            density: None,
        })),
    });
    assert!(!s.has_shape(2, true, 0), "a `more` that holds nothing");
    // `has_shape` asks for `hc0` alone.
    assert!(Sandwich::new(2, true, 1).has_shape(2, true, 1));
    assert!(!Sandwich::with_types(2, true, 1, &ALL).has_shape(2, true, 1));
    assert!(Sandwich::with_types(2, true, 1, &ALL).has_shape_with_types(2, true, 1, Some(&ALL)));
    assert!(!Sandwich::with_types(2, true, 1, &ALL).has_shape_with_types(2, true, 1, None));
}

/// Each variant is named by one word, read back as it, and no other word is
/// one.
#[test]
fn each_robust_estimator_is_named_by_the_word_a_spec_spells() {
    for (kind, word) in [
        (RobustSeType::Hc0, "hc0"),
        (RobustSeType::Hc2, "hc2"),
        (RobustSeType::Cluster, "cluster"),
    ] {
        assert_eq!(kind.name(), word);
        assert_eq!(RobustSeType::from_name(word), Some(kind));
    }
    for word in ["", "hc1", "hc3", "HC0", "clusters"] {
        assert_eq!(RobustSeType::from_name(word), None, "{word}");
    }
}

/// The bytes a sandwich reserves are its numbers, eight bytes each, once its
/// lags are full and every member it keeps is made.
#[test]
fn the_state_bytes_are_the_numbers_held() {
    for (k, intercept, lags) in [(1, true, 0), (3, true, 2), (4, false, 5)] {
        for types in [
            None,
            Some(vec![RobustSeType::Hc0]),
            Some(vec![RobustSeType::Hc2]),
            Some(vec![RobustSeType::Cluster]),
            Some(ALL.to_vec()),
        ] {
            let mut s = Sandwich::with_types(k, intercept, lags, types.as_deref().unwrap_or(&[]));
            let mut st = 4u64;
            for _ in 0..lags + 3 {
                let x: Vec<f64> = (0..k).map(|_| lcg(&mut st)).collect();
                s.update(&x, lcg(&mut st), 1.0, 1.0);
            }
            let mut n = s.bread.len() + s.meat.len();
            n += s.gammas.iter().map(Vec::len).sum::<usize>();
            n += s.ring.iter().map(Vec::len).sum::<usize>();
            if let Some(v) = &s.variants {
                n += v.meat_hc2.len();
                if let Some(c) = v.more.as_ref().and_then(|m| m.cluster.as_ref()) {
                    n += c.closed.len() + c.open.len();
                }
            }
            let got = Sandwich::state_bytes(k, intercept, lags, types.as_deref());
            assert_eq!(got, 8 * n as u64, "{k} {intercept} {lags} {types:?}");
        }
    }
}

/// The density's bound covers what its two sketches hold after residuals
/// across many octaves, and is finite.
#[test]
fn the_quantile_densitys_bytes_bound_what_it_holds() {
    let mut s = Sandwich::new(1, true, 0).with_quantile(0.5);
    let mut st = 2u64;
    for i in 0..4000 {
        let e = lcg(&mut st) * 2f64.powi((i % 60) - 30);
        s.update_quantile(&[lcg(&mut st)], e, e, 1.0, 1.0);
    }
    let q = density(&mut s);
    // Two sketches of the buckets they hold, their pointers, levels and sums.
    let held = rmp_serde::to_vec(q).unwrap().len() as u64;
    let bound = Sandwich::quantile_density_bytes();
    assert!(bound >= held, "{bound} bytes against {held} saved");
    assert!(bound <= 1 << 20, "{bound}");
    // Each sketch holds at most `2·64·4` buckets of the band beside the two
    // octaves of 64 its levels span, and the density its seven sums. This is
    // the worst case the sketches' band allows, the bound's own count: the
    // saved bytes above are what checks it.
    let at_most = 2 * (2 * 64 * 4 + 2 * 64) * 8 + 7 * 8;
    assert!(bound >= at_most, "{bound} against {at_most}");
}

/// The lags, the windows and the clock a sandwich was made with are what it
/// reports, and only a restored sandwich of the same settings fits.
#[test]
fn a_sandwich_reports_the_lags_and_windows_it_was_made_with() {
    let trunc = LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 3,
    };
    let rows = Sandwich::new(2, true, 6).with_kernel(trunc);
    let ring = || ClockLags::Ring(ClockKernel::new(4.0, None, 3, true, u64::MAX));
    let clock = Sandwich::new(2, true, 0).with_clock(ring());
    let windowed = Sandwich::new(2, true, 0)
        .with_clock(ring())
        .with_kernel(trunc);
    let plain = Sandwich::new(2, true, 3);
    assert_eq!(plain.lags(), 3);
    assert_eq!(rows.lags(), 6);
    assert_eq!(rows.kernel(), Some(trunc));
    assert_eq!(plain.kernel(), None);
    assert_eq!(windowed.kernel(), None, "the clock keeps the window");
    assert_eq!(rows.clock_window(), None);
    assert_eq!(clock.clock_window(), None);
    assert_eq!(windowed.clock_window(), Some(HacKernel::Truncated));
    for (s, want) in [
        (&plain, false),
        (&rows, true),
        (&clock, false),
        (&windowed, true),
    ] {
        assert_eq!(s.windowed(), want, "{s:?}");
    }
    assert!(plain.clock().is_none() && rows.clock().is_none());
    assert!(clock.clock().is_some());
    // A restored sandwich fits one of its own settings, not another.
    for a in [&plain, &rows, &clock, &windowed] {
        assert!(a.clock_fits(a), "{a:?}");
        assert!(a.clock_fits(&a.emptied()), "{a:?}");
    }
    for (a, b) in [(&plain, &clock), (&clock, &windowed), (&plain, &rows)] {
        assert!(!a.clock_fits(b) && !b.clock_fits(a), "{a:?} {b:?}");
    }
    let other = Sandwich::new(2, true, 0).with_clock(ClockLags::Ring(ClockKernel::new(
        5.0,
        None,
        3,
        true,
        u64::MAX,
    )));
    assert!(!clock.clock_fits(&other), "another bandwidth");
}

/// The cluster meat is `closed + s s'`, from the first row, whether that row
/// is in the open cluster or in one closed since; before any, there is none.
#[test]
fn the_cluster_meat_is_read_from_its_first_row() {
    let mut s = Sandwich::with_types(1, false, 0, &[RobustSeType::Cluster]);
    let meat = |s: &Sandwich| s.more().unwrap().cluster.as_ref().unwrap().meat();
    assert_eq!(meat(&s), None);
    s.update(&[2.0], 0.5, 1.0, 1.0);
    assert_eq!(meat(&s), Some(vec![1.0]), "the open cluster alone");
    s.close_cluster();
    assert_eq!(meat(&s), Some(vec![1.0]), "the closed one alone");
    s.update(&[2.0], 1.0, 1.0, 1.0);
    assert_eq!(meat(&s), Some(vec![5.0]), "both");
}

/// Closing a cluster whose squared score sum would pass `f64` on some
/// diagonal drops it, leaving the closed sum finite and the count; else it
/// adds `s s'` and counts it. No folded row can reach that state (the row's
/// own check refuses it first): a restored one can.
#[test]
fn closing_a_cluster_past_f64_drops_it() {
    let mut c = ClusterMeat::new(2);
    c.closed = vec![1.0, 1e154, 1e154, 1.4e308];
    c.open = vec![1.0, 1e154];
    c.open_rows = 3;
    c.clusters = 4;
    let before = c.closed.clone();
    c.close();
    assert_eq!(c.closed, before, "1.4e308 + 1e308 is past f64");
    assert_eq!(
        (c.clusters, c.open_rows, c.open.clone()),
        (4, 0, vec![0.0; 2])
    );
    // Sums far under `f64`'s top whose product would pass it are kept.
    c.closed = vec![1e200, 0.0, 0.0, 1e200];
    c.open = vec![1e100, 1e100];
    c.open_rows = 1;
    c.close();
    assert_eq!(c.closed, vec![2e200, 1e200, 1e200, 2e200]);
    assert_eq!((c.clusters, c.open_rows), (5, 0));
    // No open row, nothing to close.
    c.close();
    assert_eq!(c.clusters, 5);
}

/// A penalty that is not one entry a coefficient reads nothing.
#[test]
fn a_penalty_of_the_wrong_length_reads_nothing() {
    let mut s = Sandwich::new(2, true, 0);
    let mut st = 6u64;
    for _ in 0..30 {
        s.update(&[lcg(&mut st), lcg(&mut st)], lcg(&mut st), 1.0, 1.0);
    }
    for pen in [vec![1.0; 2], vec![1.0; 4], vec![]] {
        assert_eq!(
            s.standard_errors_penalized(&[0, 1], false, Some((&pen).into())),
            None
        );
        assert_eq!(
            s.standard_errors_penalized(&[0, 1], true, Some((&pen).into())),
            None
        );
        assert_eq!(
            s.standard_errors_both(&[0, 1], true, Some((&pen).into())),
            (None, None)
        );
    }
    assert!(
        s.standard_errors_penalized(&[0, 1], false, Some((&[1.0; 3]).into()))
            .is_some()
    );
}

/// The kernel has no bandwidth where the scale is not above 0 (a target with
/// no spread, or residuals with none) or is not finite, and then a row adds
/// no kernel term.
#[test]
fn a_scale_that_is_not_a_positive_number_gives_no_bandwidth() {
    let fed = |y: &dyn Fn(usize) -> f64, e: &dyn Fn(usize) -> f64| {
        let mut q = QuantileDensity::new(0.5);
        for i in 0..200 {
            q.fold(e(i), y(i), 1.0, 1.0);
        }
        q
    };
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
    let spread = fed(&|i| f64::from((i % 7) as u32), &|i| sign(i) * 0.5);
    assert!(spread.bandwidth().is_some_and(|h| h > 0.0 && h.is_finite()));
    assert!(spread.kde_w > 0.0);
    let flat = fed(&|_| 3.0, &|i| sign(i) * 0.5);
    assert_eq!(flat.bandwidth(), None, "a target with no spread");
    assert_eq!((flat.kde, flat.kde_w), (0.0, 0.0));
    let huge = fed(&|i| sign(i) * 1e200, &|i| sign(i) * 1e308);
    assert_eq!(huge.bandwidth(), None, "a scale past f64");
    assert_eq!((huge.kde, huge.kde_w), (0.0, 0.0));
}

/// A kernel term that would carry the density's sum past `f64` is left out,
/// its weight with it; any other is added, however large the sum and the term.
/// Residuals about 1e-300 give a bandwidth that size, so a residual of 0 has
/// a term about 1e299.
#[test]
fn a_kernel_term_past_f64_is_left_out() {
    let mut q = QuantileDensity::new(0.5);
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
    for i in 0..200 {
        q.fold(sign(i) * 1e-300, f64::from((i % 7) as u32), 1.0, 1.0);
    }
    let h = q.bandwidth().unwrap();
    assert!(h < 1e-299, "{h}");
    // A large sum and a large term: their sum is a number, their product is
    // not.
    let mut large = q.clone();
    large.kde = 1e100;
    let before = large.kde_w;
    large.fold(0.0, 3.0, 1.0, 1.0);
    let t = 0.75 / large.bandwidth().unwrap();
    assert!(t > 1e298 && large.kde == 1e100 + t, "{t} {}", large.kde);
    assert_eq!(large.kde_w, before + 1.0);
    // Past `f64`: left out.
    let mut full = q.clone();
    full.kde = f64::MAX;
    full.fold(0.0, 3.0, 1.0, 1.0);
    assert_eq!((full.kde, full.kde_w), (f64::MAX, before));
}

/// A quantile fit whose residuals all lie outside the kernel has a bandwidth
/// and no term above 0: it reads no density, and so no covariance.
#[test]
fn residuals_all_outside_the_kernel_leave_no_covariance() {
    let mut s = Sandwich::new(1, true, 0).with_quantile(0.5);
    let mut st = 9u64;
    for i in 0..200 {
        let e = if i % 2 == 0 { 10.0 } else { -10.0 };
        s.update_quantile(&[lcg(&mut st)], e, lcg(&mut st), 1.0, 1.0);
    }
    let q = density(&mut s);
    assert!(q.bandwidth().is_some_and(|h| h < 5.0));
    assert!(q.kde == 0.0 && q.kde_w > 0.0);
    assert_eq!(q.density(), None);
    assert_eq!(s.covariance(&[0], false), None);
    assert_eq!(s.standard_errors(&[0], false), None);
}

/// A residual of 0 counts below the quantile: its score is `τ - 1`, as
/// `ψ = τ - 1{e <= 0}`.
#[test]
fn a_quantile_rows_residual_of_0_scores_as_one_below() {
    for (e, psi) in [(0.0, -0.75), (1e-9, 0.25), (-1e-9, -0.75)] {
        let mut s = Sandwich::new(1, false, 0).with_quantile(0.25);
        s.update_quantile(&[2.0], e, 1.0, 1.0, 1.0);
        assert_eq!(s.meat, vec![4.0 * psi * psi], "{e}");
    }
}

/// The lag part on the clock is reached mutably where there is one.
#[test]
fn the_lag_part_on_the_clock_is_reached_mutably() {
    let ring = ClockLags::Ring(ClockKernel::new(4.0, None, 2, true, u64::MAX));
    let mut s = Sandwich::new(1, true, 0).with_clock(ring.clone());
    let kernel = s.clock_mut().and_then(ClockLags::ring_mut).expect("a ring");
    kernel.set_cap(123_456);
    assert_eq!(
        s.clock().and_then(ClockLags::ring).unwrap().cap_bytes(),
        123_456
    );
    assert!(Sandwich::new(1, true, 2).clock_mut().is_none());
}

/// Every read of a covariance leaves its buffers with the thread below
/// `KEPT_ORDER` coefficients, the intercept counted, and releases them at it.
#[test]
fn every_read_releases_its_buffers_at_the_order_and_keeps_them_below() {
    use crate::solve::KEPT_ORDER;
    let kept = || {
        let sc = COV.take();
        let kept = sc
            .as_ref()
            .is_some_and(|sc| !sc.solves.is_empty() || sc.bread.capacity() > 0);
        COV.set(sc);
        kept
    };
    let folded = |k: usize, intercept: bool| {
        let types = [RobustSeType::Hc0, RobustSeType::Cluster];
        let mut s = Sandwich::with_types(k, intercept, 1, &types);
        let mut st = 3u64;
        for _ in 0..k + 10 {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut st)).collect();
            s.update(&x, lcg(&mut st), 1.0, 1.0);
        }
        s
    };
    type Read = fn(&Sandwich, &[usize]);
    let reads: [(&str, Read); 6] = [
        ("covariance_of", |s, idx| {
            assert!(s.covariance_of(idx, RobustSeType::Cluster).is_some());
        }),
        ("penalized", |s, idx| {
            assert!(s.standard_errors_penalized(idx, true, None).is_some());
        }),
        ("both", |s, idx| {
            assert!(s.standard_errors_both(idx, true, None).1.is_some());
        }),
        ("of penalized", |s, idx| {
            assert!(
                s.standard_errors_of_penalized(idx, RobustSeType::Hc0, None)
                    .is_some()
            );
        }),
        ("wald", |s, idx| {
            assert!(s.wald(idx, true, &[1], &[1.0]).is_some());
        }),
        ("covariance", |s, idx| {
            assert!(s.covariance(idx, true).is_some());
        }),
    ];
    let small = folded(3, true);
    for (name, read) in reads {
        for (s, released) in [
            (folded(KEPT_ORDER - 1, true), true),
            (folded(KEPT_ORDER - 2, true), false),
            (folded(KEPT_ORDER, false), true),
        ] {
            let idx: Vec<usize> = (0..s.k).collect();
            read(&small, &[0, 1, 2]);
            assert!(kept(), "{name}: the small read keeps them");
            read(&s, &idx);
            assert_eq!(!kept(), released, "{name} of {} coefficients", s.dim());
        }
    }
}
