//! The coverage of a fit's robust sandwich ([`Cover`]): the scale the meat
//! is read at, the bread's rows, the density's ageing, and the decay that
//! forgets every sum, each held to its definition written out over the rows.

use super::*;

/// A row `(x, e, bread_w, w, ready)` and the decay `lam` that reaches it.
type Row = (f64, f64, f64, f64, bool);

fn rows(n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            (
                0.5 + 2.0 * u(),
                (u() - 0.5) * 3.0,
                0.5 + u(),
                0.5 + 1.5 * u(),
                i % 3 != 0,
            )
        })
        .collect()
}

/// `(B, M, Σ ω²  over every row, Σ ω² over the ready rows)` of one feature
/// without an intercept, each row aged by `lam` a step.
fn sums(rows: &[Row], lam: f64) -> (f64, f64, f64, f64) {
    let n = rows.len();
    let (mut b, mut m, mut all, mut ready) = (0.0, 0.0, 0.0, 0.0);
    for (i, &(x, e, bw, w, r)) in rows.iter().enumerate() {
        let age = (n - 1 - i) as i32;
        b += w * bw * x * x * lam.powi(age);
        all += w * w * lam.powi(2 * age);
        if r {
            m += (w * e * x).powi(2) * lam.powi(2 * age);
            ready += w * w * lam.powi(2 * age);
        }
    }
    (b, m, all, ready)
}

fn fed(rows: &[Row], lam: f64) -> Sandwich {
    let mut s = Sandwich::new(1, false, 0).with_cover();
    for &(x, e, bw, w, r) in rows {
        s.update_scored_ready(&[x], e, bw, lam, w, f64::NAN, r);
    }
    s
}

/// The covariance of a fit that only reads its meat from readiness is the
/// sandwich of the rows it folded, times the ratio of the squared weights
/// of every row to the ready rows' (a scale other than 1), and Wald's
/// statistic is the distance over it.
#[test]
fn a_covers_covariance_is_the_ratio_estimator_of_the_meat() {
    for lam in [1.0, 0.9] {
        let data = rows(60, 17);
        let s = fed(&data, lam);
        let (b, m, all, ready) = sums(&data, lam);
        let scale = all / ready;
        assert!(scale > 1.2, "the rows are not all ready: {scale}");
        let want = m / (b * b) * scale;
        let got = s.covariance(&[0], false).unwrap();
        assert!((got[0] / want - 1.0).abs() < 1e-12, "{} vs {want}", got[0]);
        let d = 0.7;
        let w = s.wald(&[0], false, &[0], &[d]).unwrap();
        assert!((w / (d * d / want) - 1.0).abs() < 1e-12, "{w}");
    }
}

/// Where every row is ready the scale is 1 and the covariance is the plain
/// sandwich.
#[test]
fn a_cover_of_ready_rows_reads_at_scale_one() {
    let data: Vec<Row> = rows(40, 5)
        .into_iter()
        .map(|r| (r.0, r.1, r.2, r.3, true))
        .collect();
    let s = fed(&data, 0.95);
    let (b, m, all, ready) = sums(&data, 0.95);
    assert!((all / ready - 1.0).abs() < 1e-12);
    let got = s.covariance(&[0], false).unwrap();
    assert!((got[0] / (m / (b * b)) - 1.0).abs() < 1e-12);
}

#[test]
fn a_cover_is_kept_where_it_is_made_or_given() {
    assert!(!Sandwich::new(1, false, 0).has_cover());
    assert!(Sandwich::new(1, false, 0).with_cover().has_cover());
    let mut s = Sandwich::new(1, false, 0);
    s.update_scored_ready(&[1.0], 0.5, 1.0, 1.0, 1.0, f64::NAN, true);
    assert!(s.has_cover(), "an update gives one");
}

/// A row only the bread folds ages a quantile fit's density, once; a row
/// the meat folds leaves it to its caller; a decay ages it alone.
#[test]
fn a_quantile_fits_density_ages_with_every_row_that_does_not_fold_it() {
    let mut s = Sandwich::new(1, false, 0).with_quantile(0.5).with_cover();
    for (i, &(x, e, _, w, _)) in rows(80, 3).iter().enumerate() {
        s.update_quantile(&[x], e, 1.0 + 0.1 * i as f64, 1.0, w);
    }
    let density = |s: &Sandwich| s.more().unwrap().density.clone().unwrap();
    let before = density(&s);
    assert!(before.w > 0.0 && before.kde > 0.0);
    let aged = |d: &QuantileDensity, lam: f64| {
        (
            d.kde * lam,
            d.kde_w * lam,
            d.w * lam,
            d.w2 * lam * lam,
            d.y_ss * lam,
        )
    };
    let tuple = |d: &QuantileDensity| (d.kde, d.kde_w, d.w, d.w2, d.y_ss);
    // A row the bread alone takes (not ready).
    let mut a = s.clone();
    a.update_scored_ready(&[1.0], 0.5, 1.0, 0.5, 1.0, f64::NAN, false);
    assert_eq!(tuple(&density(&a)), aged(&before, 0.5));
    // A row the meat takes: the density is its caller's.
    let mut b = s.clone();
    b.update_scored_ready(&[1.0], 0.5, 1.0, 0.5, 1.0, f64::NAN, true);
    assert_eq!(tuple(&density(&b)), tuple(&before));
    // Time passing.
    let mut c = s.clone();
    c.age(0.25);
    assert_eq!(tuple(&density(&c)), aged(&before, 0.25));
}

/// The bread takes `ω ψ' z z'` of a row only it folds, aged a step at a time.
#[test]
fn the_bread_folds_its_rows_at_their_weights() {
    let mut s = Sandwich::new(2, false, 0).with_cover();
    let lam = 0.8;
    let data = [
        ([1.5, -2.0], 2.0, 3.0),
        ([0.5, 1.25], 1.5, 0.5),
        ([-1.0, 2.5], 0.5, 1.75),
    ];
    for (x, bw, w) in data {
        // `e` is NaN: the meat folds nothing, the bread does.
        s.update_scored_ready(&x, f64::NAN, bw, lam, w, f64::NAN, true);
    }
    let mut want = [0.0; 4];
    for (i, (x, bw, w)) in data.iter().enumerate() {
        let f = lam.powi((data.len() - 1 - i) as i32);
        for r in 0..2 {
            for c in 0..2 {
                want[r * 2 + c] += w * bw * x[r] * x[c] * f;
            }
        }
    }
    for (g, w) in s.bread.iter().zip(want) {
        assert!((g / w - 1.0).abs() < 1e-13, "{g} vs {w}");
    }
    assert_eq!(s.meat, vec![0.0; 4], "the meat folded nothing");
}

/// A bread that would pass `f64` ages instead of folding: the sum that
/// overflows is the entry's own, on the diagonal.
#[test]
fn a_bread_past_f64_only_ages() {
    let mut s = Sandwich::new(2, false, 0).with_cover();
    let fold = |s: &mut Sandwich, x: [f64; 2], lam: f64| {
        s.update_scored_ready(&x, f64::NAN, 1.0, lam, 1.0, f64::NAN, false);
    };
    fold(&mut s, [1.0, 1e154], 1.0);
    assert_eq!(s.bread[3], 1e308);
    // `1e308 + 1e308` is not a double: the row ages the bread, by `lam`.
    fold(&mut s, [1.0, 1e154], 0.9);
    assert_eq!(s.bread[3], 1e308 * 0.9, "aged, not folded");
    assert_eq!(s.bread[0], 0.9);
    // The square alone is not a double.
    fold(&mut s, [1.0, 1.4e154], 1.0);
    assert_eq!(s.bread[3], 1e308 * 0.9);
    // Two terms of 1e200 each fit.
    let mut t = Sandwich::new(1, false, 0).with_cover();
    fold1(&mut t, 1e100);
    fold1(&mut t, 1e100);
    assert_eq!(t.bread[0], 2e200);
}

/// The sum that decides is the decayed bread plus the row's: a bread of
/// `1.5e308` decayed by half leaves room for a row of `1e308`, though
/// neither the bread undecayed nor its sum with the row would.
#[test]
fn a_bread_that_decays_to_room_for_the_row_folds_it() {
    let mut s = Sandwich::new(1, false, 0).with_cover();
    fold1(&mut s, 1.0);
    s.bread[0] = 1.5e308;
    s.update_scored_ready(&[1e154], f64::NAN, 1.0, 0.5, 1.0, f64::NAN, false);
    assert_eq!(s.bread[0], 1.5e308 * 0.5 + 1e308, "folded");
    // Not a double after the decay either: aged.
    s.bread[0] = 1.5e308;
    s.update_scored_ready(&[1.1e154], f64::NAN, 1.0, 1.0, 1.0, f64::NAN, false);
    assert_eq!(s.bread[0], 1.5e308, "aged by 1");
}

/// A weight and a value whose product with the value's square passes the
/// doubles only age the bread: `1e200 · (1e60)²` is not a double, though
/// `(1e200 + 1e60) · 1e60` is.
#[test]
fn a_weighted_square_past_f64_only_ages_the_bread() {
    let mut s = Sandwich::new(1, false, 0).with_cover();
    fold1(&mut s, 2.0);
    let before = s.bread[0];
    s.update_scored_ready(&[1e60], f64::NAN, 1.0, 0.5, 1e200, f64::NAN, false);
    assert_eq!(s.bread[0], before * 0.5);
}

fn fold1(s: &mut Sandwich, x: f64) {
    s.update_scored_ready(&[x], f64::NAN, 1.0, 1.0, 1.0, f64::NAN, false);
}

/// A decay that leaves every sum at 0 starts the sandwich over about the
/// next row, and a sum that survives it keeps the origin: here the
/// cluster's open sum, or the `hc2` meat, survives alone.
#[test]
fn a_decay_forgets_only_where_every_sum_is_gone() {
    let lam = 1e-323;
    let small = |s: &mut Sandwich| {
        s.bread = vec![1e-2; s.bread.len()];
        s.meat = vec![1.0; s.meat.len()];
    };
    for types in [
        vec![RobustSeType::Hc2, RobustSeType::Cluster],
        vec![RobustSeType::Cluster],
    ] {
        let fresh = || {
            let mut s = Sandwich::with_types(1, true, 0, &types);
            small(&mut s);
            s
        };
        // The bread decays to 0, and the meat's `1.0` decays past `lam²`,
        // which underflows: both gone. (The meat is read at `lam²`, not at
        // `lam + lam` = 2e-323, which leaves it.)
        assert!(fresh().forgotten(lam), "{types:?}");
        // The open cluster's sum, read at `lam`, survives alone.
        let mut s = fresh();
        s.variants
            .as_mut()
            .and_then(|v| v.more.as_mut())
            .and_then(|m| m.cluster.as_mut())
            .unwrap()
            .open = vec![1.0; 2];
        assert!(!s.forgotten(lam), "{types:?} an open cluster");
        // The cluster's closed sum is read at `lam²`, which is 0.
        let mut s = fresh();
        s.variants
            .as_mut()
            .and_then(|v| v.more.as_mut())
            .and_then(|m| m.cluster.as_mut())
            .unwrap()
            .closed = vec![1.0; 4];
        assert!(s.forgotten(lam), "{types:?} a closed cluster sum");
    }
    // The `hc2` meat, read at `lam²`, with `lam` where it is not 0.
    let types = [RobustSeType::Hc2, RobustSeType::Cluster];
    let mut s = Sandwich::with_types(1, true, 0, &types);
    small(&mut s);
    s.variants.as_mut().unwrap().meat_hc2 = vec![1.0; 4];
    assert!(s.forgotten(lam), "an hc2 meat read at lam squared");
    s.variants.as_mut().unwrap().meat_hc2 = vec![1.0; 4];
    s.bread = vec![1.0; 4];
    assert!(!s.forgotten(lam), "the bread survives");
    s.bread = vec![1e-2; 4];
    assert!(s.forgotten(0.0));
}

/// The origin is taken again, about the next row, after such a decay; and
/// it is kept after one that leaves a sum.
#[test]
fn the_origin_moves_after_a_decay_that_forgets_everything_and_not_before() {
    for (lam, moved) in [(0.0, true), (0.5, false)] {
        let mut s = Sandwich::new(1, true, 0);
        s.update(&[3.0], 1.0, 1.0, 1.0);
        s.update(&[4.0], -1.0, 1.0, 1.0);
        assert_eq!(s.origin, vec![3.0]);
        s.update(&[10.0], 0.5, lam, 1.0);
        assert_eq!(s.origin, vec![if moved { 10.0 } else { 3.0 }], "lam {lam}");
    }
}

/// The `hc2` covariance needs a row whose inflation was read: rows with no
/// inflation (not a number) leave its meat at 0, and it is not offered.
#[test]
fn the_hc2_covariance_waits_for_a_row_with_an_inflation() {
    let mut s = Sandwich::with_types(1, false, 0, &[RobustSeType::Hc2]);
    s.update_inflated(&[2.0], 0.5, 1.0, 1.0, f64::NAN);
    s.update_inflated(&[1.0], -0.5, 1.0, 1.0, f64::NAN);
    assert!(s.covariance(&[0], false).is_some());
    assert!(s.covariance_of(&[0], RobustSeType::Hc2).is_none());
    s.update_inflated(&[1.5], 0.25, 1.0, 1.0, 1.25);
    // The one row with an inflation: `e / ε` at the bread of all three.
    let b = 4.0 + 1.0 + 2.25;
    let m = (0.25f64 / 1.25).powi(2) * 2.25;
    let got = s.covariance_of(&[0], RobustSeType::Hc2).unwrap();
    assert!((got[0] / (m / (b * b)) - 1.0).abs() < 1e-12, "{}", got[0]);
}
