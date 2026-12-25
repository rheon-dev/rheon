//! What a leaf's nonzero statistics hold where a value lies far out: they are
//! the nonzero rows' alone, each clipped to the span of those before it, in
//! whatever row the feature's first zero comes.

use super::observer::{GaussianObs, NzObs};
use super::split::{PooledClipPlan, clip_span_sd, clip_to_nonzero_span, clip_to_pooled_span};
use super::*;

fn cfg(k: usize, nc: usize) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 1e12,
        ..Default::default()
    }
}

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Rows `(x, class, weight)` of one feature, learned by a fresh tree.
fn learned(nc: usize, rows: &[(f64, usize, f64)]) -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(cfg(1, nc)).unwrap();
    for &(x, c, w) in rows {
        m.step(&[x], &[Some(c as f64)], 1.0, w);
    }
    assert_eq!(m.leaves.len(), 1);
    m
}

fn bits(nz: &[NzObs]) -> Vec<[u64; 3]> {
    nz.iter()
        .map(|z| [z.n.to_bits(), z.mean.to_bits(), z.s.to_bits()])
        .collect()
}

/// `n` nonzero rows about `2 + 3 class`, one in `every` a gross outlier.
fn nonzero_rows(n: usize, nc: usize, every: usize, seed: u64) -> Vec<(f64, usize, f64)> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let c = (uniform(&mut s) * nc as f64) as usize;
            let far = if i % every == every - 1 { 1000.0 } else { 0.0 };
            (2.0 + 3.0 * c as f64 + uniform(&mut s) + far, c, 1.0)
        })
        .collect()
}

/// The statistics are the same to the bit whether the feature's first zero is
/// the leaf's first row, its last or any between, and however many follow it.
/// Clipped before the first zero and raw after it, one outlier of 1000 in 40
/// rows left a class mean of 5.2 or of 54.8.
#[test]
fn when_the_first_zero_came_leaves_no_mark() {
    for nc in [2, 3, 5] {
        let rows = nonzero_rows(120, nc, 40, 3 + nc as u64);
        let with_zeros = |at: &dyn Fn(usize) -> bool| {
            let mut all = Vec::new();
            for (i, &row) in rows.iter().enumerate() {
                if at(i) {
                    all.push((0.0, i % nc, 1.0));
                }
                all.push(row);
            }
            all.push((0.0, 0, 1.0));
            let m = learned(nc, &all);
            assert_eq!(m.leaves[0].mixed, vec![0]);
            bits(&m.leaves[0].nz)
        };
        let last = with_zeros(&|_| false);
        for first in [0, 1, 2, 7, 30, 39, 40, 41, 119] {
            assert_eq!(
                with_zeros(&|i| i == first),
                last,
                "{nc} classes, at {first}"
            );
            assert_eq!(
                with_zeros(&|i| i >= first),
                last,
                "{nc} classes, from {first}"
            );
        }
    }
}

/// They are the definition's: each nonzero value held to `mean ± span · sd` of
/// the nonzero values kept before it, pooled over the classes from the rows
/// themselves, once two classes have some; so an outlier enters as the span's
/// edge. Unequal weights read the nonzero rows' squared weight at each class's
/// mean row weight.
#[test]
fn a_nonzero_value_is_held_to_the_span_of_those_before_it() {
    for weighted in [false, true] {
        let mut s = 11u64;
        let mut rows = nonzero_rows(200, 2, 50, 9);
        for (i, row) in rows.iter_mut().enumerate() {
            if weighted {
                row.2 = 0.2 + 2.8 * uniform(&mut s);
            }
            if i % 3 == 1 {
                row.0 = 0.0;
            }
        }
        let mut kept: Vec<(f64, usize, f64)> = Vec::new();
        let mut held = 0;
        for (i, &(x, c, w)) in rows.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let before = &rows[..i];
            let of = |c: usize| before.iter().filter(move |r| r.1 == c);
            let mean_weight =
                |c: usize| of(c).map(|r| r.2 * r.2).sum::<f64>() / of(c).map(|r| r.2).sum::<f64>();
            let sum = |f: &dyn Fn(&(f64, usize, f64)) -> f64| kept.iter().map(f).sum::<f64>();
            let both = (0..2).all(|c| kept.iter().any(|r| r.1 == c));
            let mut value = x;
            if both {
                let big = sum(&|r| r.2);
                let w2 = sum(&|r| r.2 * mean_weight(r.1));
                let mean = sum(&|r| r.2 * r.0) / big;
                let ss = sum(&|r| r.2 * (r.0 - mean).powi(2));
                if let Some(span) = clip_span_sd(big * big / w2) {
                    let half = span * (ss / (big - w2 / big)).sqrt();
                    value = x.clamp(mean - half, mean + half);
                }
            }
            held += usize::from(value != x);
            kept.push((value, c, w));
        }
        assert!(held >= 2, "{held} values held");
        let m = learned(2, &rows);
        for (c, z) in m.leaves[0].nz.iter().enumerate() {
            let own: Vec<_> = kept.iter().filter(|r| r.1 == c).collect();
            let n: f64 = own.iter().map(|r| r.2).sum();
            let mean = own.iter().map(|r| r.2 * r.0).sum::<f64>() / n;
            let ss: f64 = own.iter().map(|r| r.2 * (r.0 - mean).powi(2)).sum();
            for (got, want) in [(z.n, n), (z.mean, mean), (z.s, ss)] {
                assert!((got / want - 1.0).abs() < 1e-10, "class {c}: {got} {want}");
            }
            assert!(z.mean < 10.0, "no outlier's mark: {}", z.mean);
        }
    }
}

/// Where every row was nonzero the clip is the observers' own to the bit, at
/// any scale: a value well inside the span, at its edges and past them, with
/// one class (nothing to hold it to), two and three.
#[test]
fn before_a_zero_the_clip_is_the_observers() {
    for scale in [1e-165, 1e-162, 1e-158, 1e-140, 1.0, 1e150, 1e160] {
        for nc in 1..=3 {
            let mut obs = vec![GaussianObs::default(); 3];
            let mut w2 = vec![0.0; 3];
            for (x, c, w) in nonzero_rows(30, nc, 1000, 21) {
                obs[c].update(x * scale, 1.5 * w);
                w2[c] += 2.25;
            }
            let nz: Vec<NzObs> = obs.iter().map(NzObs::of_full).collect();
            let span = clip_span_sd(30.0).unwrap();
            let mut held = 0;
            for i in -400..=400 {
                let x = 0.1 * f64::from(i) * scale;
                let kept = clip_to_nonzero_span(&nz, &obs, &w2, x);
                let want = clip_to_pooled_span(&obs, w2.iter().sum(), span, x);
                assert_eq!(kept.to_bits(), want.to_bits(), "{nc} at {scale}: {x}");
                held += usize::from(kept != x);
            }
            let spread = nc > 1 && (1e-158..=1e150).contains(&scale);
            assert!(nc > 1 || held == 0, "one class holds nothing");
            assert!(!spread || (100..700).contains(&held), "{held} held");
        }
    }
}

/// The row's plan, and the nonzero statistics' clip, hold a value as [`clip_to_pooled_span`] does to the bit, down to
/// where the pooled sum of squares, or its quotient by the weight, is
/// subnormal and holds few bits (values near 1e-162 at unit weights), and
/// below, where it is 0. Values are taken at the span's edges, by their bits.
#[test]
fn the_plan_is_the_pooled_span_where_the_squares_are_subnormal() {
    let mut s = 77u64;
    let mut held = 0;
    for exp in (-170..=-150).chain([-20, 0, 20, 140]) {
        for weight in [1.0, 1e-9, 1e12] {
            for nc in 2..=4 {
                for _ in 0..20 {
                    let scale = 10f64.powi(exp) * (0.3 + uniform(&mut s));
                    let mut obs = vec![GaussianObs::default(); nc];
                    let mut w2c = vec![0.0; nc];
                    for (x, c, _) in nonzero_rows(25, nc, 1000, s) {
                        obs[c].update(x * scale, weight);
                        w2c[c] += weight * weight;
                    }
                    let nz: Vec<NzObs> = obs.iter().map(NzObs::of_full).collect();
                    let w2: f64 = w2c.iter().sum();
                    let w: f64 = obs.iter().map(|o| o.n).sum();
                    let span = clip_span_sd(w * (w / w2)).unwrap();
                    let Some(plan) = PooledClipPlan::prepare(&obs, w2, span) else {
                        continue;
                    };
                    let edges =
                        [-1e6, 1e6].map(|far| clip_to_pooled_span(&obs, w2, span, far * scale));
                    for edge in edges {
                        for step in -40..=40 {
                            let x = edge * (1.0 + f64::from(step) * 1e-3 * uniform(&mut s));
                            let want = clip_to_pooled_span(&obs, w2, span, x);
                            let got = plan.clip(&obs, x);
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{nc}, {weight}, {scale:e}: {x:e}"
                            );
                            let own = clip_to_nonzero_span(&nz, &obs, &w2c, x);
                            assert_eq!(own.to_bits(), want.to_bits(), "own {scale:e}: {x:e}");
                            held += usize::from(want != x);
                        }
                    }
                }
            }
        }
    }
    assert!(held > 10_000, "{held} held");
}

/// A rare feature's values are not held to the span its zeros give the
/// feature: 100 on one row in a hundred stays 100.
#[test]
fn a_rare_value_is_not_an_outlier_among_zeros() {
    let mut s = 5u64;
    let rows: Vec<_> = (0..5000)
        .map(|i| {
            let x = if i % 100 == 7 {
                100.0 + uniform(&mut s)
            } else {
                0.0
            };
            (x, (uniform(&mut s) * 2.0) as usize, 1.0)
        })
        .collect();
    let m = learned(2, &rows);
    for z in &m.leaves[0].nz {
        assert!(z.mean > 100.0 && z.mean < 101.0, "{z:?}");
    }
}

/// A nonzero value clipped to exactly 0 is not a zero row: a class's observer
/// that holds that alone says "all zero", where another's does not. The next
/// zero is then the feature's first, and the next nonzero value mixes nothing.
#[test]
fn a_value_clipped_to_zero_is_no_zero() {
    // Class 0's values, one moved until the span's lower edge, which is where
    // class 1's one far-off value lands, crosses 0; then one of class 2's (the
    // second class the clip waits for), by its last bits, until it is 0.
    let edge = |v: f64, u: f64| {
        let mut rows = vec![(u, 2, 1.0), (2.8, 2, 1.0), (v, 0, 1.0)];
        for i in 0..20 {
            rows.push((2.0 + 0.05 * f64::from(i), 0, 1.0));
        }
        rows.push((-1e6, 1, 1.0));
        rows
    };
    let lands = |v: f64, u: f64| learned(3, &edge(v, u)).leaves[0].obs.as_ref().unwrap()[1].min;
    let (mut low, mut high) = (2.5, 40.0);
    assert!(lands(low, 2.2) > 0.0 && lands(high, 2.2) < 0.0);
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if lands(mid, 2.2) >= 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let rows = (-500..500)
        .map(|i| 2.2 + f64::from(i) * 4.0 * f64::EPSILON)
        .find(|&u| lands(low, u) == 0.0)
        .map(|u| edge(low, u))
        .expect("a value that lands on 0");
    let o = learned(3, &rows).leaves[0].obs.as_ref().unwrap()[1];
    assert_eq!((o.n, o.min, o.max), (1.0, 0.0, 0.0), "clipped to 0");
    assert!(learned(3, &rows).leaves[0].mixed.is_empty());
    for class in 0..3 {
        let with = |x: f64| {
            let mut all = rows.clone();
            all.push((x, class, 1.0));
            learned(3, &all)
        };
        assert!(with(2.5).leaves[0].mixed.is_empty(), "a nonzero row more");
        let m = with(0.0);
        assert_eq!(m.leaves[0].mixed, vec![0], "its first zero, class {class}");
        let n: Vec<f64> = m.leaves[0].nz.iter().map(|z| z.n).collect();
        assert_eq!(n, [21.0, 1.0, 2.0], "every row before it was nonzero");
    }
}

/// Which rows mix: the first zero after nonzero values and the first nonzero
/// value after zeros, whichever classes held them, and nothing before a row.
#[test]
fn the_first_mixed_row_is_told_from_every_class() {
    let seen = |lo: f64, hi: f64| {
        let mut o = GaussianObs::default();
        o.update(lo, 1.0);
        o.update(hi, 1.0);
        o
    };
    let (none, zero) = (GaussianObs::default(), seen(0.0, 0.0));
    let first = |obs: &[GaussianObs], xf: f64| {
        let nc = obs.len();
        let told = |c| HoeffdingTreeClassifier::first_mix(obs, nc, 0, c, xf);
        assert!(
            (1..nc).all(|c| told(c) == told(0)),
            "whichever class it is of"
        );
        told(0)
    };
    for x in [0.0, -0.0, 3.0] {
        assert!(!first(&[none, none, none], x), "no row yet");
    }
    for obs in [[zero, none, none], [none, zero, none], [zero, zero, zero]] {
        assert!(!first(&obs, 0.0) && first(&obs, 3.0) && first(&obs, -1e-300));
    }
    for other in [
        seen(1.0, 2.0),
        seen(-2.0, -1.0),
        seen(0.0, 2.0),
        seen(-2.0, 0.0),
    ] {
        for obs in [
            [other, none, none],
            [zero, other, none],
            [none, zero, other],
        ] {
            assert!(first(&obs, 0.0) && first(&obs, -0.0) && !first(&obs, 3.0));
        }
    }
}

/// The span is the Student-t's: `t sqrt(1 + 1/n)` sd, `t` the quantile at a
/// normal's 4 sd (scipy's `t.isf(norm.sf(4), n - 1)`, below) to the expansion's
/// own remainder, `585/nu^5` and up to `700/nu^5` at 9 degrees; at most 8 sd;
/// and none until more than 3 rows.
#[test]
fn the_span_is_the_t_prediction_interval() {
    for (n, t) in [
        (10.0, 6.998_639_109_58),
        (15.0, 5.618_583_148_66),
        (30.0, 4.670_454_922_87),
        (100.0, 4.178_450_761_05),
        (300.0, 4.057_580_292_71),
        (1e4, 4.001_700_811_58),
    ] {
        let nu: f64 = n - 1.0;
        let short = t - clip_span_sd(n).unwrap() / (1.0 + 1.0 / n).sqrt();
        let remainder = 585.0 / nu.powi(5);
        assert!(
            short > remainder * 0.99 - 1e-10 && short < remainder * 1.2 + 1e-10,
            "{n}: {short:e}"
        );
    }
    for n in [3.000_001, 4.0, 8.0] {
        assert_eq!(clip_span_sd(n), Some(8.0));
    }
    for n in [0.0, 1.0, 3.0, f64::NAN, f64::INFINITY] {
        assert_eq!(clip_span_sd(n), None);
    }
}

/// A tree on 2.1.0's split rules clips nothing, before a feature's first zero
/// or after it: its nonzero statistics are the raw values' (mean and squared
/// deviations written out here), an outlier whole.
#[test]
fn a_tree_on_the_old_split_rules_takes_nonzero_values_raw() {
    let mut rows = nonzero_rows(120, 2, 40, 5);
    rows.insert(60, (0.0, 0, 1.0));
    let mut m = HoeffdingTreeClassifier::new(cfg(1, 2)).unwrap();
    m.legacy_v210_split_rules = true;
    for &(x, c, w) in &rows {
        m.step(&[x], &[Some(c as f64)], 1.0, w);
    }
    let clipped = learned(2, &rows);
    for c in 0..2 {
        let own: Vec<f64> = rows
            .iter()
            .filter(|r| r.1 == c && r.0 != 0.0)
            .map(|r| r.0)
            .collect();
        let n = own.len() as f64;
        let mean = own.iter().sum::<f64>() / n;
        let ss: f64 = own.iter().map(|x| (x - mean).powi(2)).sum();
        let z = m.leaves[0].nz[c];
        assert_eq!(z.n, n);
        assert!((z.mean / mean - 1.0).abs() < 1e-12, "{} {mean}", z.mean);
        assert!((z.s / ss - 1.0).abs() < 1e-12, "{} {ss}", z.s);
    }
    let far = |m: &HoeffdingTreeClassifier| m.leaves[0].nz.iter().map(|z| z.s).sum::<f64>();
    assert!(far(&m) > 100.0 * far(&clipped), "the outliers are in it");
}

/// Which squared half-spans the short cut trusts: from 128 of the least normal
/// number up to the largest double, and neither a negative one nor none.
#[test]
fn the_short_cut_trusts_a_normal_finite_half_span() {
    let least = 128.0 * f64::MIN_POSITIVE;
    for v in [least, least.next_up(), 1e-300, 1.0, f64::MAX] {
        assert!(super::split::is_exact(v), "{v:e}");
    }
    for v in [
        least.next_down(),
        f64::MIN_POSITIVE,
        5e-324,
        0.0,
        -0.0,
        -1.0,
        -least,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        -f64::NAN,
    ] {
        assert!(!super::split::is_exact(v), "{v:e}");
    }
}
