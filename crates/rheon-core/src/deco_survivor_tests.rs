//! `deco`: the standardiser's gates, the rows read past the doubles, the
//! trait's reports and the levels' one-row steps, each against its
//! definition.

use super::*;
use crate::{Decay, OnlineModel};

fn cfg(n: usize) -> DecoCfg {
    DecoCfg {
        n_features: n,
        decay: Decay::Halflife(f64::INFINITY),
        dynamics: DecoDynamics::Ew,
        alpha: None,
        beta: None,
        blocks: Vec::new(),
        min_weight: 0.0,
        level: DecoLevel::Ratio,
    }
}

fn two_blocks() -> DecoCfg {
    DecoCfg {
        blocks: vec![vec![0, 1], vec![2, 3]],
        ..cfg(4)
    }
}

#[test]
fn the_default_level_is_not_written_and_the_bounded_one_is() {
    let json = |level| serde_json::to_value(DecoCfg { level, ..cfg(3) }).unwrap();
    assert!(json(DecoLevel::Ratio).get("level").is_none());
    assert_eq!(json(DecoLevel::Bounded)["level"], "bounded");
    for level in [DecoLevel::Ratio, DecoLevel::Bounded] {
        let back: DecoCfg = serde_json::from_value(json(level)).unwrap();
        assert_eq!(back.level, level);
    }
}

#[test]
fn the_bounded_sums_are_empty_unless_bounded_and_one_a_block() {
    for (blocks, linear, bounded) in [
        (1, false, false),
        (3, true, false),
        (3, false, true),
        (3, true, true),
    ] {
        let mut sums = RatioSums::new(3, 0, linear);
        if bounded {
            sums = sums.bounded(blocks, linear);
        }
        assert!(sums.has_bounded_shape(blocks, linear, bounded));
        for field in 0..3 {
            let mut bad = sums.clone();
            match field {
                0 => bad.u_bar.push(0.0),
                1 => bad.u_bar_lo.push(0.0),
                _ => bad.lin_u.push(0.0),
            }
            assert!(
                !bad.has_bounded_shape(blocks, linear, bounded),
                "{blocks} {linear} {bounded}: field {field}"
            );
        }
    }
}

#[test]
fn a_level_is_the_ratio_where_the_denominator_is_positive_and_it_is_finite() {
    assert_eq!(ratio_of(2.0, 4.0, None), 0.5);
    assert_eq!(ratio_of(1.0, 4.0, Some(9.0)), 1.0 / 6.0);
    for (num, den, den_b) in [
        (1e300, 1e-300, None),
        (1.0, 0.0, None),
        (0.0, 0.0, None),
        (1.0, f64::NAN, None),
    ] {
        assert!(ratio_of(num, den, den_b).is_nan(), "{num} {den} {den_b:?}");
    }
}

/// Equal weights reach Kish's size 5 exactly, where the fourth moment does
/// not exist: a share at the threshold is not warm, one below it is.
#[test]
fn the_standardiser_is_warm_only_past_five_rows_of_weight() {
    let mut m = Deco::new(cfg(2)).unwrap();
    let at = (1.0 - 4.0 * f64::EPSILON) / 5.0;
    assert_eq!(5.0 * at, 1.0 - 4.0 * f64::EPSILON);
    m.ratio.w2_share = at;
    assert!(!m.standardiser_warm());
    m.ratio.w2_share = 0.99 * at;
    assert!(m.standardiser_warm());
}

fn rows(n: usize, k: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut g = crate::SplitMix64::new(seed);
    let mut unit = move || ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (0..n)
        .map(|_| {
            let f = unit() - 0.5;
            (0..k).map(|_| f + unit() - 0.5).collect()
        })
        .collect()
}

/// The standardiser meets `min_weight` by its weight, or by Kish's size of
/// its rows where the floor reads that, which needs weight at all; a level
/// is short where the standardiser meets the floor and its own weight does
/// not.
#[test]
fn the_floor_reads_the_standardisers_weight_or_kish_size() {
    let mut m = Deco::new(DecoCfg {
        min_weight: 8.0,
        ..cfg(3)
    })
    .unwrap();
    assert!(!m.standardiser_met() && !m.level_short());
    assert_eq!(m.standardiser_kish(), 0.0);
    for r in &rows(10, 3, 1) {
        m.step(r, &[], 1.0, 1.0);
    }
    assert!(m.standardiser_met());
    // Ten equal weights.
    assert!((m.standardiser_kish() - 10.0).abs() < 1e-9);
    // The level's weight is the warm rows' alone, short of 8.
    assert!(m.level_short(), "{:?}", m.rho_w);
    for r in &rows(10, 3, 2) {
        m.step(r, &[], 1.0, 1.0);
    }
    assert!(!m.level_short());

    // Kish's floor: unequal weights count for less than their sum, and a
    // model with no weight meets no floor, even one of 0.
    let mut none = Deco::new(cfg(3)).unwrap();
    none.set_min_weight_kish(true);
    assert!(!none.standardiser_met());
    assert_eq!(none.standardiser_kish(), 0.0);
    let mut k = Deco::new(DecoCfg {
        min_weight: 3.0,
        ..cfg(3)
    })
    .unwrap();
    k.set_min_weight_kish(true);
    let r = rows(3, 3, 3);
    k.step(&r[0], &[], 1.0, 100.0);
    k.step(&r[1], &[], 1.0, 1.0);
    k.step(&r[2], &[], 1.0, 1.0);
    assert!(k.n_eff() >= 3.0 && k.standardiser_kish() < 1.1);
    assert!(!k.standardiser_met());
    let mut equal = Deco::new(DecoCfg {
        min_weight: 3.0,
        ..cfg(3)
    })
    .unwrap();
    equal.set_min_weight_kish(true);
    for row in &rows(4, 3, 8) {
        equal.step(row, &[], 1.0, 1.0);
    }
    assert!(equal.standardiser_met());
    let mut zero = k.clone();
    zero.ratio.w2_share = 0.0;
    assert_eq!(zero.standardiser_kish(), 0.0);
}

#[test]
fn the_trait_reports_the_floor_it_reads() {
    let mut m = Deco::new(cfg(3)).unwrap();
    assert!(!m.min_weight_kish());
    let mut out = vec![9.0];
    assert!(!m.target_kish_into(&mut out) && out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    for r in &rows(4, 3, 4) {
        m.step(r, &[], 1.0, 1.0);
    }
    assert!(m.target_kish_into(&mut out));
    assert_eq!(out, [m.standardiser_kish()]);
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
}

/// A row is warming until a level has a value, and short while a level's
/// own weight is under the floor: both are the model's warm-up.
#[test]
fn the_models_own_wait_is_named_for_both_warm_ups() {
    let mut m = Deco::new(DecoCfg {
        min_weight: 8.0,
        ..cfg(3)
    })
    .unwrap();
    assert!(m.warming() && !m.level_short());
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    let r = rows(30, 3, 5);
    for row in &r[..10] {
        m.step(row, &[], 1.0, 1.0);
    }
    assert!(!m.warming() && m.level_short());
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    for row in &r[10..] {
        m.step(row, &[], 1.0, 1.0);
    }
    assert_eq!(m.own_reason(), crate::Reason::None);
}

/// Two equal and opposite rows at `±a` leave a mean of 0 and a variance of
/// `a²`, so a later row standardises to `x / a` exactly.
fn spread(a: f64) -> Deco {
    let mut m = Deco::new(two_blocks()).unwrap();
    for s in [1.0, -1.0] {
        m.diag.update(&[s * a, s * a, s, s], 1.0, 1.0);
    }
    m
}

fn read(m: &Deco, x: &[f64]) -> Vec<f64> {
    let mut row = Row::default();
    m.row_into(x, &mut row);
    row.u
}

/// A block whose sums of squares pass the doubles is read from sums at a
/// power of two, which no ratio reads: its own `u` and its pair's, against
/// the block's values divided by their size.
#[test]
fn a_block_past_the_doubles_is_read_at_its_own_scale() {
    let m = spread(1.0);
    let x = [1e200, -3e200, 2.0, 1.0];
    let u = read(&m, &x);
    let small = read(&m, &[1.0, -3.0, 2.0, 1.0]);
    for (a, b) in u.iter().zip(&small) {
        assert!((a - b).abs() < 1e-12, "{u:?} vs {small:?}");
    }
    // The pair's sign is that of the two sums' product.
    assert!(u[2] < 0.0, "{u:?}");
    // Both blocks past the doubles.
    let u = read(&m, &[1e200, -3e200, 2e200, 1e200]);
    assert!((u[0] - small[0]).abs() < 1e-12 && (u[1] - small[1]).abs() < 1e-12);
    assert!((u[2] - small[2]).abs() < 1e-12, "{u:?}");
}

/// A block with a variance below the normal doubles has lost its digits and
/// is left NaN; at the smallest normal double it is read.
#[test]
fn a_subnormal_variance_leaves_a_block_past_the_doubles_unread() {
    let a = 2f64.powi(-511);
    assert_eq!(a * a, f64::MIN_POSITIVE);
    let x = [1.5e6, -1.5e6, 2.0, 1.0];
    assert_eq!(read(&spread(a), &x)[0], -1.0);
    assert!(read(&spread(a / 2.0), &x)[0].is_nan());
}

/// A pair learns from a row only where its estimate and its sums are
/// numbers: an all-zero block has no estimate, and a huge one no sums.
#[test]
fn a_pair_learns_nothing_from_a_row_without_an_estimate_or_its_sums() {
    // A standardiser warm and centred on 0 exactly, one level value each.
    let mut m = spread(1.0);
    m.ratio.w2_share = 0.01;
    m.step(&[0.5, 0.4, -0.3, -0.7], &[], 1.0, 1.0);
    let pair = 2;
    assert!(m.rho_w[pair] > 0.0);
    // The first block at the standardiser's mean: all its values are 0.
    let mean: Vec<f64> = (0..2).map(|i| 0.0 - m.diag.deviation(i, 0.0)).collect();
    let before = (m.rho_w[pair], m.rho[pair]);
    m.step(&[mean[0], mean[1], 0.3, 0.1], &[], 1.0, 1.0);
    assert_eq!((m.rho_w[pair], m.rho[pair]), before);
    // A first block whose standardised squares pass the doubles, from values
    // a row may hold: a standardiser 1e-60 wide and a value of 1e100.
    let mut m = spread(1e-60);
    m.ratio.w2_share = 0.01;
    m.step(&[0.5e-60, 0.4e-60, -0.3, -0.7], &[], 1.0, 1.0);
    assert!(m.rho_w[pair] > 0.0);
    let before = (m.rho_w[pair], m.rho[pair]);
    m.step(&[1e100, -0.5e100, 0.3, 0.1], &[], 1.0, 1.0);
    assert_eq!((m.rho_w[pair], m.rho[pair]), before);
    // The model was learning: an ordinary row adds its weight.
    m.step(&[0.3e-60, -0.2e-60, 0.5, 0.2], &[], 1.0, 1.0);
    assert!(m.rho_w[pair] > before.0);
}

/// The weighted mean of a level's numbers, row by row.
struct Mean {
    w: f64,
    m: f64,
}

impl Mean {
    fn add(&mut self, v: f64, w: f64) {
        self.m = (self.w * self.m + w * v) / (self.w + w);
        self.w += w;
    }
}

/// A level's means are the weighted means of its rows, whether a row moves
/// them far or by a part in a billion billion.
#[test]
fn a_ratios_means_are_its_rows_weighted_means() {
    let mut m = Deco::new(cfg(2)).unwrap();
    let mut want = Mean { w: 0.0, m: 0.0 };
    for (v, w) in [(1e20, 1.0), (1.0, 1e19), (3.0, 1.0), (2e20, 5.0)] {
        m.learn_ratio(0, None, [v, v, f64::NAN], 1.0, w);
        want.add(v, w);
        let got = m.ratio.num[0] + m.ratio.num_lo[0];
        assert!(
            (got - want.m).abs() <= 1e-12 * want.m,
            "{got} vs {}",
            want.m
        );
        assert_eq!(m.ratio.num[0], m.ratio.den[0]);
    }
    // Small steps are kept in the low part, where a rounded sum drops them.
    let mut m = Deco::new(cfg(2)).unwrap();
    m.learn_ratio(0, None, [1e10, 1e10, f64::NAN], 1.0, 1e18);
    for _ in 0..1000 {
        m.learn_ratio(0, None, [2e10, 2e10, f64::NAN], 1.0, 1.0);
    }
    let gained = (m.ratio.num[0] - 1e10) + m.ratio.num_lo[0];
    let want = 1000.0 * 1e10 / 1e18;
    assert!((gained - want).abs() <= 1e-3 * want, "{gained} vs {want}");
}

/// The bounded level is the `g_n⁻¹` of the weighted mean of `u`, and under
/// `"linear"` of `(1 − α − β) ū + α u + β L`, `L` the last row's.
#[test]
fn a_bounded_level_reads_the_mean_of_u_or_its_recursion() {
    let n = 3.0;
    for linear in [false, true] {
        let (alpha, beta) = (0.1, 0.7);
        let mut m = Deco::new(DecoCfg {
            dynamics: if linear {
                DecoDynamics::Linear
            } else {
                DecoDynamics::Ew
            },
            alpha: linear.then_some(alpha),
            beta: linear.then_some(beta),
            level: DecoLevel::Bounded,
            ..cfg(3)
        })
        .unwrap();
        let mut mean = Mean { w: 0.0, m: 0.0 };
        let mut l = f64::NAN;
        for (u, w) in [
            (0.8, 1.0),
            (-0.3, 2.0),
            (0.1, 0.5),
            (0.9, 100.0),
            (-0.45, 1.0),
        ] {
            m.rho_w[0] = mean.w + w;
            m.learn_bounded(0, u, n, 1.0, w);
            mean.add(u, w);
            l = if l.is_finite() {
                (1.0 - alpha - beta) * mean.m + alpha * u + beta * l
            } else {
                u
            };
            let got = m.ratio.u_bar[0] + m.ratio.u_bar_lo[0];
            assert!((got - mean.m).abs() <= 1e-12, "{got} vs {}", mean.m);
            let read = if linear { l } else { mean.m };
            if linear {
                assert!((m.ratio.lin_u[0] - l).abs() <= 1e-12, "{l}");
            }
            let (g, _) = level::mean_u(m.rho[0], n, &mut Default::default());
            assert!((g - read).abs() <= 1e-10, "linear {linear}: {g} vs {read}");
        }
    }
    // The bounded mean keeps small steps too.
    let mut m = Deco::new(DecoCfg {
        level: DecoLevel::Bounded,
        ..cfg(3)
    })
    .unwrap();
    m.rho_w[0] = 1.0;
    m.learn_bounded(0, 0.5, n, 1.0, 1.0);
    m.rho_w[0] = 1e18;
    for _ in 0..1000 {
        m.learn_bounded(0, 0.6, n, 1.0, 1.0);
    }
    let gained = (m.ratio.u_bar[0] - 0.5) + m.ratio.u_bar_lo[0];
    let want = 1000.0 * 0.1 / 1e18;
    assert!((gained - want).abs() <= 1e-3 * want, "{gained} vs {want}");
}
