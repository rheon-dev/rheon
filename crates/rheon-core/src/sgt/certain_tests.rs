//! The Hessian a row brings to a step where its leaf is certain.

use super::classifier::margin;
use super::*;

/// `ln(1 + e^z)`.
fn softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

fn hessian(m: f64) -> f64 {
    let e = (-m.abs()).exp();
    e / ((1.0 + e) * (1.0 + e))
}

fn bound(m: f64) -> f64 {
    (0.5 * m).tanh() / (2.0 * m)
}

/// The greatest need of the bound is at 3.28 for a tree a class and at 4.46
/// for one tree.
const MARGINS: [f64; 15] = [
    1e-3, 1.0, 1.4, 1.9, 2.1, 2.2, 3.28, 3.6, 4.46, 5.0, 20.0, 36.0, 40.0, 800.0, 1e12,
];

/// The quadratic of curvature `c(m)` lies over the log-loss everywhere and
/// touches it at `m` and `-m`.
#[test]
fn the_bound_lies_over_the_log_loss_and_touches_it_twice() {
    for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
        let quadratic = |z: f64| {
            let v = z - m;
            softplus(m) + v / (1.0 + (-m).exp()) + 0.5 * bound(m) * v * v
        };
        for z in (-400..=400).map(|i| f64::from(i) * 0.1 * m.abs().max(0.1)) {
            let room = 1e-12 * (1.0 + quadratic(z).abs().max(z.abs()));
            assert!(quadratic(z) >= softplus(z) - room, "m={m} z={z}");
        }
        assert!(
            (quadratic(-m) - softplus(-m)).abs() <= 1e-12 * (1.0 + m.abs()),
            "m={m}"
        );
    }
}

/// With a tree a class a row asks for the bound of a step toward a margin of
/// 0 and for no more than its own Hessian of one away from it. One tree's step
/// moves the margin once, and asks for half of either.
#[test]
fn a_row_asks_for_the_bound_toward_an_even_margin() {
    for m in MARGINS {
        let (h, c) = (hessian(m), bound(m));
        for lambda in [0.0, 0.0499, 0.05, 0.1, 0.1099, 0.11, 1.0] {
            let ask = |serves: f64, half: f64| {
                if lambda < serves {
                    (half * h, half * c)
                } else {
                    (h, h)
                }
            };
            for sign in [1.0, -1.0] {
                let class = RowHessian::of_class(sigmoid(sign * m), || sign * m, lambda);
                let two = RowHessian::of_two_classes(sign * m, lambda);
                for (row, (away, toward)) in [(class, ask(0.11, 1.0)), (two, ask(0.05, 0.5))] {
                    let (up, down) = if sign > 0.0 {
                        (away, toward)
                    } else {
                        (toward, away)
                    };
                    for (got, want) in [(row.own, h), (row.up, up), (row.down, down)] {
                        // `1 - p` of a certain class has the digits left under 1.
                        let room = 1e-15 * want + 2.3e-16;
                        assert!((got - want).abs() <= room, "m={m} {lambda}: {row:?}");
                    }
                }
            }
        }
    }
    // Either reading of an even margin is the same.
    let even = RowHessian::of_class(0.5, || 0.0, 0.0);
    assert_eq!((even.own, even.up, even.down), (0.25, 0.25, 0.25));
    let even = RowHessian::of_two_classes(0.0, 0.0);
    assert_eq!((even.own, even.up, even.down), (0.25, 0.125, 0.125));
}

/// A leaf of rows `(gradient, margin, weight)` of one softmax class.
fn class_leaf(rows: &[(f64, f64, f64)], lambda: f64) -> GradHessStats {
    let mut s = GradHessStats::default();
    for &(g, m, w) in rows {
        s.take(g, RowHessian::of_class(sigmoid(m), || m, lambda), w);
    }
    s
}

/// The mean Hessian stands from the `lambda_value` at which the sum meets what
/// the rows ask, and just under it the step is the bound's: for a step up and
/// a step down, over rows on both sides of an even margin. The rows a step
/// moves away from it count in full: at half, a `lambda_value` of 0 would do
/// for the last leaf.
#[test]
fn the_own_hessian_stands_from_where_it_meets_what_the_rows_ask() {
    let mixed = [(0.7, 2.6, 1.0), (0.2, -1.4, 2.0), (0.4, 0.3, 0.5)];
    let away = [(0.86, 1.8, 0.6), (-0.5, -1e-9, 0.4)];
    for (rows, sign) in [(mixed, 1.0), (mixed, -1.0)]
        .iter()
        .map(|(r, s)| (&r[..], *s))
        .chain([(&away[..], 1.0), (&away[..], -1.0)])
    {
        let rows: Vec<_> = rows.iter().map(|r| (sign * r.0, sign * r.1, r.2)).collect();
        let total: f64 = rows.iter().map(|r| r.2).sum();
        let mean = |f: &dyn Fn(f64, f64) -> f64| {
            rows.iter().map(|&(g, m, w)| w * f(g, m)).sum::<f64>() / total
        };
        let (g, h) = (mean(&|g, _| g), mean(&|_, m| hessian(m)));
        // The step is down where the slope is up.
        let q = mean(&|_, m| {
            if (m > 0.0) == (g > 0.0) {
                bound(m)
            } else {
                hessian(m)
            }
        });
        let need = q - h;
        assert!(need > 0.01 && need < 0.11, "{need}");
        for (lambda, want) in [
            (0.0, 2.0 * q),
            (need - 1e-12, 2.0 * q),
            (need + 1e-12, h),
            (0.1099, h),
            (0.11, h),
        ] {
            let leaf = class_leaf(&rows, lambda);
            let v = leaf.delta_pred(lambda);
            let by = -g / (want + lambda);
            assert!(
                (v - by).abs() < 1e-13 * by.abs(),
                "{sign} {lambda}: {v} {by}"
            );
        }
    }
}

/// The greatest need, at a margin of 3.28 for a tree a class and of 4.46 for
/// one tree, a `lambda_value` to either side of it. At the default 0.1 a tree a
/// class needs the bound from 2.52 to 4.30, and one tree nowhere. At 0 one tree
/// needs it from 2.17732, where Newton's method on the log-loss maps a margin
/// to its negative. A step away from an even margin never needs it.
#[test]
fn the_bound_is_needed_where_the_step_could_raise_the_loss() {
    let own = |g: f64, row: RowHessian, lambda: f64| {
        let mut s = GradHessStats::default();
        s.take(g, row, 1.0);
        s.curvature(g < 0.0, lambda) == s.h_mean
    };
    let class = |m: f64, lambda: f64, g: f64| {
        own(g, RowHessian::of_class(sigmoid(m), || m, lambda), lambda)
    };
    let two = |m: f64, lambda: f64, g: f64| own(g, RowHessian::of_two_classes(m, lambda), lambda);
    for s in [1.0, -1.0] {
        let class = |m: f64, lambda: f64| class(s * m, lambda, s);
        let two = |m: f64, lambda: f64| two(s * m, lambda, s);
        assert!(!class(0.1, 0.0) && !class(2.0, 0.0));
        assert!(!class(3.28, 0.1064) && class(3.28, 0.1065));
        assert!(class(2.51, 0.1) && !class(2.53, 0.1));
        assert!(!class(4.29, 0.1) && class(4.31, 0.1));
        assert!(two(2.177, 0.0) && !two(2.178, 0.0));
        assert!(!two(4.46, 0.0434) && two(4.46, 0.0435));
        assert!(MARGINS.iter().all(|&m| two(m, 0.1)));
    }
    for m in MARGINS {
        for lambda in [0.0, 0.04, 0.1] {
            for s in [1.0, -1.0] {
                assert!(class(s * m, lambda, -s) && two(s * m, lambda, -s), "{m}");
            }
        }
    }
}

/// From the `lambda_value` no margin needs the bound at, none is asked for,
/// and the step is Newton's to the bit; under it a margin is.
#[test]
fn a_large_lambda_value_needs_no_margin() {
    let needed = |share: f64| {
        (1..400_000)
            .map(|i| f64::from(i) * 1e-4)
            .map(|m| share * bound(m) - hessian(m))
            .fold(0.0, f64::max)
    };
    let (one, all) = (needed(0.5), needed(1.0));
    assert!((one - 0.043_473).abs() < 1e-5 && one < 0.05, "{one}");
    assert!((all - 0.106_43).abs() < 1e-5 && all < 0.11, "{all}");
    let asked = |lambda: f64| {
        let mut asked = false;
        RowHessian::of_class(
            sigmoid(4.46),
            || {
                asked = true;
                4.46
            },
            lambda,
        );
        asked
    };
    assert!(asked(0.1099) && !asked(0.11) && !asked(1.0));
    for m in MARGINS.iter().flat_map(|&m| [m, -m]) {
        for g in [0.3, -0.3] {
            let p = sigmoid(m);
            let h = p * (1.0 - p);
            let newton = |lambda: f64| -g / (h + lambda + f64::MIN_POSITIVE);
            assert_eq!(
                class_leaf(&[(g, m, 1.0)], 0.11).delta_pred(0.11),
                newton(0.11)
            );
            let mut two = GradHessStats::default();
            two.take(g, RowHessian::of_two_classes(m, 0.05), 1.0);
            assert_eq!(two.delta_pred(0.05), newton(0.05));
        }
    }
}

/// A leaf whose rows' slopes cancel stays where it is, whatever is asked.
#[test]
fn no_slope_is_no_step() {
    for lambda in [0.0, 0.1] {
        let leaf = class_leaf(&[(0.5, 3.0, 1.0), (-0.5, -3.0, 1.0)], lambda);
        assert_eq!(leaf.delta_pred(lambda), 0.0);
        assert_eq!(
            class_leaf(&[(0.0, 800.0, 1.0)], lambda).delta_pred(lambda),
            0.0
        );
    }
}

/// What the rows ask is a weighted mean: two bins merged hold what one of all
/// the rows does, and a row of no weight is in neither.
#[test]
fn what_the_rows_ask_is_their_weighted_mean() {
    let rows = [(0.7, 2.6, 1.0), (0.2, -1.4, 2.0), (0.4, 0.3, 0.5)];
    let all = class_leaf(&rows, 0.0);
    let merged = class_leaf(&rows[..1], 0.0).merge(class_leaf(&rows[1..], 0.0));
    let (up, down) = (
        (hessian(2.6) + 2.0 * bound(1.4) + 0.5 * hessian(0.3)) / 3.5,
        (bound(2.6) + 2.0 * hessian(1.4) + 0.5 * bound(0.3)) / 3.5,
    );
    for s in [all, merged] {
        assert!(
            (s.up - up).abs() < 1e-15 && (s.down - down).abs() < 1e-15,
            "{s:?}"
        );
    }
    let mut with = all;
    let none = RowHessian::of_class(0.5, || 0.0, 0.0);
    assert_eq!(with.take(9.0, none, 0.0), 0.0);
    assert_eq!(with, all);
}

/// Of two classes a leaf's rows share a score: the leaf's step never raises
/// their mean log-loss, whatever share is of each class, and lowers it where
/// the slope is not 0. By the Hessian alone it raises some without end.
#[test]
fn a_leafs_step_never_raises_its_rows_loss() {
    let mut worse_alone = 0;
    for f in MARGINS.iter().flat_map(|&m| [m, -m]) {
        for share in [0.0, 0.01, 0.3, 0.5, 0.9, 1.0] {
            for lambda in [0.0, 0.01, 0.0434] {
                let loss = |z: f64| softplus(z) - share * z;
                let g = sigmoid(f) - share;
                let mut leaf = GradHessStats::default();
                leaf.take(g, RowHessian::of_two_classes(f, lambda), 1.0);
                let v = leaf.delta_pred(lambda);
                assert!(v.is_finite());
                let change = loss(f + v) - loss(f);
                let room = 1e-15 * loss(f).abs().max(1.0);
                let at = format!("f={f} share={share} v={v}: {change}");
                assert!(change <= room, "{at}");
                assert!(
                    change < 0.0 || g.abs() < 1e-3 || change.abs() <= room,
                    "{at}"
                );
                let alone = -g / (hessian(f) + lambda);
                worse_alone += u32::from(loss(f + alone) > loss(f) + 1.0);
            }
        }
    }
    assert!(worse_alone > 10, "{worse_alone}");
}

/// A leaf of rows of one class at a margin of 5 on its side goes on by
/// Newton's step, 1.007, and not by the bound's, a tenth of it.
#[test]
fn a_two_class_leaf_goes_on_toward_its_class_by_newtons_step() {
    for (m, share) in [(5.0, 1.0), (-5.0, 0.0)] {
        let p = SgtTreeParams {
            lambda_value: 0.0,
            ..params(SgtLoss::Logistic)
        };
        let g = sigmoid(m) - share;
        let mut own = GradHessStats::default();
        own.update(g, hessian(m), 1.0);
        let v = p.asked(own, m).delta_pred(0.0);
        assert!(
            (v - (2.0 * share - 1.0) * (1.0 + (-5f64).exp())).abs() < 1e-12,
            "{v}"
        );
        // Rows of the other class bring it back by the bound's.
        let g = sigmoid(m) - (1.0 - share);
        let mut own = GradHessStats::default();
        own.update(g, hessian(m), 1.0);
        let v = p.asked(own, m).delta_pred(0.0);
        assert!((v + g / bound(m)).abs() < 1e-12, "{v}");
    }
}

fn params(loss: SgtLoss) -> SgtTreeParams {
    SgtTreeParams {
        n_features: 1,
        delta: 1e-7,
        grace_period: 200.0,
        init_pred: Some(3.0),
        loss,
        max_depth: DEFAULT_MAX_DEPTH,
        lambda_value: 0.1,
        gamma: 1.0,
        radius: None,
        std_prop: 0.25,
        max_bins: 8,
    }
}

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
    z.iter().map(|v| (v - top).exp() / sum).collect()
}

/// The mean log-loss of rows of the scores `z` in the shares `y`.
fn softmax_loss(z: &[f64], y: &[f64]) -> f64 {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = z.iter().map(|v| (v - top).exp()).sum();
    top + sum.ln() - z.iter().zip(y).map(|(a, b)| a * b).sum::<f64>()
}

/// `ln sum p_k e^(v_k) - sum p_k v_k` and `sum b_k v_k^2`: a row's loss past
/// its slope, and what bounds it, `b_k` the Hessian where `v_k` moves margin
/// `k` away from 0 and else the bound.
fn past_its_slope(z: &[f64], v: &[f64]) -> (f64, f64) {
    let p = softmax(z);
    let to: Vec<f64> = z.iter().zip(v).map(|(z, v)| z + v).collect();
    let (from, to) = (
        softmax_loss(z, &vec![0.0; z.len()]),
        softmax_loss(&to, &vec![0.0; z.len()]),
    );
    let slope: f64 = p.iter().zip(v).map(|(p, v)| p * v).sum();
    let over = (0..z.len())
        .map(|k| {
            let m = margin(z, k, p[k]);
            let b = if (m > 0.0) == (v[k] > 0.0) {
                hessian(m)
            } else {
                bound(m)
            };
            b * v[k] * v[k]
        })
        .sum();
    (to - from - slope, over)
}

/// The inequality the steps of a row's trees together rest on: over rows of 2
/// to 6 classes and any steps it holds, and at two classes, stepped to the
/// mirror of their margin, it is met, so that no smaller curvature would do.
#[test]
fn a_rows_loss_lies_under_the_bound_along_all_its_trees_steps() {
    let mut s = 3u64;
    for i in 0..60_000 {
        let classes = 2 + i % 5;
        let (wide, far) = ([0.3, 2.0, 8.0][i % 3], [0.1, 1.0, 5.0, 20.0][i % 4]);
        let mut draw = |by: f64| -> Vec<f64> {
            (0..classes)
                .map(|_| by * (2.0 * uniform(&mut s) - 1.0))
                .collect()
        };
        let (z, mut v) = (draw(wide), draw(far));
        if i % 2 == 0 {
            // Two scores against each other, the others still.
            v[1] = -v[0];
            v[2..].fill(0.0);
        }
        let (rise, over) = past_its_slope(&z, &v);
        assert!(
            rise <= over * (1.0 + 1e-9) + 1e-13,
            "{z:?} {v:?}: {rise} {over}"
        );
    }
    for m in [0.5, 1.8, 3.28, 5.0] {
        let (rise, over) = past_its_slope(&[m, 0.0], &[-m, m]);
        assert!((rise - over).abs() < 1e-14 * m, "{m}: {rise} {over}");
        assert!(rise > over * (1.0 - 1e-6));
    }
}

/// Rows of one score a tree: their scores, their classes' shares, their
/// weight, and the leaf of each tree they are in.
struct Kind {
    z: Vec<f64>,
    y: Vec<f64>,
    w: f64,
    leaf: Vec<usize>,
}

impl Kind {
    fn root(z: &[f64], y: &[f64], w: f64) -> Self {
        Self {
            z: z.to_vec(),
            y: y.to_vec(),
            w,
            leaf: vec![0; z.len()],
        }
    }
}

/// The step of leaf `at` of class `c`'s tree, from its own sums.
fn leaf_step(rows: &[Kind], c: usize, at: usize, lambda: f64) -> f64 {
    let mut leaf = GradHessStats::default();
    for r in rows.iter().filter(|r| r.leaf[c] == at) {
        let p = softmax(&r.z)[c];
        let row = RowHessian::of_class(p, || margin(&r.z, c, p), lambda);
        leaf.take(p - r.y[c], row, r.w);
    }
    leaf.delta_pred(lambda)
}

/// The rows' loss once each score has moved by `by(row, class)`.
fn rows_loss(rows: &[Kind], by: impl Fn(&Kind, usize) -> f64) -> f64 {
    rows.iter()
        .map(|r| {
            let z: Vec<f64> = (0..r.z.len()).map(|c| r.z[c] + by(r, c)).collect();
            r.w * softmax_loss(&z, &r.y)
        })
        .sum()
}

/// Neither all the leaves of all the trees stepping at once, nor any one of
/// them alone, raises its rows' log-loss: up to 5 kinds of row over up to 3
/// leaves a tree, scores up to hundreds apart, any mix of labels.
#[test]
fn no_softmax_step_raises_its_rows_loss() {
    let mut s = 11u64;
    for classes in [3, 5, 10] {
        for spread in [1.0, 5.0, 40.0, 300.0] {
            for i in 0..300 {
                let leaves = 1 + i % 3;
                let mut pick = |n: usize| (uniform(&mut s) * n as f64) as usize;
                let at: Vec<Vec<usize>> = (0..5)
                    .map(|_| (0..classes).map(|_| pick(leaves)).collect())
                    .collect();
                // One value a leaf, as a tree gives.
                let value: Vec<f64> = (0..classes * leaves)
                    .map(|_| spread * (2.0 * uniform(&mut s) - 1.0))
                    .collect();
                let rows: Vec<Kind> = at[..[1, 2, 5][i % 3]]
                    .iter()
                    .map(|leaf| {
                        let mut y: Vec<f64> =
                            (0..classes).map(|_| uniform(&mut s).powi(6)).collect();
                        let total: f64 = y.iter().sum();
                        y.iter_mut().for_each(|v| *v /= total);
                        Kind {
                            z: (0..classes).map(|c| value[c * leaves + leaf[c]]).collect(),
                            y,
                            w: 0.1 + uniform(&mut s),
                            leaf: leaf.clone(),
                        }
                    })
                    .collect();
                let most = rows_loss(&rows, |_, _| 0.0) + 1e-12 * (1.0 + spread);
                for lambda in [0.0, 0.01, 0.05, 0.1, 0.1064, 0.1099, 0.11, 0.5] {
                    let steps: Vec<Vec<f64>> = (0..classes)
                        .map(|c| {
                            (0..leaves)
                                .map(|l| leaf_step(&rows, c, l, lambda))
                                .collect()
                        })
                        .collect();
                    let all = rows_loss(&rows, |r, c| steps[c][r.leaf[c]]);
                    assert!(all <= most, "{lambda} {steps:?}: {most} to {all}");
                    for (c, l) in (0..classes).flat_map(|c| (0..leaves).map(move |l| (c, l))) {
                        let alone = rows_loss(&rows, |r, k| {
                            f64::from(u8::from(k == c && r.leaf[c] == l)) * steps[c][l]
                        });
                        assert!(alone <= most, "{lambda} {c} {l}: {most} to {alone}");
                    }
                }
            }
        }
    }
}

/// A leaf certain of one class with 1 row in 100 of another. The tree of the
/// other steps up by what those rows ask, and the 99 it steps against ask for
/// the bound too: without them the mean loss goes from 0.400 to 0.905.
#[test]
fn a_certain_leaf_heeds_the_rows_a_step_goes_against() {
    let rows = [
        Kind::root(&[40.0, 0.0, 0.0], &[1.0, 0.0, 0.0], 0.99),
        Kind::root(&[40.0, 0.0, 0.0], &[0.0, 1.0, 0.0], 0.01),
    ];
    let was = rows_loss(&rows, |_, _| 0.0);
    assert!((was - 0.4).abs() < 1e-9);
    for lambda in [0.0, 0.01, 0.05, 0.1] {
        let is = rows_loss(&rows, |_, c| leaf_step(&rows, c, 0, lambda));
        assert!(is < was, "{lambda}: {is}");
    }
}

/// A leaf of two classes in equal parts, both trees stepping, lands on an even
/// margin in one attempt at a `lambda_value` of 0: the bound touches the loss
/// again at the mirror margin and is least midway. By any smaller curvature it
/// passes it, and at just what the rows ask it comes out as far beyond.
#[test]
fn an_even_leaf_lands_on_an_even_margin() {
    for m in [1e-3, 1.0, 1.8, 3.0, 8.0, 30.0, -2.0] {
        let row = [Kind::root(&[m, 0.0, -700.0], &[0.5, 0.5, 0.0], 1.0)];
        let to = m + leaf_step(&row, 0, 0, 0.0) - leaf_step(&row, 1, 0, 0.0);
        assert!(to.abs() < 1e-13 * m.abs() + 1e-15, "{m} to {to}");
    }
}

/// The two sides of a cut stepping opposite ways, each by its own rows and
/// direction: neither side's loss rises, and the change the cut is scored by
/// reads each step, the leaf's own too, at the curvature a step its way is taken
/// at.
#[test]
fn the_sides_of_a_cut_step_by_their_own_direction() {
    let (h, c) = (hessian(3.0), bound(3.0));
    for lambda in [0.0, 0.01, 0.1, 0.108] {
        // Rows at a margin of 3: of the class on one side, of others on the other.
        let g = [sigmoid(3.0) - 1.0, sigmoid(3.0)];
        let [right, wrong] = g.map(|g| class_leaf(&[(g, 3.0, 1.0)], lambda));
        let (up, down) = (right.delta_pred(lambda), wrong.delta_pred(lambda));
        assert!(up > 0.0 && down < 0.0);
        let loss = |v: f64, share: f64| softplus(3.0 + v) - share * (3.0 + v);
        assert!(loss(up, 1.0) < loss(0.0, 1.0) && loss(down, 0.0) < loss(0.0, 0.0));
        // Under `lambda_value` 0.106 the rows ask for the bound's `2 c` down.
        let k_down = if lambda < 0.106 { 2.0 * c } else { h };
        let at = |g: f64, v: f64| g * v + 0.5 * if v > 0.0 { h } else { k_down } * v * v;
        for (side, g) in [(right, g[0]), (wrong, g[1])] {
            for (v, u) in [
                (up, down),
                (down, up),
                (down, 0.5 * down),
                (up, 0.2),
                (-0.3, 0.0),
            ] {
                let want = at(g, v) - at(g, u);
                let got = side.loss_change(v, u, lambda);
                assert!(
                    (got - want).abs() < 1e-14 * (1.0 + want.abs()),
                    "{v} {u}: {got}"
                );
            }
        }
    }
}

/// Leaves of two classes mixed, from scores that a step by their own Hessians
/// threw from one class to the other: they come to the shares, and no step on
/// the way raises the loss.
#[test]
fn a_softmax_leaf_of_two_classes_comes_to_their_shares() {
    for from in [
        [40.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [2.6, 0.0, -30.0],
        [0.0, 0.0, 40.0],
    ] {
        for y in [[0.5, 0.5, 0.0], [0.3, 0.7, 0.0]] {
            let entropy: f64 = -(y[0] * f64::ln(y[0]) + y[1] * f64::ln(y[1]));
            for lambda in [0.0, 0.01, 0.04, 0.05, 0.1] {
                let at = format!("{from:?} {y:?} {lambda}");
                let mut row = [Kind::root(&from, &y, 1.0)];
                let mut last = softmax_loss(&from, &y);
                for _ in 0..200 {
                    let v: Vec<f64> = (0..3).map(|c| leaf_step(&row, c, 0, lambda)).collect();
                    row[0].z.iter_mut().zip(v).for_each(|(z, v)| *z += v);
                    let loss = softmax_loss(&row[0].z, &y);
                    assert!(loss <= last + 1e-12, "{at}: {last} to {loss}");
                    last = loss;
                }
                assert!(last < entropy + 0.01, "{at}: {last}");
            }
        }
    }
}

/// A margin's sigmoid is the class's softmax probability, from the
/// probability and from the scores alike, and where that has rounded to 1 or
/// 0 the margin still has its digits.
#[test]
fn a_margin_is_the_score_against_the_other_classes() {
    let z = [1.0f64, -0.5, 2.0, 2.0];
    let sum: f64 = z.iter().map(|z| z.exp()).sum();
    for c in 0..4 {
        let p = z[c].exp() / sum;
        // At a probability of 1 it reads the scores.
        let (near, far) = (margin(&z, c, p), margin(&z, c, 1.0));
        assert!((near - far).abs() < 1e-14, "{c}: {near} {far}");
        assert!((sigmoid(near) - p).abs() < 1e-15);
    }
    let certain = [900.0, 0.0, 0.0];
    assert!((margin(&certain, 0, 1.0) - (900.0 - 2f64.ln())).abs() < 1e-12);
    assert!((margin(&certain, 1, 0.0) + 900.0).abs() < 1e-12);
    // Either side of 0.9 and of 1e-300.
    for m in [2.19, 2.2, -690.0, -691.0] {
        let z = [m, 0.0];
        assert!(
            (margin(&z, 0, sigmoid(m)) - m).abs() < 1e-13 * m.abs(),
            "{m}"
        );
    }
}

/// A saved tree leaves out what the rows ask of a step where that is their
/// Hessian, and a tree that needs it gets it back to the bit. A file with one
/// of the two columns, or with too few numbers in them, is refused.
#[test]
fn a_saved_tree_holds_the_bounds_only_where_a_row_asks_for_one() {
    let tree = |lambda: f64| {
        let p = SgtTreeParams {
            lambda_value: lambda,
            ..params(SgtLoss::Softmax)
        };
        let mut t = SgtTree::new(p);
        for i in 0..50 {
            let row = RowHessian::of_class(sigmoid(3.0), || 3.0, lambda);
            t.update_with_grad_hess(&[f64::from(i % 5)], 0.5, row, 1.0, p, u64::MAX);
        }
        t
    };
    for (lambda, held) in [(0.1, true), (0.11, false)] {
        let t = tree(lambda);
        let json = serde_json::to_value(&t).unwrap();
        for part in ["since", "slot_gh"] {
            assert_eq!(json[part].get("up").is_some(), held, "{lambda} {part}");
            assert_eq!(json[part].get("down").is_some(), held, "{lambda} {part}");
        }
        // No row before the last attempt: nothing to say.
        assert!(json["stats"].get("up").is_none());
        assert_eq!(serde_json::from_value::<SgtTree>(json).unwrap(), t);
    }
    for part in ["since", "slot_gh"] {
        for cut in [
            |c: &mut serde_json::Value| drop(c.as_object_mut().unwrap().remove("up")),
            |c: &mut serde_json::Value| drop(c["down"].as_array_mut().unwrap().pop()),
        ] {
            let mut json = serde_json::to_value(tree(0.1)).unwrap();
            cut(&mut json[part]);
            let e = serde_json::from_value::<SgtTree>(json).unwrap_err();
            assert!(
                e.to_string().contains("the columns differ in length"),
                "{e}"
            );
        }
    }
}
