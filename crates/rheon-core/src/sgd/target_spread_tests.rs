//! `sgd` in the target's own units, and its gate on an unstable rate
//! (`SgdCfg::target_spread`; docs/PLAN.md task 278, D1, D2, D8 and D-S):
//! the squared and Huber losses' clip and AdaGrad's epsilon scale with the
//! target, to the bit, where they were constants in its units; the
//! intercept takes the running mean's step while it is the larger, the
//! first learned row's whole residual, so a level never passes through the
//! slopes' steps; and a target whose recent steps' gains say the rate is
//! past its stability bound has its predictions withheld, by `step` and
//! `predict` alike, while its fit learns as it would have.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(loss: SgdLoss, schedule: LearningRate, learning_rate: f64) -> SgdCfg {
    SgdCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(300.0),
        loss,
        learning_rate,
        schedule,
        l2: 0.0,
        min_weight: 3.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale: if matches!(loss, SgdLoss::Huber { .. }) {
            crate::HuberScale::Mad
        } else {
            crate::HuberScale::Rms
        },
        huber_scale_decay: None,
        refit_rows: 0,
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// One row: the features and the target.
type Row = ([f64; 3], f64);

/// Three features at their own levels and scales, a target at `level` with
/// uniform noise and, every 23rd row, an outlier of +40: no libm on the
/// path, so the bits are every platform's.
fn rows(n: usize, level: f64) -> Vec<Row> {
    let mut s = 5u64;
    (0..n)
        .map(|i| {
            let x = [
                0.5 + lcg(&mut s),
                -2.0 + 3.0 * lcg(&mut s),
                4.0 + 0.5 * lcg(&mut s),
            ];
            let out = if i % 23 == 7 { 40.0 } else { 0.0 };
            let y = level + 0.3 + 1.5 * x[0] - 0.7 * x[1] + 2.0 * x[2] + 0.5 * lcg(&mut s) + out;
            (x, y)
        })
        .collect()
}

/// The predictions and, after the last row, the coefficients of `cfg` over
/// `rows` with the target scaled by `c`.
fn run(cfg: &SgdCfg, rows: &[Row], c: f64) -> (Vec<f64>, Vec<f64>) {
    let mut m = Sgd::new(cfg.clone()).unwrap();
    let pred = rows
        .iter()
        .map(|(x, y)| m.step(x, &[Some(y * c)], 1.0, 1.0).pred[0])
        .collect();
    (pred, m.coefficients()[0].clone())
}

/// How many entries of `a` and `b` differ in their bits.
fn differ(a: &[f64], b: &[f64]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn scaled(v: &[f64], c: f64) -> Vec<f64> {
    v.iter().map(|f| f * c).collect()
}

/// A power of two is exact, and nothing in the target's units remains, so a
/// target scaled by `2^±20` fits as the unscaled one scaled, to the bit:
/// under the squared and Huber losses with a clip that binds (0.5 of the
/// target's spread), and under AdaGrad, whose epsilon was `1e-8` in the
/// gradient's units. Off (a state before schema 64) neither holds: the clip
/// binds on one scale and not the other, and the epsilon is 1e-8 of a
/// gradient near 1e-6.
#[test]
fn the_clip_and_adagrads_epsilon_scale_with_the_target_to_the_bit() {
    let rows = rows(600, 0.0);
    let cases = [
        ("squared", SgdLoss::Squared, LearningRate::Constant, 0.05),
        (
            "huber",
            SgdLoss::Huber { delta: 1.345 },
            LearningRate::InvScaling { power: 0.5 },
            0.1,
        ),
        ("adagrad", SgdLoss::Squared, LearningRate::AdaGrad, 0.1),
    ];
    for (what, loss, schedule, lr) in cases {
        let mut tight = cfg(loss, schedule, lr);
        tight.clip_gradient = 0.5;
        // The evidence the clip binds: without it the fit is another.
        let free = SgdCfg {
            clip_gradient: f64::INFINITY,
            ..tight.clone()
        };
        let (p, _) = run(&tight, &rows, 1.0);
        assert!(
            differ(&p, &run(&free, &rows, 1.0).0) > 0,
            "{what}: the clip never bound"
        );
        for k in [-20, 20] {
            let c = 2f64.powi(k);
            // AdaGrad's step is the rate in the coefficient's units.
            let at = |mut cfg: SgdCfg| {
                if matches!(schedule, LearningRate::AdaGrad) {
                    cfg.learning_rate = lr * c;
                }
                cfg
            };
            for base in [&tight, &free] {
                let (p0, b0) = run(base, &rows, 1.0);
                let (p0, b0) = (scaled(&p0, c), scaled(&b0, c));
                let (p1, b1) = run(&at(base.clone()), &rows, c);
                assert_eq!(differ(&p1, &p0), 0, "{what} at 2^{k}: predictions");
                assert_eq!(differ(&b1, &b0), 0, "{what} at 2^{k}: coefficients");
            }
            let old = SgdCfg {
                target_spread: false,
                ..tight.clone()
            };
            let (p0, _) = run(&old, &rows, 1.0);
            let (p1, _) = run(&at(old), &rows, c);
            assert!(
                differ(&p1, &scaled(&p0, c)) > 0,
                "{what} at 2^{k}: a state before schema 64 fitted otherwise"
            );
        }
    }
}

/// A target's first learned row sets the intercept to its own value, whatever
/// coordinates it is held in, and moves nothing else; a zero-weight row or a
/// null target before it is not that row. A level then moves the fit by
/// rounding alone. The log and logit links and a fit without an intercept
/// take no such row.
#[test]
fn a_targets_first_learned_row_sets_the_intercept() {
    for standardize in [true, false] {
        let mut m = Sgd::new(SgdCfg {
            standardize,
            min_weight: 0.0,
            ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.05)
        })
        .unwrap();
        let x = [1.0, -2.0, 3.0];
        m.step(&x, &[None], 1.0, 1.0);
        m.step(&x, &[Some(5.0)], 1.0, 0.0);
        assert_eq!(m.coefficients()[0], vec![0.0; 4], "not yet a learned row");
        m.step(&x, &[Some(1000.0)], 1.0, 1.0);
        let b = m.coefficients()[0].clone();
        assert_eq!(
            &b[1..],
            &[0.0; 3],
            "standardize {standardize}: the slopes moved"
        );
        assert_eq!(b[0], 1000.0, "standardize {standardize}");
        // The next row steps: its residual is the level's no more.
        let p = m.step(&[2.0, 0.0, 1.0], &[Some(1001.0)], 1.0, 1.0).pred[0];
        assert_eq!(p, 1000.0, "standardize {standardize}");
    }
    for (what, loss, intercept) in [
        ("poisson", SgdLoss::Poisson, true),
        ("logistic", SgdLoss::Logistic, true),
        ("no intercept", SgdLoss::Squared, false),
    ] {
        // A rate at which no row's step reaches its cap, so the two agree
        // to the bit but for the level.
        let mut m = Sgd::new(SgdCfg {
            fit_intercept: intercept,
            standardize: false,
            ..cfg(loss, LearningRate::Constant, 0.01)
        })
        .unwrap();
        let mut plain = Sgd::new(SgdCfg {
            target_spread: false,
            ..m.cfg().clone()
        })
        .unwrap();
        for (x, y) in rows(5, 0.0) {
            let y = (y > 0.0) as u8 as f64;
            m.step(&x, &[Some(y)], 1.0, 1.0);
            plain.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.coefficients(), plain.coefficients(), "{what}");
    }
    // The level: every residual the same but for the level's rounding.
    let base = cfg(
        SgdLoss::Squared,
        LearningRate::InvScaling { power: 1.0 },
        1.0,
    );
    let rows0 = rows(2000, 0.0);
    let rows1 = rows(2000, 1e6);
    let (p0, b0) = run(&base, &rows0, 1.0);
    let (p1, b1) = run(&base, &rows1, 1.0);
    let worst = p0
        .iter()
        .zip(&p1)
        .filter(|(a, _)| a.is_finite())
        .map(|(a, b)| (b - 1e6 - a).abs())
        .fold(0.0, f64::max);
    // A few ulps of the level a row, kept as the steps keep a residual:
    // measured 2.3e-8 (2026-10-26), against the 9.8e5 the slopes' steps
    // carried off the level before.
    assert!(worst < 1e-6, "{worst}");
    assert!((b1[0] - 1e6 - b0[0]).abs() < 1e-6);
    for j in 1..4 {
        assert!(
            (b1[j] - b0[j]).abs() < 1e-9,
            "slope {j}: {} {}",
            b1[j],
            b0[j]
        );
    }
}

/// The level and the target's spread go through a save and a load: the
/// restored model fits as the one that went on.
#[test]
fn the_level_and_the_spread_survive_a_save() {
    let rows = rows(300, 0.0);
    let mut m = Sgd::new(SgdCfg {
        standardize: false,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.15)
    })
    .unwrap();
    for (x, y) in &rows[..150] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let mut back = Sgd::restore(&m.state()).unwrap();
    for (x, y) in &rows[150..] {
        let a = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let b = back.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(m.coefficients(), back.coefficients());
}

/// The value half of the weight of `rows`, in order, lies on either side of:
/// each row's weight centred on its value, on straight lines between.
fn half_weight(rows: &[(f64, f64)]) -> f64 {
    let centre = |i: usize| rows[..i].iter().map(|r| r.1).sum::<f64>() + rows[i].1 / 2.0;
    let half = rows.iter().map(|r| r.1).sum::<f64>() / 2.0;
    let i = (0..rows.len())
        .filter(|&i| centre(i) <= half)
        .max()
        .unwrap_or(0);
    let Some(next) = rows.get(i + 1) else {
        return rows[i].0;
    };
    let t = ((half - centre(i)) / (centre(i + 1) - centre(i))).max(0.0);
    (1.0 - t) * rows[i].0 + t * next.0
}

/// The level's rule, by hand, on rows whose features are 0, so no slope
/// moves and the intercept's recursion is the whole fit: `a = w / Σw` with
/// the row in, the step `−a·d` under the squared and Huber losses while
/// the rate's gain on the intercept, `lr·w/u` with `u = Σλ^a w/Σλ^a`
/// the weights' own size (PLAN 788, decayed as the target's weight is), is
/// below the mean's, `lr·Σw/u < 1`, or
/// the target's spread is not yet known, `(n − 1)·0.3² < 2` with `n`
/// Kish's count; the step to the rows' weighted median under the sign-valued
/// losses while it is not (PLAN 985), to the last digits here and in full in
/// `level_start_tests.rs`;
/// the first row's step alone, and the gradient's step after, for good once
/// the level has settled; the weights uneven, a zero weight and a null
/// target among them, which the level does not count.
#[test]
fn the_intercept_takes_the_running_means_step_while_it_is_the_larger() {
    let x = [0.0; 3];
    for (what, loss, lr) in [
        ("squared", SgdLoss::Squared, 0.01),
        ("squared at a rate past 1/22", SgdLoss::Squared, 0.2),
        ("huber", SgdLoss::Huber { delta: 1.345 }, 0.01),
        ("quantile", SgdLoss::Quantile { tau: 0.7 }, 0.01),
    ] {
        let mut m = Sgd::new(SgdCfg {
            standardize: false,
            min_weight: 0.0,
            ..cfg(loss, LearningRate::Constant, lr)
        })
        .unwrap();
        let mut s = 3u64;
        let (mut b0, mut w_sum, mut w2_sum) = (0.0f64, 0.0f64, 0.0f64);
        let (mut by_mean, mut by_rate) = (0, 0);
        let mut settled = false;
        // The weights' own size, kept as the model keeps it (a running
        // mean over the target's weight, aged by each row's clock as that
        // weight is).
        let (mut unit, mut w_t) = (1.0f64, 0.0f64);
        let mut taken: Vec<(f64, f64)> = Vec::new();
        for i in 0..300 {
            let w = if i % 13 == 5 {
                0.0
            } else {
                0.5 + lcg(&mut s).abs()
            };
            let y = (i % 17 != 9).then(|| 40.0 + 3.0 * lcg(&mut s));
            let scale = m.scale(0);
            let p = m.step(&x, &[y], 1.0, w).pred[0];
            assert_eq!(p.to_bits(), b0.to_bits(), "{what}, row {i}: the prediction");
            // `black_box`: as a constant, `factor(1.0)` is folded at
            // opt-level 1 by the compiler's own `exp2`, where the model calls
            // the platform's at run time; on Windows Server 2022
            // (`ucrtbase.dll`) the two differ by an ulp at `-1/300`, and the
            // replica drifted an ulp from the model at row 108.
            let lam = std::hint::black_box(Decay::Halflife(300.0)).factor(1.0);
            let held = lam * w_t;
            w_t = held;
            let Some(y) = y.filter(|_| w > 0.0) else {
                continue;
            };
            let first = w_sum == 0.0;
            w_sum += w;
            w2_sum += w * w;
            unit = crate::own_size::after(unit, held, w);
            w_t += w;
            let a = w / w_sum;
            let young = (w_sum * w_sum / w2_sum - 1.0) * (0.3 * 0.3) < 2.0;
            let d = m.dloss(p, y, scale);
            let (level, warm) = match loss {
                SgdLoss::Squared | SgdLoss::Huber { .. } => {
                    (-a * d, young || lr * (w_sum / unit) < 1.0)
                }
                _ => {
                    taken.push((y, w));
                    taken.sort_by(|a, b| a.0.total_cmp(&b.0));
                    (half_weight(&taken) - p, young)
                }
            };
            settled |= !first && !warm;
            let median = matches!(loss, SgdLoss::Quantile { .. }) && (first || warm) && !settled;
            if median {
                // The pairs past the cap are merged, so the last rows' medians
                // are near the longhand one and not it.
                let got = m.coefficients()[0][0];
                let near = if taken.len() <= 24 { 1e-12 } else { 0.5 };
                assert!((got - (b0 + level)).abs() <= near, "{what}, row {i}: {got}");
                b0 = got;
                by_mean += 1;
                continue;
            }
            if first || (warm && !settled) {
                b0 += level;
                by_mean += 1;
            } else {
                b0 -= lr * (d * (w / unit)).clamp(-f64::INFINITY, f64::INFINITY);
                by_rate += 1;
            }
            assert_eq!(
                m.coefficients()[0][0].to_bits(),
                b0.to_bits(),
                "{what}, row {i}"
            );
        }
        println!("{what}: {by_mean} rows by the running mean, {by_rate} by the rate");
        assert!(by_mean > 10 && by_rate > 100, "{what}: both steps ran");
    }
}

/// The two gains on the intercept are compared as gains (review 584,
/// M6-5): the running mean's `w / W` against the rate's `lr · w / u`, the
/// row's weight read over the weights' own size `u` (PLAN 788), so the
/// mean's step is taken while `lr · W / u < 1`, at every scale of the
/// weights. At a constant weight of 1/8, `u = 1/8`, and a rate of 0.01 that
/// is rows 1 to 99, as at a weight of 1: the rate's step is `lr·d` whatever
/// the weights' unit. (Read in the weight's own units the rate's step was
/// eight times smaller, `lr·d/8`, and the mean's was taken to row 799.)
/// From row 100 the rate's step, for good. Rows whose features are 0, so
/// the intercept is the whole fit.
#[test]
fn the_level_compares_the_two_gains_on_the_intercept() {
    let x = [0.0; 3];
    let lr = 0.01;
    let w = 0.125;
    let mut m = Sgd::new(SgdCfg {
        standardize: false,
        min_weight: 0.0,
        clip_gradient: f64::INFINITY,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, lr)
    })
    .unwrap();
    let mut s = 9u64;
    let mut b0 = 0.0f64;
    let mut w_sum = 0.0f64;
    for n in 1..=900u32 {
        let y = 40.0 + 3.0 * lcg(&mut s);
        let p = m.step(&x, &[Some(y)], 1.0, w).pred[0];
        let d = p - y;
        w_sum += w;
        if n == 1 {
            b0 = y;
        } else if lr * (w_sum / w) < 1.0 {
            b0 += -(w / w_sum) * d;
        } else {
            b0 += -(lr * (d * (w / w)));
        }
        assert_eq!(m.coefficients()[0][0].to_bits(), b0.to_bits(), "row {n}");
        assert_eq!(m.level[0].done, n >= 100, "row {n}");
    }
}

/// Task 281 (mutants): a weight so small that its square underflows in a
/// double is counted as a row, its square kept at a power of two of its own
/// (review 2026-11-23, REG-12; it once left `Σw²` at 0 and the count 0 for
/// good): the level is young, and the intercept takes the running mean's
/// step, `−(w/Σw)·d`, not the rate's, whose step at such a weight is
/// nothing.
#[test]
fn a_weight_whose_square_underflows_counts_as_a_young_level() {
    let x = [0.0; 3];
    let w = 1e-170;
    let mut m = Sgd::new(SgdCfg {
        standardize: false,
        min_weight: 0.0,
        // A rate above every gain here, so the count alone keeps the
        // level warm.
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.9)
    })
    .unwrap();
    let mut b0 = 0.0f64;
    let mut w_sum = 0.0f64;
    for (n, y) in [40.0, 44.0, 38.0, 41.0].into_iter().enumerate() {
        let p = m.step(&x, &[Some(y)], 1.0, w).pred[0];
        w_sum += w;
        if n == 0 {
            b0 = y;
        } else {
            b0 += -(w / w_sum) * (p - y);
        }
        let rows = (n + 1) as f64;
        assert!(
            (m.level[0].count() - rows).abs() < 1e-12,
            "a row each, row {n}"
        );
        assert_eq!(m.coefficients()[0][0].to_bits(), b0.to_bits(), "row {n}");
    }
}

/// Task 281 (mutants): AdaGrad's step is 0 where its denominator is: under
/// `target_spread` the epsilon is 0 before the target has a spread, and a
/// gradient below `1e-162` has a square that underflows to 0, so the
/// first row's slope steps nothing, where `lr / 0 · g` would make it
/// infinite.
#[test]
fn adagrads_step_is_nothing_where_its_denominator_is_zero() {
    let mut m = Sgd::new(SgdCfg {
        n_features: 1,
        fit_intercept: false,
        standardize: false,
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::AdaGrad, 0.1)
    })
    .unwrap();
    assert_eq!(m.unit(0), 0.0, "no spread yet: the epsilon is 0");
    m.step(&[1.0], &[Some(1e-170)], 1.0, 1.0);
    assert_eq!(m.g2[0][0], 0.0, "the gradient's square underflowed");
    assert_eq!(m.coefficients()[0], vec![0.0]);
}

/// A row whose step is refused, for a gradient that is not a finite number,
/// teaches nothing: not the coefficients, and not the level's weight or the
/// unstable rate's sums either, which learn only where the step is taken.
/// Without a clip, a row at `x = 1e100` whose prediction is already near
/// `1e298` has a slope gradient of `inf`; the row before it, whose step was
/// taken, moved the level, so the path is live.
#[test]
fn a_refused_step_does_not_move_the_level() {
    let mut m = Sgd::new(SgdCfg {
        standardize: false,
        min_weight: 0.0,
        clip_gradient: f64::INFINITY,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.01)
    })
    .unwrap();
    m.step(&[1.0, 1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
    let level = m.level[0];
    m.step(&[1e100, 0.0, 0.0], &[Some(1e100)], 1.0, 1.0);
    assert_ne!(m.level[0], level, "the taken step's level");
    // The capped step keeps a fit inside the input bound from such a
    // gradient, so the slope is set by hand to a fit thrown far off: at
    // `1e200` the row's prediction is `1e300` and the slope's gradient,
    // `d·x`, is past the doubles.
    m.beta[0][1] = 1e200;
    let (beta, level) = (m.beta.clone(), m.level[0]);
    m.step(&[1e100, 0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.beta, beta, "the refused row moved the fit");
    assert_eq!(m.level[0], level, "the refused row moved the level");
}

/// A model read straight from its serde form, as `ModelState::Sgd` holds
/// it, without `restore` to size its scratch, steps as the model it was
/// written from does, to the bit (task 315; the survivor `<` → `==` of the
/// step's scratch check): without a scaler nothing else sizes the buffer
/// the one-pass step writes the slopes' new values into.
#[test]
fn a_model_read_without_restore_steps_as_its_original() {
    let rows = rows(300, 0.0);
    for fit_intercept in [true, false] {
        let mut m = Sgd::new(SgdCfg {
            standardize: false,
            fit_intercept,
            ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
        })
        .unwrap();
        for (x, y) in &rows[..100] {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut back: Sgd = rmp_serde::from_slice(&bytes).unwrap();
        assert!(back.dbuf.is_empty(), "the scratch is not written");
        for (i, (x, y)) in rows[100..].iter().enumerate() {
            let a = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let b = back.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "intercept {fit_intercept}, row {i}"
            );
        }
        assert_eq!(m.beta, back.beta, "intercept {fit_intercept}");
    }
}

/// M6-4 (review 584): the running sums `sgd` loads are held to finite and
/// at least 0, as `ftrl`'s are: AdaGrad's `g2`, the weights, Huber's `s²`
/// and its weight, and the level's sums. A NaN in `g2` refused every later
/// step for good with no notice; a NaN `w_target` failed `min_weight` for
/// ever.
#[test]
fn state_3_a_running_sum_no_stream_writes_is_refused_on_load() {
    let huber = SgdLoss::Huber { delta: 1.345 };
    let mut ada = Sgd::new(cfg(huber, LearningRate::AdaGrad, 0.1)).unwrap();
    for (x, y) in rows(40, 3.0) {
        ada.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(!ada.level.is_empty() && !ada.sig2.is_empty() && !ada.g2.is_empty());
    assert!(Sgd::restore(&ada.state()).is_ok());
    type Edit = (&'static str, fn(&mut Sgd, f64));
    let edits: [Edit; 7] = [
        ("g2", |m, v| m.g2[0][1] = v),
        ("w_sum", |m, v| m.w_sum = v),
        ("w_target", |m, v| m.w_target[0] = v),
        ("sig2", |m, v| m.sig2[0] = v),
        ("wsig", |m, v| m.wsig[0] = v),
        ("level w", |m, v| m.level[0].w = v),
        ("level w2", |m, v| m.level[0].w2 = v),
    ];
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for (name, edit) in edits {
            let mut damaged = ada.clone();
            edit(&mut damaged, bad);
            match Sgd::restore(&damaged.state()) {
                Err(StateError::Invalid(e)) => {
                    assert!(e.contains("running sums"), "{name} {bad}: {e}");
                }
                other => panic!("{name} = {bad}: expected refusal, got {other:?}"),
            }
            let bytes = rmp_serde::to_vec_named(&damaged).unwrap();
            assert!(
                rmp_serde::from_slice::<Sgd>(&bytes).is_err(),
                "{name} = {bad} read back"
            );
        }
    }
}

/// A count of a target's repeats is the epsilon-insensitive loss's alone, one
/// a target, and of the forms a stream writes: any other is refused.
#[test]
fn repeats_are_loaded_only_where_a_tube_is_drawn() {
    let fed = |loss: SgdLoss| {
        let mut m = Sgd::new(cfg(loss, LearningRate::Constant, 0.1)).unwrap();
        for (x, y) in rows(9, 3.0) {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m
    };
    let tube = fed(SgdLoss::EpsilonInsensitive { eps: 0.1 });
    let with = |m: &Sgd, saved: &str| {
        let mut m = m.clone();
        m.repeats = serde_json::from_str(saved).unwrap();
        Sgd::restore(&m.state())
    };
    for good in ["[]", "[[]]", "[[1.0]]", "[[1.0, 2.0]]"] {
        assert!(with(&tube, good).is_ok(), "{good}");
    }
    for bad in ["[[1.0], [1.0]]", "[[1.0, null]]", "[[1.0, 0.0]]"] {
        assert!(
            matches!(with(&tube, bad), Err(StateError::Invalid(_))),
            "{bad}"
        );
    }
    let squared = fed(SgdLoss::Squared);
    assert!(squared.repeats.is_empty() && with(&squared, "[]").is_ok());
    assert!(matches!(
        with(&squared, "[[1.0]]"),
        Err(StateError::Invalid(_))
    ));
}

/// The young rows of a tube's spread are the epsilon-insensitive loss's
/// alone: a state of it loads with them, and one that holds them for another
/// loss, or for more targets than it has, is refused.
#[test]
fn young_rows_are_loaded_only_where_a_tube_is_drawn() {
    let tube = SgdLoss::EpsilonInsensitive { eps: 0.1 };
    let fed = |loss: SgdLoss| {
        let mut m = Sgd::new(cfg(loss, LearningRate::Constant, 0.1)).unwrap();
        for (x, y) in rows(9, 3.0) {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m
    };
    let good = fed(tube);
    assert!(!good.young_spread.is_empty());
    assert_eq!(Sgd::restore(&good.state()).unwrap(), good);
    let refused = |m: &Sgd| match Sgd::restore(&m.state()) {
        Err(StateError::Invalid(e)) => {
            assert!(
                e.contains("first rows it holds for a target's spread"),
                "{e}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    };
    for loss in [SgdLoss::Squared, SgdLoss::Huber { delta: 1.345 }] {
        let mut m = fed(loss);
        assert!(m.young_spread.is_empty() && !m.spread.is_empty());
        m.young_spread = good.young_spread.clone();
        refused(&m);
    }
    let mut m = good;
    let (mut spread, mut young) = (TargetSpread::new(2), YoungSpreads::default());
    spread.learn(
        0,
        Some(1.0),
        1.0,
        1.0,
        Hold::usual(&mut young, &mut Repeats::default()),
    );
    m.young_spread = young;
    refused(&m);
}
