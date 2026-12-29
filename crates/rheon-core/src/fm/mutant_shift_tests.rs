//! A move of the centres and a target's gains (mutation testing of
//! `Fm::shift` and `Fm::gains`).

use super::*;

/// A two-feature model of one factor, its latents and pairs' unit as given.
fn pairs(v: f64, pair: f64) -> Fm {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 1,
        ..FmCfg::default()
    })
    .unwrap();
    m.latent[0] = vec![v, v];
    m.target[0].pair = pair;
    m
}

fn moved(m: &Fm, shift: [f64; 2], beta: [f64; 3]) -> [f64; 3] {
    let mut out = beta;
    m.shift(0, &shift, &[], &mut Vec::new(), &mut Vec::new(), &mut out);
    out
}

/// A move of the centres leaves the weights where the moved level would not
/// be a double, and where a moved weight would not.
#[test]
fn a_move_that_would_leave_the_doubles_leaves_the_weights() {
    // An ordinary move, for scale: each weight gains the other's pair times
    // its move, and the level `κ (w + U/2)`.
    let m = pairs(2.0, 1.0);
    assert_eq!(moved(&m, [0.5, 0.25], [1.0, 3.0, 5.0]), [4.25, 4.0, 7.0]);
    // The level overflows while each weight stays finite.
    let m = pairs(0.0, 0.0);
    let beta = [0.0, 1e300, 1e300];
    assert_eq!(moved(&m, [1e10, 1e10], beta), beta);
    // A weight overflows while the level, at half the slopes' move, stays
    // finite: `v² · 0.25 = 1e308` added to a weight of 1e308.
    let m = pairs(2e154, 1.0);
    let beta = [0.0, 1e308, 1e308];
    assert_eq!(moved(&m, [0.25, 0.25], beta), beta);
}

/// `inv_scaling` at its power of 1 takes the rate without `powf`; at another
/// power it takes `powf`.
#[test]
fn the_rate_at_power_one_is_taken_without_powf() {
    for (power, taken) in [(1.0, 1), (0.5, 0)] {
        let mut m = Fm::new(FmCfg {
            n_features: 2,
            n_factors: 2,
            schedule: LearningRate::InvScaling { power },
            ..FmCfg::default()
        })
        .unwrap();
        let before = BY_ONE.with(std::cell::Cell::get);
        m.step(&[0.5, -0.5], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(
            BY_ONE.with(std::cell::Cell::get) - before,
            taken,
            "power {power}"
        );
    }
}

/// After a gap that forgets every row, a heavy row is one row's weight: the
/// target's bound holds it at the variance it would double, against a history
/// of one such row, or of all the target has had where that is less.
#[test]
fn after_a_gap_that_forgets_the_bound_reads_the_rows_own_weight() {
    for (rows, held) in [(300, 100.0_f64), (20, 20.0)] {
        let mut m = Fm::new(FmCfg {
            n_features: 2,
            n_factors: 2,
            decay: Decay::Halflife(10.0),
            ..FmCfg::default()
        })
        .unwrap();
        for i in 0..rows {
            let t = f64::from(i);
            let y = if i % 2 == 0 { 1.0 } else { -1.0 };
            m.step(&[t.sin(), t.cos()], &[Some(y)], 1.0, 1.0);
        }
        let t = m.target[0].clone();
        assert!(t.known());
        let sd = t.var.sqrt();
        // The gap's factor is 0; the row weighs 100, and is 2 spreads out.
        let y = t.mean + 2.0 * sd;
        m.step(&[0.5, -0.5], &[Some(y)], 1e6, 100.0);
        let new = 100.0 / (held + 100.0);
        // `ν d² > s²` with `ν = new`: read at `m + s/√ν`, the mean moving by
        // `ν` of that.
        assert!(new * 4.0 > 1.0, "past the bound");
        let want = t.mean + new.sqrt() * sd;
        assert!(
            (m.target[0].mean - want).abs() < 1e-12,
            "{rows} rows: {} against {want}",
            m.target[0].mean
        );
    }
}

/// A fitted model whose target has a level of 0, the variance `var` and, after
/// its last row, the run's square `run`, over a weight of 3: a row of weight 1
/// then has a share of 1/4, so one 2 out has `ν d² = 1` to the bit.
fn bound_at_one(var: f64, run: f64) -> Fm {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 2,
        ..FmCfg::default()
    })
    .unwrap();
    for i in 0..50 {
        let t = f64::from(i);
        m.step(&[t.sin(), t.cos()], &[Some(t.sin())], 1.0, 1.0);
    }
    m.w_target[0] = 3.0;
    let t = &mut m.target[0];
    (t.mean, t.var, t.run) = (0.0, var, run);
    // Known: a normal spread over many rows.
    (t.mad, t.crowd) = (0.8 * var.sqrt(), 0.01);
    m
}

/// The target after a row 2 out: `(its mean, its run, whether it was held)`.
fn after_two_out(mut m: Fm) -> (f64, f64, bool) {
    let passed = m.rows_passed_over();
    m.step(&[0.1, -0.1], &[Some(2.0)], 1.0, 1.0);
    let t = &m.target[0];
    (t.mean, t.run, m.rows_passed_over() > passed)
}

/// The target's bound is strict: a row whose `ν d²` is just the variance is
/// read as it is and starts no run, and one that is just what a run has to
/// pass is let in.
#[test]
fn a_row_at_the_targets_bound_or_the_runs_is_learned_as_it_is() {
    // `ν d² = s² = 1`.
    assert_eq!(after_two_out(bound_at_one(1.0, 0.0)), (0.5, 0.0, false));
    // A run whose square the row meets exactly, `ν d² = 1` past `s² = 0.5`.
    assert_eq!(after_two_out(bound_at_one(0.5, 1.0)), (0.5, 0.0, false));
    // Past it, the row is held: nothing moves, and the run's square doubles.
    assert_eq!(after_two_out(bound_at_one(0.5, 0.75)), (0.0, 1.5, true));
}

/// A target with no spread holds back no row, whatever run its state has.
#[test]
fn a_target_without_a_spread_holds_back_no_row() {
    assert_eq!(after_two_out(bound_at_one(0.0, 0.5)), (0.5, 0.0, false));
}

/// The cap's bound spares the exact sums of the partners on a row it shows to
/// be ordinary: they are read only where the bound says the step may
/// overshoot.
#[test]
fn the_partners_are_read_only_where_the_bound_says_the_step_may_overshoot() {
    // The exact passes over rows `from..to` of one stream.
    let passes = |learning_rate: f64, from: u32, to: u32| {
        let mut m = Fm::new(FmCfg {
            n_features: 3,
            n_factors: 2,
            learning_rate,
            ..FmCfg::default()
        })
        .unwrap();
        let mut counted = 0;
        for i in 0..to {
            let t = f64::from(i);
            let x = [t.sin(), (0.7 * t).cos(), (1.9 * t).sin()];
            let y = x[0] + 0.5 * x[1] * x[2];
            let before = EXACT.with(std::cell::Cell::get);
            m.step(&x, &[Some(y)], 1.0, 1.0);
            if i >= from {
                counted += EXACT.with(std::cell::Cell::get) - before;
            }
        }
        counted
    };
    // A slow rate leaves the cap at 1, which the bound alone shows.
    let spared = passes(0.1, 200, 600);
    assert!(spared * 4 < 400, "{spared} exact passes over 400 rows");
    // At 100 the rate is above 1 while the features' own share is about 3:
    // `q > 1` on ordinary rows, which read the partners.
    assert!(passes(100.0, 20, 80) > 0);
}

/// A step is refused only where a number it leaves is not finite: features in
/// units of 2^-328, where the latents are some 1e98 and their squares 1e196,
/// and a target in units of 2^329 are fitted as in units of 1.
#[test]
fn a_fit_in_extreme_units_is_the_fit_in_units_of_one() {
    let fit = |xs: f64, ys: f64| {
        let mut m = Fm::new(FmCfg {
            n_features: 2,
            n_factors: 3,
            ..FmCfg::default()
        })
        .unwrap();
        (0..400)
            .map(|i| {
                let t = f64::from(i);
                let x = [t.sin(), (0.7 * t).cos()];
                // A level, so that the intercept is as large as the target.
                let y = 1.0 + x[0] + x[0] * x[1];
                m.step(&[x[0] * xs, x[1] * xs], &[Some(y * ys)], 1.0, 1.0)
                    .pred[0]
                    / ys
            })
            .collect::<Vec<_>>()
    };
    let one = fit(1.0, 1.0);
    let far = fit(2f64.powi(-328), 2f64.powi(329));
    for (i, (a, b)) in one.iter().zip(&far).enumerate() {
        assert!(
            (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-9 * (1.0 + a.abs()),
            "row {i}: {a} against {b}"
        );
    }
}

/// Coefficients that are finite are stepped, however large: here an intercept
/// of 1e150 beside weights of 1e200, whose product is past the doubles while
/// no number the step leaves is. The row sits at the features' means, so only
/// the intercept has a gradient.
#[test]
fn a_step_that_leaves_every_number_finite_is_taken() {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 2,
        ..FmCfg::default()
    })
    .unwrap();
    for i in 0..50 {
        let t = f64::from(i);
        m.step(&[t.sin(), t.cos()], &[Some(t.sin())], 1.0, 1.0);
    }
    m.beta[0] = vec![1e150, 1e200, 1e200];
    let mean = |i: usize| m.scaler.center[i] + m.scaler.offset[i];
    let row = [mean(0), mean(1)];
    m.step(&row, &[Some(1.0)], 1.0, 1.0);
    // Restarted, the weights would be 0.
    assert_eq!(m.beta[0][1..], [1e200, 1e200], "{:?}", m.beta[0]);
}

/// A move of a feature's units that takes a weight, or a latent, past the
/// doubles starts the target again; one that leaves every number finite does
/// not.
#[test]
fn a_rescale_past_the_doubles_starts_the_target_again() {
    let fitted = |weight: f64, latent: f64| {
        let mut m = Fm::new(FmCfg {
            n_features: 2,
            n_factors: 1,
            ..FmCfg::default()
        })
        .unwrap();
        // The second feature's weight and its latent; the first's small.
        m.beta[0] = vec![0.5, 1.0, weight];
        m.latent[0] = vec![1.0, latent];
        let mut work = Work::default();
        work.moves.rescaled = vec![(1, 1e200)];
        m.follow(&mut work);
        m
    };
    let drawn = |m: &Fm| m.latent[0] == m.cfg.draws(0);
    let weight = fitted(1e200, 1.0);
    assert_eq!(weight.beta[0], vec![0.0; 3]);
    assert!(drawn(&weight));
    let latent = fitted(1.0, 1e200);
    assert_eq!(latent.beta[0], vec![0.0; 3]);
    assert!(drawn(&latent));
    let kept = fitted(1.0, 1.0);
    assert_eq!(kept.beta[0], vec![0.5, 1.0, 1e200]);
    assert_eq!(kept.latent[0], vec![1.0, 1e200]);
}

/// Under a huge learning rate the cap scales the step back, and the step is
/// taken: its share `q` times its slope passes the doubles, though neither
/// does.
#[test]
fn a_capped_step_under_a_huge_rate_is_taken() {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 1,
        learning_rate: 1e300,
        ..FmCfg::default()
    })
    .unwrap();
    m.step(&[0.5, -0.5], &[Some(0.0)], 1.0, 1.0);
    m.step(&[1.5, 0.5], &[Some(1e10)], 1.0, 1.0);
    // Both features are read at z = 1, own share 2, so `q = 3η` and the capped
    // step takes a third of the error on each.
    for j in 1..3 {
        let b = m.beta[0][j];
        assert!((b - 1e10 / 3.0).abs() < 1e-12 * 1e10, "{:?}", m.beta[0]);
    }
}

/// Before the pairs' unit is known no pair is read, so the weights are the same
/// whatever the latents: here some 1e154, whose slopes over a move of the
/// centres are past the doubles.
#[test]
fn before_the_pairs_unit_is_known_the_weights_do_not_depend_on_the_latents() {
    let fitted = |init_scale: f64| {
        let mut m = Fm::new(FmCfg {
            n_features: 2,
            n_factors: 10,
            init_scale,
            ..FmCfg::default()
        })
        .unwrap();
        for (x, y) in [
            ([1000.0, 1003.0], 1.0),
            ([1002.0, 1001.0], 3.0),
            ([1001.0, 1004.0], 0.0),
            ([1004.0, 1000.0], 5.0),
            ([1003.0, 1002.0], 2.0),
        ] {
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.target[0].pair, 0.0);
        m.coefficients()
    };
    assert_eq!(fitted(1e308), fitted(0.01));
}
