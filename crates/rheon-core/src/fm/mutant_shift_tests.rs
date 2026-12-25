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
    // finite: `v² · 0.5 = 1e308` added to a weight of 1e308.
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
/// target's bound holds it at the variance it would double, not at the
/// weight the rows before it had.
#[test]
fn after_a_gap_that_forgets_the_bound_reads_the_rows_own_weight() {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 2,
        decay: Decay::Halflife(10.0),
        ..FmCfg::default()
    })
    .unwrap();
    for i in 0..300 {
        let t = f64::from(i);
        let y = if i % 2 == 0 { 1.0 } else { -1.0 };
        m.step(&[t.sin(), t.cos()], &[Some(y)], 1.0, 1.0);
    }
    let t = m.target[0].clone();
    assert!(t.known());
    let (before, sd) = (m.w_target[0], t.var.sqrt());
    // The gap's factor is 0; the row weighs 100, and is 2 spreads out.
    let y = t.mean + 2.0 * sd;
    m.step(&[0.5, -0.5], &[Some(y)], 1e6, 100.0);
    // The history keeps one row's weight: what the rows had, under 100.
    let held = before.min(100.0);
    let new = 100.0 / (held + 100.0);
    // `ν d² > s²` with `ν = new`: read at `m + s/√ν`, the mean moving by
    // `ν` of that.
    assert!(new * 4.0 > 1.0, "past the bound");
    let want = t.mean + new.sqrt() * sd;
    assert!(
        (m.target[0].mean - want).abs() < 1e-12,
        "{} against {want}",
        m.target[0].mean
    );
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
    let mut m = Fm::new(FmCfg {
        n_features: 3,
        n_factors: 2,
        learning_rate: 0.1,
        ..FmCfg::default()
    })
    .unwrap();
    let mut exact_rows = 0;
    let mut rows = 0;
    for i in 0..600 {
        let t = f64::from(i);
        let x = [t.sin(), (0.7 * t).cos(), (1.9 * t).sin()];
        let y = x[0] + 0.5 * x[1] * x[2];
        let before = EXACT.with(std::cell::Cell::get);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if i >= 200 {
            rows += 1;
            exact_rows += EXACT.with(std::cell::Cell::get) - before;
        }
    }
    assert!(
        exact_rows * 4 < rows,
        "{exact_rows} exact passes over {rows} rows"
    );
}
