//! The steps of the rows between two solves, which the solve takes together
//! ([`Robust::left_of_residual`]; docs/PLAN.md task 1017): each is held to
//! what the rows before it have left of its row's residual, so a feature's
//! lasting shift does not throw the fit from solve to solve.

use super::*;
use crate::OnlineModel;

fn cfg(n_features: usize, every: u32) -> RobustCfg {
    RobustCfg {
        n_features,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(500.0),
        loss: RobustLoss::Quantile { tau: 0.5 },
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: f64::INFINITY,
        max_rows_between_solves: every,
        solve_share: None,
        quantile_eps: crate::QUANTILE_EPS_FLOOR,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// Uniforms on `(0, 1)`, and sums of twelve of them less six: mean 0,
/// variance 1.
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// `y = 1 + x₀ − x₁/2 + 0.3 x₂` plus noise of deviation 1/2, `x₀` moved by
/// 100 deviations from row 1,000 on. The largest distance of a prediction
/// from that line once a solve has read a shifted row, and the mean one over
/// the last 1,000 rows of 3,000.
fn after_a_shift(mut c: RobustCfg, seed: u64) -> (f64, f64) {
    c.n_features = 3;
    let every = c.max_rows_between_solves.min(50) as usize;
    let mut m = Robust::new(c).unwrap();
    m.set_ridge_relative(true).unwrap();
    let mut d = Draws(seed);
    let (mut worst, mut last) = (0.0f64, 0.0);
    for i in 0..3000 {
        let mut x = [d.normal(), d.normal(), d.normal()];
        if i >= 1000 {
            x[0] += 100.0;
        }
        let line = 1.0 + x[0] - 0.5 * x[1] + 0.3 * x[2];
        let y = line + 0.5 * d.normal();
        let off = (m.step(&x, &[Some(y)], 1.0, 1.0).pred[0] - line).abs();
        if i >= 1000 + every {
            worst = worst.max(off);
        }
        if i >= 2000 {
            last += off / 1000.0;
        }
    }
    (worst, last)
}

/// The rows after a lasting shift of a feature all lie one way out, so each
/// asks for the same step. Bounded one by one they took it `m` times over at
/// a solve of `m` rows, and the fit's error there went to `1 - m` times
/// itself: from 0.02 of a slope to 1e14 in 30 streams of 40 at the default
/// cadence, about ten rows here. Solved on every row it never did, and the
/// true line is the oracle.
#[test]
fn a_lasting_shift_of_a_feature_does_not_throw_the_fit() {
    for (every, share) in [
        (u32::MAX, Some(crate::DEFAULT_SOLVE_SHARE)),
        (3, None),
        (50, None),
    ] {
        for half_life in [500.0, f64::INFINITY] {
            for seed in 1..=2 {
                let mut c = cfg(3, every);
                c.solve_share = share;
                c.decay = Decay::Halflife(half_life);
                let (worst, last) = after_a_shift(c, seed);
                let case = format!("{every} rows a solve, half-life {half_life}, seed {seed}");
                assert!(worst < 5.0, "{case}: {worst} from the line");
                assert!(last < 0.12, "{case}: {last} from the line at the end");
            }
        }
    }
}

/// A row outside the band as the definitions have it, from the sums before it
/// and faer's LU, which the model does not run: how far a unit step moves its
/// prediction, and what the sums solve to there.
fn by_definition(m: &Robust, x: &[f64]) -> (f64, f64) {
    let (cov, cross) = (&m.cov[0], &m.cross[0]);
    let ybar = m.ybar[0] + m.ybar_lo[0];
    let (s, keep) = m.band_scales(0);
    assert_eq!(keep.len(), s.len(), "every column varies");
    let (n, off) = (s.len(), usize::from(m.cfg.fit_intercept));
    let mut a = vec![0.0; n * n];
    let (mut u, mut c) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        for j in 0..n {
            let (p, q) = (i + off, j + off);
            let raw = cov.cov(p, q) + (1.0 - off as f64) * cov.mean(p) * cov.mean(q);
            a[i * n + j] = raw / (s[i] * s[j]);
        }
        a[i * n + i] += m.cfg.ridge;
        if off == 1 {
            u[i] = (x[i] - cov.mean(i + 1)) / s[i];
            c[i] = cross[i + 1] / s[i];
        } else {
            u[i] = x[i] / s[i];
            c[i] = (cross[i] + cov.mean(i) * ybar) / s[i];
        }
    }
    let fit = crate::oracle::solve(&a, &c);
    let at = u.iter().zip(&fit).map(|(u, b)| u * b).sum::<f64>();
    let q = crate::oracle::quad_form(&a, &u);
    if off == 1 {
        (1.0 + q, ybar + at)
    } else {
        (q, at)
    }
}

/// Every step of a stream with far rows off its line, weights over a factor of 30 and
/// about 40 rows a solve, against the rule computed from its definition: the
/// row's own `w s psi / W` where as many copies of it as the weight since the
/// solve would not pass its target; else that, held to what is left of its
/// residual at the fit the sums solve to, over its leverage. Each way it can
/// go is taken: its own unread, its own read, held short of it, and none.
#[test]
fn a_step_is_held_to_what_the_rows_since_the_solve_have_left() {
    for (fit_intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)]
    {
        let mut c = cfg(2, 40);
        c.fit_intercept = fit_intercept;
        c.standardize = standardize;
        c.decay = Decay::Halflife(150.0);
        let mut m = Robust::new(c).unwrap();
        let mut d = Draws(11);
        let (mut unread, mut free, mut held, mut none) = (0, 0, 0, 0);
        for i in 0..3000 {
            let mut x = [d.normal(), 0.5 * d.normal()];
            let level = if fit_intercept { 4.0 } else { 0.0 };
            let mut y = level + x[0] - x[1] + 0.5 * d.normal();
            // One row in five 60 deviations out, its target 8 off the line,
            // all on one side of it for 40 rows and then on the other.
            if i > 300 && d.uniform() < 0.2 {
                x[0] += 60.0;
                y += 60.0 + if i / 40 % 2 == 0 { 8.0 } else { -8.0 };
            }
            let w = 0.1 + 3.0 * d.uniform().powi(3);
            let before = m.clone();
            m.step(&x, &[Some(y)], 1.0, w);
            let lam = before.cfg.decay.factor(1.0);
            let aged = lam * before.wj[0];
            if i <= 300 || m.wj[0] != aged {
                continue;
            }
            // The fit's own prediction, without the level it is served with.
            let b = &before.beta.as_ref().unwrap()[0];
            let own = fitted(b, &x, fit_intercept);
            let r = y - own;
            let tau = before.row_band(0, lam).unwrap().tau;
            let psi = if r > 0.0 { tau } else { tau - 1.0 };
            let raw = w * before.residual_scale(0).unwrap() * psi / aged;
            let (movement, solved) = by_definition(&before, &x);
            let since = before.weight_since_solve + w;
            let copies = (since / w * raw * movement).abs();
            let left = ((y - solved) * r.signum()).clamp(0.0, r.abs());
            let want = if copies <= r.abs() {
                unread += 1;
                raw
            } else if raw.abs() * movement <= left {
                free += 1;
                raw
            } else {
                *(if left > 0.0 { &mut held } else { &mut none }) += 1;
                (left / movement).copysign(raw)
            };
            let got = (m.ybar[0] - before.ybar[0]) + (m.ybar_lo[0] - before.ybar_lo[0]);
            assert!(
                (got - want).abs() <= 1e-9 * raw.abs(),
                "intercept {fit_intercept}, standardize {standardize}, row {i}: a step of \
                 {got}, by the rule {want}, its own {raw}"
            );
        }
        let seen = [unread, free, held, none];
        assert!(
            seen.iter().all(|&n| n >= 10),
            "intercept {fit_intercept}, standardize {standardize}: {seen:?}"
        );
    }
}

/// The first row after a solve has its whole residual left, and takes it as
/// it is, to the bit: read off the sums it is the same number to a rounding.
#[test]
fn the_first_row_after_a_solve_is_held_to_its_residual_to_the_bit() {
    let mut m = Robust::new(cfg(2, 1)).unwrap();
    let mut d = Draws(5);
    let (mut held, mut rounded) = (0, 0);
    for i in 0..600 {
        let mut x = [d.normal(), d.normal()];
        if i % 7 == 3 && i > 300 {
            x[0] += 200.0;
        }
        let y = 1e3 + x[0] - x[1] + 0.5 * d.normal();
        let before = m.clone();
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if i <= 300 || m.wj[0] != before.cfg.decay.factor(1.0) * before.wj[0] {
            continue;
        }
        let r = y - fitted(&before.beta.as_ref().unwrap()[0], &x, true);
        let mut at = before.clone();
        at.zbuf = RowBuf(vec![1.0, x[0], x[1]]);
        let step = (r.abs() / at.nudge_movement(0)).copysign(r);
        let (mut hi, mut lo) = (before.ybar[0], before.ybar_lo[0]);
        crate::comp::add(&mut hi, &mut lo, step);
        if (m.ybar[0] - hi).abs() > 1e-6 * step.abs() {
            continue; // its own step, short of the bound
        }
        held += 1;
        assert_eq!((m.ybar[0], m.ybar_lo[0]), (hi, lo), "row {i}");
        rounded += u32::from(at.left_of_residual(0, y, r) != r.abs());
    }
    assert!(held >= 10 && rounded >= 5, "{held} held, {rounded} rounded");
}

/// Where the copies of a row's step bring it to its target and not past it,
/// the step is its own, though the rows before it, of greater leverage, have
/// passed that target already.
#[test]
fn copies_that_only_reach_the_target_leave_the_step_its_own() {
    let mut m = Robust::new(cfg(1, 50)).unwrap();
    let mut d = Draws(17);
    for _ in 0..402 {
        let x = d.normal();
        m.step(&[x], &[Some(x + 0.5 * d.normal())], 1.0, 1.0);
    }
    assert_eq!(m.weight_since_solve, 0.0, "the last row solved");
    for _ in 0..20 {
        m.step(&[40.0], &[Some(60.0)], 1.0, 1.0);
    }
    let lam = m.cfg.decay.factor(1.0);
    let own = |x: f64| fitted(&m.beta.as_ref().unwrap()[0], &[x], true);
    let mut met = 0;
    for i in 0..400 {
        let x = 5.0 + f64::from(i) / 64.0;
        // The row's step and leverage by the model's own arithmetic, so that
        // the target can be put where they meet, to the bit.
        let mut at = m.clone();
        at.iqr[0].age(lam);
        let scale = at.residual_scale(0).unwrap();
        let tau = at.row_band(0, lam).unwrap().tau;
        let raw = scale * tau / (lam * m.wj[0]);
        at.zbuf = RowBuf(vec![1.0, x]);
        let movement = at.nudge_movement(0);
        let reach = (m.weight_since_solve + 1.0) * raw * movement;
        let y = own(x) + reach;
        if y - own(x) != reach || at.left_of_residual(0, y, reach) >= raw * movement {
            continue;
        }
        let mut after = m.clone();
        after.step(&[x], &[Some(y)], 1.0, 1.0);
        let (mut hi, mut lo) = (m.ybar[0], m.ybar_lo[0]);
        crate::comp::add(&mut hi, &mut lo, raw);
        assert_eq!((after.ybar[0], after.ybar_lo[0]), (hi, lo), "at {x}");
        met += 1;
    }
    assert!(met >= 20, "{met} targets met to the bit");
}

/// Sums that solve to no number leave a row no step: one bounded by nothing
/// is what the bound is there to stop.
#[test]
fn sums_that_solve_to_no_number_leave_no_step() {
    for fit_intercept in [true, false] {
        let mut c = cfg(2, 100);
        c.fit_intercept = fit_intercept;
        let mut m = Robust::new(c).unwrap();
        let mut d = Draws(3);
        for _ in 0..150 {
            let x = [d.normal(), d.normal()];
            m.step(&x, &[Some(x[0] + 0.1 * d.normal())], 1.0, 1.0);
        }
        let off = usize::from(fit_intercept);
        m.zbuf[off] = 3.0;
        m.zbuf[off + 1] = 1.0;
        assert!(m.nudge_movement(0).is_finite());
        let (solved, want) = (by_definition(&m, &[3.0, 1.0]).1, 0.25);
        let left = m.left_of_residual(0, solved + want, 7.0);
        assert!((left - want).abs() < 1e-9, "{left}");
        assert_eq!(m.left_of_residual(0, solved + want, -7.0), 0.0);
        assert_eq!(m.left_of_residual(0, solved + 9.0, 7.0), 7.0);
        m.cross[0][off] = f64::NAN;
        assert_eq!(m.left_of_residual(0, solved + want, 7.0), 0.0);
    }
}
