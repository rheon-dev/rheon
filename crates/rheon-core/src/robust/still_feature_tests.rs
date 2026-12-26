//! A feature that has had one value in the band and then moves
//! ([`Robust::gives_first_spread`]; docs/PLAN.md task 1129): the row that
//! moves it brings its own curvature, and the target is solved on it.

use super::*;
use crate::OnlineModel;

const SOLVE_NEVER: u32 = u32::MAX;

fn cfg(tau: f64, half_life: f64) -> RobustCfg {
    RobustCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        loss: RobustLoss::Quantile { tau },
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: SOLVE_NEVER,
        solve_share: Some(crate::DEFAULT_SOLVE_SHARE),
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

fn every(mut c: RobustCfg, rows: u32) -> RobustCfg {
    c.solve_share = None;
    c.solve_every = f64::INFINITY;
    c.max_rows_between_solves = rows;
    c
}

/// A model under the relative ridge a spec's default is.
fn relative(c: RobustCfg) -> Robust {
    let mut m = Robust::new(c).unwrap();
    m.set_ridge_relative(true).unwrap();
    m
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

const SWITCH: usize = 1_000;

/// `1 + 5 x₀ − x₁/2 + 0.3 x₂` and noise of deviation 1/2, `x₀` 0 for 1,000
/// rows and 1 from then on: `(x, line, y)`.
fn indicator(seed: u64, n: usize) -> Vec<([f64; 3], f64, f64)> {
    let mut d = Draws(seed);
    (0..n)
        .map(|i| {
            let x = [f64::from(u8::from(i >= SWITCH)), d.normal(), d.normal()];
            let line = 1.0 + 5.0 * x[0] - 0.5 * x[1] + 0.3 * x[2];
            (x, line, line + 0.5 * d.normal())
        })
        .collect()
}

/// How far each prediction from the switch on is from the true quantile,
/// `q` noise deviations over the line.
fn after_the_switch(m: &mut Robust, rows: &[([f64; 3], f64, f64)], q: f64) -> Vec<f64> {
    let mut off = Vec::new();
    for (i, (x, line, y)) in rows.iter().enumerate() {
        let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        if i >= SWITCH {
            off.push((p - line - 0.5 * q).abs());
        }
    }
    off
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The indicator's rows are 5 off and outside the band. They filled its
/// cross-moment while its variance was 0, for 300 rows and more, until one
/// fell inside the band: a slope of 209, or with no decay none for good. Now
/// it is learned from its first row, and a fit that never learned it is the
/// bound: 5 off. The normal quantiles are scipy's `norm.ppf`.
#[test]
fn an_indicator_that_turns_on_for_good_is_learned() {
    let c90 = 1.281_551_565_544_600_4;
    for (tau, q) in [(0.5, 0.0), (0.9, c90), (0.1, -c90)] {
        for half_life in [500.0, f64::INFINITY] {
            for (what, c) in [
                ("the default cadence", cfg(tau, half_life)),
                ("every row", every(cfg(tau, half_life), 1)),
                ("50 rows", every(cfg(tau, half_life), 50)),
            ] {
                let off = after_the_switch(&mut relative(c), &indicator(3, 2_000), q);
                let case = format!("{tau}, half-life {half_life}, {what}");
                let worst = off[50..].iter().copied().fold(0.0, f64::max);
                assert!(worst < 5.0, "{case}: {worst}");
                assert!(mean(&off[700..]) < 0.2, "{case}: {}", mean(&off[700..]));
            }
        }
    }
}

/// At 0.99 the rows before the next solve, each 5 off for want of the slope,
/// were a hundredth of the level's and set it: 4 too high for 300 rows.
/// Solved on the first of them, only that one is.
#[test]
fn the_first_row_solves_its_target_so_that_the_level_takes_no_other() {
    let q = 2.326_347_874_040_841;
    for seed in 1..=3 {
        let off = after_the_switch(&mut relative(cfg(0.99, 500.0)), &indicator(seed, 1_200), q);
        assert!(mean(&off[50..]) < 1.0, "seed {seed}: {}", mean(&off[50..]));
    }
}

/// `n` rows with `x₀` at `value`, and the model they leave: solved every ten
/// rows, so its last solve is some rows back.
fn stood_still(mut c: RobustCfg, value: f64, relative_ridge: bool) -> (Robust, Draws) {
    c = every(c, 1_000);
    let mut m = Robust::new(c).unwrap();
    if relative_ridge {
        m.set_ridge_relative(true).unwrap();
    }
    let mut d = Draws(9);
    for i in 0..300 {
        let x = [value, d.normal(), d.normal()];
        let y = 2.0 - 0.5 * x[1] + 0.3 * x[2] + 0.5 * d.normal();
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if i % 50 == 40 {
            m.solve();
        }
    }
    assert!(m.still(0, usize::from(m.cfg.fit_intercept)));
    assert_eq!(
        m.beta.as_ref().unwrap()[0][usize::from(m.cfg.fit_intercept)],
        0.0
    );
    (m, d)
}

/// The model's own prediction for `x`, without the level.
fn own(m: &Robust, x: &[f64]) -> f64 {
    fitted(&m.beta.as_ref().unwrap()[0], x, m.cfg.fit_intercept)
}

/// Target 0's Gram, its means, cross-moment and mean target, as raw moments
/// over the weight they hold: `Σ z zᵀ`, `Σ z y` and the weight, the
/// intercept's column in or not.
fn raw_sums(m: &Robust) -> (Vec<f64>, Vec<f64>, f64) {
    let (k, w) = (m.cfg.k_total(), m.wj[0]);
    let cov = &m.cov[0];
    let y = m.ybar[0] + m.ybar_lo[0];
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = w * (cov.cov(i, j) + cov.mean(i) * cov.mean(j));
        }
        b[i] = w * (m.cross[0][i] + cov.mean(i) * y);
    }
    (a, b, w)
}

/// The row that moves the feature, against its definition: the raw sums of the
/// rows before it, aged, and `v z zᵀ` and `v z y` at `v = w s |ψ| / |r|`,
/// solved by faer's LU with the ridge the solve reads. With an intercept, not
/// penalized, and through the origin; the default ridge, `standardize` and an
/// absolute one.
#[test]
fn the_row_enters_at_the_secant_weight_and_is_solved_on() {
    for (fit_intercept, standardize, relative_ridge) in [
        (true, false, true),
        (true, true, false),
        (true, false, false),
        (false, false, true),
        (false, false, false),
    ] {
        for (tau, up) in [(0.5, true), (0.9, true), (0.9, false)] {
            let mut c = cfg(tau, 150.0);
            c.fit_intercept = fit_intercept;
            c.standardize = standardize;
            let value = if fit_intercept { 0.1 } else { 0.0 };
            let (before, _) = stood_still(c, value, relative_ridge);
            let x = [value + 2.0, 0.4, -0.7];
            let r = if up { 6.0 } else { -6.0 };
            let y = own(&before, &x) + r;
            let w = 1.7;
            let mut m = before.clone();
            m.step(&x, &[Some(y)], 1.0, w);
            let case = format!(
                "intercept {fit_intercept}, standardize {standardize}, relative \
                 {relative_ridge}, {tau}, {r}"
            );

            let lam = before.cfg.decay.factor(1.0);
            let level = before.row_band(0, lam).unwrap().tau;
            let psi = if up { level } else { 1.0 - level };
            let v = w * before.residual_scale(0).unwrap() * psi / 6.0;
            let k = before.cfg.k_total();
            let mut z = vec![1.0; k];
            z[k - 3..].copy_from_slice(&x);
            let (mut a, mut b, held) = raw_sums(&before);
            for i in 0..k {
                for j in 0..k {
                    a[i * k + j] = lam * a[i * k + j] + v * z[i] * z[j];
                }
                b[i] = lam * b[i] + v * z[i] * y;
            }
            let total = lam * held + v;
            assert!((m.wj[0] - total).abs() <= 1e-12 * total, "{case}");
            assert_eq!(m.wband[0], lam * before.wband[0], "{case}: not in the band");
            // The ridge is on the mean form, over each feature's scale.
            let (s, _) = m.band_scales(0);
            for (i, s) in s.iter().enumerate() {
                let at = i + usize::from(fit_intercept);
                a[at * k + at] += total * before.cfg.ridge * s * s;
            }
            let want = crate::oracle::solve(&a, &b);
            let got = &m.beta.as_ref().unwrap()[0];
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-6, "{case}: {got:?} against {want:?}");
            }
            // Its own target is met, but for the pull of the rows it is not of.
            assert!(
                (own(&m, &x) - y).abs() < 0.2,
                "{case}: {} to {y}",
                own(&m, &x)
            );
        }
    }
}

/// Whether the row at `x`, `off` the model's own prediction, leaves the Gram
/// as it is, as a row outside the band does.
fn is_a_nudge(m: &Robust, x: &[f64], off: f64) -> bool {
    let mut after = m.clone();
    after.step(x, &[Some(own(m, x) + off)], 1.0, 1.0);
    let nudged = after.wj[0] == m.cfg.decay.factor(1.0) * m.wj[0];
    assert_eq!(
        nudged,
        after.beta == m.beta,
        "a row is solved on where it enters from outside"
    );
    nudged
}

/// Each side of what moves a feature that has stood still: at its value a row
/// is a nudge, so is one a rounding away, or so near that its square is 0;
/// and one that moves another feature.
#[test]
fn a_row_at_the_features_value_is_still_a_nudge() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.1, true);
    assert!(is_a_nudge(&m, &[0.1, 0.5, 0.5], 6.0));
    assert!(is_a_nudge(&m, &[0.1, 40.0, 0.5], 6.0));
    assert!(is_a_nudge(&m, &[0.1 + f64::EPSILON / 8.0, 0.5, 0.5], 6.0));
    assert!(!is_a_nudge(&m, &[0.1 + 1e-9, 0.5, 0.5], 6.0));
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    assert!(is_a_nudge(&m, &[1e-170, 0.5, 0.5], 6.0));
    assert!(!is_a_nudge(&m, &[1e-100, 0.5, 0.5], 6.0));
    let mut c = cfg(0.5, 150.0);
    c.fit_intercept = false;
    let (m, _) = stood_still(c, 0.0, true);
    assert!(is_a_nudge(&m, &[0.0, 0.5, 0.5], 9.0));
    assert!(!is_a_nudge(&m, &[1.0, 0.5, 0.5], 9.0));
}

/// A feature with any spread in the band is the nudge's, whose leverage reads
/// it, though its slope be 0. One with none is not, whatever slope it has: a
/// kept column's may come from the ridge.
#[test]
fn it_is_the_variance_that_says_a_feature_stood_still() {
    let (mut m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    m.beta.as_mut().unwrap().0[0][2] = 0.0;
    assert!(is_a_nudge(&m, &[0.0, 5.0, 0.5], 9.0), "it has spread");
    m.beta.as_mut().unwrap().0[0][1] = 1e-3;
    assert!(!is_a_nudge(&m, &[1.0, 0.5, 0.5], 9.0), "it has none");
}

/// A row that enters leaves the feature with spread, so none does so twice:
/// where the weight it enters at would leave its square under the doubles, it
/// is a nudge as it was, and the features it can speak of are learned from it.
#[test]
fn a_row_that_would_leave_no_spread_does_not_enter() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let (mut entered, mut nudged) = (0, 0);
    for e in 1_500..1_660 {
        let x = [10f64.powf(-0.1 * f64::from(e)), 0.5, 0.5];
        let mut after = m.clone();
        after.step(&x, &[Some(own(&m, &x) + 6.0)], 1.0, 1.0);
        if is_a_nudge(&m, &x, 6.0) {
            assert!(after.still(0, 1), "10^-{e}/10");
            assert_ne!(
                after.cross[0][2], m.cross[0][2],
                "10^-{e}/10: it took its step"
            );
            nudged += 1;
        } else {
            assert!(!after.still(0, 1), "10^-{e}/10");
            assert!(is_a_nudge(&after, &[0.0, 0.5, 0.5], 9.0), "10^-{e}/10");
            entered += 1;
        }
    }
    assert!(entered >= 50 && nudged >= 20, "{entered} {nudged}");
}

/// A row inside the band enters it as it did, at the band's weight, and no
/// solve is made for it: its fit is near its target already.
#[test]
fn a_row_inside_the_band_enters_at_the_bands_weight() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let lam = m.cfg.decay.factor(1.0);
    let width = m.row_band(0, lam).unwrap().width;
    let x = [1.0, 0.5, 0.5];
    let mut after = m.clone();
    after.step(&x, &[Some(own(&m, &x) + 1e-3)], 1.0, 1.0);
    let want = lam * m.wj[0] + 1.0 / (2.0 * width);
    assert!((after.wj[0] - want).abs() < 1e-12 * want);
    assert_eq!(after.wband[0], lam * m.wband[0] + 1.0);
    assert_eq!(after.beta, m.beta);
    assert!(!after.still(0, 1));
}

/// A row of weight 0 moves nothing, a filled cross-moment included (hard rule
/// 9), and Huber's rows are never read for it: each enters its Gram.
#[test]
fn a_row_of_no_weight_and_hubers_rows_are_not_read() {
    let (mut m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    m.cross[0][1] = 0.25;
    let mut after = m.clone();
    after.step(&[1.0, 0.5, 0.5], &[Some(20.0)], 1.0, 0.0);
    assert_eq!((&after.cross, &after.beta), (&m.cross, &m.beta));
    assert!(after.still(0, 1));

    let mut c = cfg(0.5, 150.0);
    c.loss = RobustLoss::Huber { delta: 1.345 };
    let (m, _) = stood_still(c, 0.0, true);
    assert!(!m.may_have_stood_still(0));
    c = cfg(0.5, 150.0);
    c.solve_share = None;
    assert!(
        !Robust::new(c).unwrap().may_have_stood_still(0),
        "nothing solved"
    );
}

/// A state saved while rows outside the band filled a still feature's
/// cross-moment: the first row that moves it, inside the band or outside,
/// clears it, and the fit is the one of a model whose cross-moment was 0. The
/// other features' are left as they are.
#[test]
fn a_filled_cross_moment_is_cleared_by_the_first_row() {
    let (clean, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    for off in [6.0, 1e-3] {
        let x = [1.0, 0.5, 0.5];
        let y = own(&clean, &x) + off;
        let mut filled = clean.clone();
        filled.cross[0][1] = 1.2;
        let mut want = clean.clone();
        for m in [&mut filled, &mut want] {
            m.step(&x, &[Some(y)], 1.0, 1.0);
            m.solve();
        }
        assert_eq!(filled.cross, want.cross, "{off}");
        assert_eq!(filled.beta, want.beta, "{off}");
        assert_ne!(filled.cross[0][2], 0.0, "{off}");
    }
}

/// Two targets, the indicator in one alone: each fits as in a model of its
/// own, to the bit, though one is solved on a row the other is not.
#[test]
fn another_target_keeps_its_bits() {
    let mut c = cfg(0.5, 300.0);
    c.n_targets = 2;
    let mut both = relative(c);
    let mut alone = [relative(cfg(0.5, 300.0)), relative(cfg(0.5, 300.0))];
    let mut d = Draws(21);
    for (i, (x, line, y)) in indicator(5, 1_300).into_iter().enumerate() {
        let other = line - 5.0 * x[0] + 0.5 * d.normal();
        let got = both.step(&x, &[Some(y), Some(other)], 1.0, 1.0).pred;
        for (j, y) in [y, other].into_iter().enumerate() {
            let want = alone[j].step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            assert_eq!(got[j].to_bits(), want.to_bits(), "row {i}, target {j}");
        }
    }
}

/// Saved at any row about the switch and loaded, a model goes on to the bit:
/// what the rule reads is all in the state.
#[test]
fn a_save_about_the_switch_goes_on_to_the_bit() {
    let rows = indicator(8, SWITCH + 60);
    let mut whole = relative(cfg(0.9, 200.0));
    for (i, (x, _, y)) in rows.iter().enumerate() {
        if i + 4 >= SWITCH && i < SWITCH + 12 {
            let bytes = rmp_serde::to_vec(&whole.state()).unwrap();
            let mut loaded = Robust::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            let mut kept = whole.clone();
            for (x, _, y) in &rows[i..] {
                let (a, b) = (
                    loaded.step(x, &[Some(*y)], 1.0, 1.0).pred[0],
                    kept.step(x, &[Some(*y)], 1.0, 1.0).pred[0],
                );
                assert_eq!(a.to_bits(), b.to_bits(), "saved at row {i}");
            }
        }
        whole.step(x, &[Some(*y)], 1.0, 1.0);
    }
}

/// The unit of the feature, of the target and of the weights moves nothing:
/// powers of two, so to the bit.
#[test]
fn units_do_not_move_what_the_switch_does() {
    let rows = indicator(13, SWITCH + 200);
    let run = |fx: f64, fy: f64, fw: f64| {
        let mut m = relative(cfg(0.5, 300.0));
        rows.iter()
            .map(|(x, _, y)| {
                let x = [fx * x[0], x[1], x[2]];
                m.step(&x, &[Some(fy * y)], 1.0, fw).pred[0] / fy
            })
            .collect::<Vec<_>>()
    };
    let want = run(1.0, 1.0, 1.0);
    for (fx, fy, fw) in [(1024.0, 1.0, 1.0), (1.0, 0.125, 1.0), (1.0, 1.0, 4.0)] {
        for (i, (got, want)) in run(fx, fy, fw).iter().zip(&want).enumerate().skip(20) {
            assert!(
                (got - want).abs() < 1e-9 * (1.0 + want.abs()),
                "{fx} {fy} {fw}, row {i}: {got} against {want}"
            );
        }
    }
}

/// The row's own solve is its target's alone and off the cadence: what the
/// cadence counts is as after any row, so the next solve falls where it did.
/// On a row that is due one, that solve is the only one, and the two leave the
/// same coefficients and the same level: the level's rows follow either solve.
#[test]
fn the_cadence_counts_the_row_as_any_other() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let x = [1.0, 0.5, 0.5];
    let y = own(&m, &x) + 6.0;
    let counts = |m: &Robust| (m.rows_since_solve, m.weight_since_solve, m.w_raw);
    let mut after = m.clone();
    after.step(&x, &[Some(y)], 1.0, 1.0);
    let mut other = m.clone();
    other.step(&[0.0, 0.5, 0.5], &[Some(y)], 1.0, 1.0);
    assert_ne!(after.beta, m.beta);
    assert_eq!(other.beta, m.beta);
    assert_eq!(counts(&after), counts(&other));
    assert_eq!(after.since_solve, other.since_solve);

    let mut due = m.clone();
    due.cfg.max_rows_between_solves = m.rows_since_solve + 1;
    let mut other = due.clone();
    // What a row's systems cost, one of them its solve's.
    let reads = |m: &mut Robust, x: &[f64]| {
        let from = costs::get(costs::SCALE_READS);
        m.step(x, &[Some(y)], 1.0, 1.0);
        costs::get(costs::SCALE_READS) - from
    };
    let got = reads(&mut due, &x);
    assert_eq!(got, reads(&mut other, &[0.0, 0.5, 0.5]));
    assert!(got > 0);
    let (to, from) = (
        &after.beta.as_ref().unwrap()[0],
        &m.beta.as_ref().unwrap()[0],
    );
    let centre = after.level[0].centre();
    let moved = (0..3).fold(to[0] - from[0], |by, i| {
        by + (to[i + 1] - from[i + 1]) * centre.mean(i)
    });
    assert!(moved.abs() > 1e-6, "the level had a move to follow");
    assert_eq!(due.beta, after.beta);
    assert_eq!(due.level, after.level);
    assert_eq!((due.rows_since_solve, due.weight_since_solve), (0, 0.0));
}

/// Two features that stood still. A row that moves one clears both: no row
/// inside the band moved either, so what each holds is of rows outside, and the
/// one this row does not move takes nothing from it. One that moves both gives both spread,
/// as it does two that are the same, whose slopes the ridge halves.
#[test]
fn every_still_feature_is_cleared_and_each_that_moves_gets_spread() {
    let mut m = relative(every(cfg(0.5, 150.0), 1_000));
    let mut d = Draws(31);
    for i in 0..300 {
        let x = [0.0, 0.0, d.normal()];
        m.step(&x, &[Some(1.0 + 0.3 * x[2] + 0.5 * d.normal())], 1.0, 1.0);
        if i % 50 == 40 {
            m.solve();
        }
    }
    m.cross[0][1] = 0.7;
    m.cross[0][2] = -0.4;
    let mut one = m.clone();
    one.step(&[1.0, 0.0, 0.5], &[Some(9.0)], 1.0, 1.0);
    assert!(!one.still(0, 1) && one.still(0, 2));
    assert_eq!(one.cross[0][2], 0.0);
    let mut both = m.clone();
    both.step(&[1.0, 1.0, 0.5], &[Some(9.0)], 1.0, 1.0);
    assert!(!both.still(0, 1) && !both.still(0, 2));
    let b = &both.beta.as_ref().unwrap()[0];
    assert!((b[1] - b[2]).abs() < 1e-6 * b[1].abs(), "{b:?}");
    assert!(b[1] + b[2] > 6.0 && b[1] + b[2] < 8.0, "{b:?}");
}

/// A state whose feature has its spread already, a sliver of it or not, is not
/// the rule's: nothing of it is cleared. That is a state the fault has thrown
/// too, which goes on as it was.
#[test]
fn a_state_whose_feature_has_a_sliver_of_spread_is_left_as_it_is() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let mut sliver = m.clone();
    let x = [1.0, 0.5, 0.5];
    sliver.step(&x, &[Some(own(&m, &x) + 1e-3)], 1.0, 1.0);
    sliver.cross[0][1] = 1.2;
    sliver.solve();
    assert!(is_a_nudge(&sliver, &x, -400.0));
    let mut after = sliver.clone();
    after.step(&x, &[Some(own(&sliver, &x) - 400.0)], 1.0, 1.0);
    assert!(after.cross[0][1] > 0.5, "{}", after.cross[0][1]);
}

/// A refit's last pass sums the nudges of every row it holds, so it can leave
/// a feature a cross-moment with no variance beside it: here the flag's three
/// rows of 200, 500 off to either side, under an absolute ridge that alone
/// holds the slope it gives them. The first row that moves the feature clears
/// it, inside the band or outside.
#[test]
fn what_a_refit_leaves_of_a_still_feature_is_cleared() {
    let mut left = 0;
    for seed in 1..=40 {
        let mut c = cfg(0.5, 300.0);
        c.refit_rows = 200;
        let mut m = Robust::new(c).unwrap();
        let mut d = Draws(seed);
        for i in 0..200 {
            let on = i % 67 == 66;
            let side = if (i / 67) % 2 == 0 { 500.0 } else { -500.0 };
            let x = [f64::from(u8::from(on)), d.normal(), d.normal()];
            let y = 1.0 + side * x[0] - 0.5 * x[1] + 0.3 * x[2] + 0.5 * d.normal();
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        if !m.still(0, 1) || m.cross[0][1] == 0.0 {
            continue;
        }
        left += 1;
        assert_ne!(m.beta.as_ref().unwrap()[0][1], 0.0);
        for off in [6.0, 1e-3] {
            let x = [1.0, 0.5, 0.5];
            let y = own(&m, &x) + off;
            let (mut got, mut want) = (m.clone(), m.clone());
            want.cross[0][1] = 0.0;
            for m in [&mut got, &mut want] {
                m.step(&x, &[Some(y)], 1.0, 1.0);
            }
            assert!(!got.still(0, 1), "seed {seed}, {off}");
            assert_eq!(got.cross, want.cross, "seed {seed}, {off}");
        }
    }
    assert!(left > 5, "{left}");
}

/// A row learned late brings its decay in its weight, and enters at that.
#[test]
fn a_late_row_enters_at_its_aged_weight() {
    let (m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let x = [1.0, 0.5, 0.5];
    let y = own(&m, &x) + 6.0;
    let mut late = m.clone();
    late.hold_row_age(0.25, 300.0);
    late.step(&x, &[Some(y)], 1.0, 0.25);
    let mut now = m.clone();
    now.step(&x, &[Some(y)], 1.0, 1.0);
    let lam = m.cfg.decay.factor(1.0);
    let brought = |after: &Robust| after.wj[0] - lam * m.wj[0];
    assert!((brought(&late) / brought(&now) - 0.25).abs() < 1e-9);
    assert!(!late.still(0, 1));
}

/// A flag on one row in 200, at its own rows after the first five: learned at
/// a half-life of 500 rows, and at 20 forgotten between them, since a flagged
/// row outside the band leaves no curvature once the feature has any. 5 off is
/// never learned.
#[test]
fn a_rare_flag_is_learned_where_the_memory_reaches_the_last_one() {
    for (half_life, least, most) in [(500.0, 0.0, 0.6), (20.0, 3.0, 5.0)] {
        let mut off = Vec::new();
        for seed in 1..=4 {
            let mut m = relative(cfg(0.5, half_life));
            let mut d = Draws(seed);
            for i in 0..5_000 {
                let on = i >= 1_000 && i % 200 == 100;
                let x = [f64::from(u8::from(on)), d.normal(), d.normal()];
                let line = 1.0 + 5.0 * x[0] - 0.5 * x[1] + 0.3 * x[2];
                let p = m.step(&x, &[Some(line + 0.5 * d.normal())], 1.0, 1.0).pred[0];
                if on && i > 2_000 {
                    off.push((p - line).abs());
                }
            }
        }
        let got = mean(&off);
        assert!(got > least && got < most, "half-life {half_life}: {got}");
    }
}
