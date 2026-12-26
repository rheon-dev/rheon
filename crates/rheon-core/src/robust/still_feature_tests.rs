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
        (false, true, false),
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
/// kept column's may come from the ridge, from a failed solve, or from variance
/// underflowing between solves. Both outside-band and inside-band rows must
/// read the variance, not the slope.
#[test]
fn it_is_the_variance_that_says_a_feature_stood_still() {
    let (mut m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    m.beta.as_mut().unwrap().0[0][2] = 0.0;
    assert!(is_a_nudge(&m, &[0.0, 5.0, 0.5], 9.0), "it has spread");
    m.beta.as_mut().unwrap().0[0][1] = 1e-3;
    assert!(!is_a_nudge(&m, &[1.0, 0.5, 0.5], 9.0), "it has none");

    // Inside-band clearing under relative ridge with every slope nonzero
    // (as when variance underflows to 0 between solves while `beta` stays).
    let (mut stale, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    stale.beta.as_mut().unwrap().0[0][1] = 1e-3;
    assert!(
        stale.beta.as_ref().unwrap()[0][1..]
            .iter()
            .all(|&b| b != 0.0)
    );
    assert!(stale.may_have_stood_still(0), "nonzero stale beta is still");
    let x = [1.0, 0.5, 0.5];
    let y = own(&stale, &x) + 1e-3;
    let mut filled = stale.clone();
    filled.cross[0][1] = 1.2;
    let mut want = stale.clone();
    want.cross[0][1] = 0.0;
    for model in [&mut filled, &mut want] {
        model.step(&x, &[Some(y)], 1.0, 1.0);
        model.solve();
    }
    assert!(!filled.still(0, 1));
    assert_eq!(filled.cross, want.cross);
    assert_eq!(filled.beta, want.beta);
    // Once every feature has spread, `may_have_stood_still` is false even
    // though the intercept column's centered variance is 0.
    assert!(!filled.may_have_stood_still(0));

    // Through the origin, feature 0 sits in slot 0 and is still.
    let mut no_int = cfg(0.5, 150.0);
    no_int.fit_intercept = false;
    let (m_no_int, _) = stood_still(no_int, 0.0, true);
    assert!(m_no_int.may_have_stood_still(0));

    // A second target that has never been fitted is not read as still even when
    // target 0 is fitted (`beta.is_some()`), under either ridge mode.
    for relative_ridge in [true, false] {
        let mut c2 = every(cfg(0.5, 150.0), 1_000);
        c2.n_targets = 2;
        let mut two = Robust::new(c2).unwrap();
        if relative_ridge {
            two.set_ridge_relative(true).unwrap();
        }
        let mut d = Draws(17);
        for i in 0..80 {
            let xr = [0.0, d.normal(), d.normal()];
            two.step(&xr, &[Some(1.0 + 0.5 * d.normal()), None], 1.0, 1.0);
            if i % 40 == 39 {
                two.solve();
            }
        }
        assert!(two.fitted(0) && !two.fitted(1), "relative {relative_ridge}");
        assert!(two.may_have_stood_still(0), "relative {relative_ridge}");
        assert!(!two.may_have_stood_still(1), "relative {relative_ridge}");
    }
}

/// Through the origin (`fit_intercept = false`), `still` tests the raw second
/// moment `c_ii + m_i^2 == 0`. After a gap or weight jump where `aged << w`,
/// `(ab * d) * d` can underflow to 0 while the updated mean's square `m1^2`
/// becomes positive: `gives_first_spread` must still fire on both inside-band
/// (clearing `cross`) and outside-band rows, and must stay false whenever
/// `raw'` remains 0 or `b <= 0` / non-finite `w`.
#[test]
fn through_the_origin_sees_a_positive_mean_square_after_a_gap() {
    // 1. Inside-band / least-squares clearing after a clock gap (`aged ~ 1e-100`,
    //    `w = 1`, `x_0 = ±1e-120`): `(ab * d) * d == 0` while `m1^2 == 1e-240`.
    let mut c = cfg(0.5, 1.0);
    c.fit_intercept = false;
    let (base, _) = stood_still(c, 0.0, true);
    // Gap of 335 half-lives keeps `aged ~ 1e-100` (above `gaps::decay_into`'s
    // floor `w * f64::MIN_POSITIVE`).
    let gap = 335.0;
    let lam = base.cfg.decay.factor(gap);
    let aged = lam * base.wj[0];
    assert!(aged > 1e-105 && aged < 1e-95, "{aged:e}");
    for sign in [1.0, -1.0] {
        let x = [sign * 1e-120, 0.5, 0.5];
        let y = own(&base, &x) + 1e-3;
        let mut filled = base.clone();
        filled.cross[0][0] = 1.2;
        let mut want = base.clone();
        want.cross[0][0] = 0.0;
        for model in [&mut filled, &mut want] {
            model.step(&x, &[Some(y)], gap, 1.0);
            model.solve();
        }
        assert!(!filled.still(0, 0), "sign {sign}: raw' must be positive");
        assert_eq!(filled.cross, want.cross, "sign {sign}");
        assert_eq!(filled.beta, want.beta, "sign {sign}");
    }

    // 2. Outside-band fire when `aged << w` so `(ab * d) * d == 0` while
    //    `m1^2 > 0`: 300 rows at `weight = 1e-100` with no decay leave a drawn
    //    band (`kish = 300`) and `aged ~ 1e-97`; a row of weight `1e95` at
    //    `x_0 = ±1e-80` has `(ab * d) * d == 0` and `m1^2 = 1e-160 > 0`.
    let mut c_out = every(cfg(0.5, f64::INFINITY), 1_000);
    c_out.fit_intercept = false;
    let mut small = relative(c_out);
    let mut d = Draws(41);
    for i in 0..300 {
        let xr = [0.0, d.normal(), d.normal()];
        let y = -0.5 * xr[1] + 0.3 * xr[2] + 0.5 * d.normal();
        small.step(&xr, &[Some(y)], 1.0, 1e-100);
        if i % 50 == 40 {
            small.solve();
        }
    }
    assert!(small.still(0, 0) && small.row_band(0, 1.0).is_some());
    for sign in [1.0, -1.0] {
        let x = [sign * 1e-80, 0.5, 0.5];
        let y = own(&small, &x) + 6.0;
        let mut after = small.clone();
        after.step(&x, &[Some(y)], 1.0, 1e95);
        assert!(after.wj[0] > small.wj[0], "sign {sign}: entered Gram");
        assert!(!after.still(0, 0), "sign {sign}: raw' > 0");
        assert_ne!(after.beta, small.beta, "sign {sign}: solved immediately");
    }

    // 3. Direct check at `aged = 1e-280, w = 1, x_0 = ±1e-30` (fires), and at
    //    `x_0 = ±1e-170` (`raw'` stays 0 -> false), plus non-positive /
    //    overflowing / non-finite weights (`b <= 0` or NaN -> false).
    let mut direct = base.clone();
    for (x0, want) in [
        (1e-30, true),
        (-1e-30, true),
        (1e-170, false),
        (-1e-170, false),
    ] {
        direct.zbuf = RowBuf(vec![x0, 0.5, 0.5]);
        assert_eq!(
            direct.gives_first_spread(0, 1e-280, 1.0),
            want,
            "x0 = {x0:e}"
        );
    }
    direct.zbuf = RowBuf(vec![1.0, 0.5, 0.5]);
    assert!(
        !direct.gives_first_spread(0, 1e308, 1e308),
        "total overflow"
    );
    assert!(!direct.gives_first_spread(0, 100.0, f64::INFINITY), "inf w");
    assert!(!direct.gives_first_spread(0, 100.0, 0.0), "zero w");
    assert!(!direct.gives_first_spread(0, 100.0, f64::NAN), "nan w");

    // 4. Underflow sweep for `fit_intercept = false`: `gives_first_spread`
    //    matches `EwCov::update`'s `raw' > 0` on every point.
    let mut c_sw = cfg(0.5, 150.0);
    c_sw.fit_intercept = false;
    let (m_sw, _) = stood_still(c_sw, 0.0, true);
    let lam_sw = m_sw.cfg.decay.factor(1.0);
    let level = m_sw.row_band(0, lam_sw).unwrap().tau;
    let v = m_sw.residual_scale(0).unwrap() * level / 6.0;
    let (mut entered, mut nudged) = (0, 0);
    for e in 1_550..1_660 {
        let x = [-10f64.powf(-0.1 * f64::from(e)), 0.5, 0.5];
        let mut probe = m_sw.cov[0].clone();
        probe.update(&x, lam_sw, v);
        let mut after = m_sw.clone();
        after.step(&x, &[Some(own(&m_sw, &x) + 6.0)], 1.0, 1.0);
        let is_nudge = after.wj[0] == lam_sw * m_sw.wj[0];
        assert_eq!(!is_nudge, probe.raw(0, 0) > 0.0, "10^-{e}/10");
        assert_eq!(is_nudge, after.still(0, 0), "10^-{e}/10");
        if is_nudge {
            nudged += 1;
        } else {
            entered += 1;
        }
    }
    assert!(entered >= 30 && nudged >= 20, "{entered} {nudged}");
}

/// `may_lack_spread` is the fast-path guard before `gives_first_spread`: false
/// only when the kept band system holds every feature and the leverage is
/// finite, and true on a dropped column, an infinite movement, or no system.
#[test]
fn may_lack_spread_reads_the_band_system_and_movement() {
    let (mut dropped, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    dropped.zbuf = RowBuf(vec![1.0, 0.0, 0.5, 0.5]);
    let mv_dropped = dropped.nudge_movement(0);
    assert!(mv_dropped.is_finite());
    assert!(dropped.may_lack_spread(0, mv_dropped), "column left out");

    // Move feature 0 so every column enters `sys.keep`.
    let mut full = dropped.clone();
    full.step(
        &[1.0, 0.5, 0.5],
        &[Some(own(&full, &[1.0, 0.5, 0.5]) + 6.0)],
        1.0,
        1.0,
    );
    full.zbuf = RowBuf(vec![1.0, 1.0, 0.5, 0.5]);
    let mv_full = full.nudge_movement(0);
    assert!(mv_full.is_finite());
    assert!(
        !full.may_lack_spread(0, mv_full),
        "all columns kept, finite"
    );
    assert!(full.may_lack_spread(0, f64::INFINITY), "infinite movement");

    full.systems.0[0] = None;
    assert!(full.may_lack_spread(0, mv_full), "no built system");
}

/// A row that enters leaves the feature with spread, so none does so twice:
/// where the weight it enters at would leave its square under the doubles, it
/// is a nudge as it was, and the features it can speak of are learned from it.
/// Tested at unit weight (`w << aged`) and at `v ≈ 0.5 * aged` where misforming
/// `aged + w` shifts `ab` by an order of magnitude.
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
            assert!(is_a_nudge(&after, &x, 9.0), "same moved x: 10^-{e}/10");
            entered += 1;
        }
    }
    assert!(entered >= 50 && nudged >= 20, "{entered} {nudged}");

    // Sweep with `v ≈ 0.5 * aged` so `aged + w` vs `aged - w` (9x on `ab`) or
    // `aged * w` diverges from `EwCov::update`'s exact threshold.
    let lam = m.cfg.decay.factor(1.0);
    let aged = lam * m.wj[0];
    let level = m.row_band(0, lam).unwrap().tau;
    let scale = m.residual_scale(0).unwrap();
    let w_row = (0.5 * aged) * 6.0 / (scale * level);
    let v = w_row * scale * level / 6.0;
    assert!((v / aged - 0.5).abs() < 1e-12);
    let (mut heavy_in, mut heavy_out) = (0, 0);
    for e in 1_580..1_650 {
        let x = [10f64.powf(-0.1 * f64::from(e)), 0.5, 0.5];
        let mut probe = m.cov[0].clone();
        probe.update(&[1.0, x[0], x[1], x[2]], lam, v);
        let mut after = m.clone();
        after.step(&x, &[Some(own(&m, &x) + 6.0)], 1.0, w_row);
        let did_enter = after.wj[0] != aged;
        assert_eq!(did_enter, probe.cov(1, 1) > 0.0, "heavy 10^-{e}/10");
        assert_eq!(did_enter, !after.still(0, 1), "heavy 10^-{e}/10");
        if did_enter {
            heavy_in += 1;
        } else {
            heavy_out += 1;
        }
    }
    assert!(heavy_in >= 20 && heavy_out >= 15, "{heavy_in} {heavy_out}");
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

/// A row of weight 0 moves nothing, a filled cross-moment and the band system
/// included (hard rule 9), a non-finite nudge builds no band system, and
/// Huber's rows are never read for it: each enters its Gram.
#[test]
fn a_row_of_no_weight_and_hubers_rows_are_not_read() {
    let (mut m, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let lam = m.cfg.decay.factor(1.0);
    let x0 = [1.0, 0.5, 0.5];
    assert!(matches!(
        m.row_update(20.0, own(&m, &x0), m.residual_scale(0), 0.0, m.row_band(0, lam)),
        RowUpdate::Nudge { nudge } if nudge.is_finite()
    ));
    m.cross[0][1] = 0.25;
    m.systems.0[0] = None;
    let mut after = m.clone();
    after.step(&x0, &[Some(20.0)], 1.0, 0.0);
    assert_eq!((&after.cross, &after.beta), (&m.cross, &m.beta));
    assert!(after.still(0, 1));
    assert!(
        after.systems.0[0].is_none(),
        "weight 0 builds no band system"
    );

    // An outside-band row whose score `weight * scale * psi` overflows to
    // `+inf` (usable `x`, `y`, `weight <= 1e100` against an extreme MAD scale)
    // must not enter `nudge_movement` or build a band system.
    let (mut ov, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    ov.iqr[0].reset();
    ov.iqr[0].add(0.0, 1.0);
    ov.iqr[0].add(-1e220, 1.0);
    ov.iqr[0].add(1e220, 1.0);
    let scale = ov.residual_scale(0).unwrap();
    assert!(scale > 1e219 && scale.is_finite(), "{scale:e}");
    ov.beta.as_mut().unwrap().0[0][2] = -1e150;
    let x_ov = [1.0, 1e100, 0.5];
    assert!(matches!(
        ov.row_update(0.0, own(&ov, &x_ov), Some(scale), 1e100, ov.row_band(0, lam)),
        RowUpdate::Nudge { nudge } if !nudge.is_finite()
    ));
    ov.systems.0[0] = None;
    ov.step(&x_ov, &[Some(0.0)], 1.0, 1e100);
    assert!(
        ov.systems.0[0].is_none(),
        "non-finite nudge builds no band system"
    );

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
/// other features' are left as they are, and an inside-band row that does not
/// move the still feature leaves its cross-moment intact.
#[test]
fn a_filled_cross_moment_is_cleared_by_the_first_row() {
    let (clean, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let lam = clean.cfg.decay.factor(1.0);
    // An inside-band row that does not move the still feature must not clear
    // its cross-moment.
    let stay_x = [0.0, 0.5, 0.5];
    let stay_y = own(&clean, &stay_x) + 1e-3;
    assert!(matches!(
        clean.row_update(
            stay_y,
            own(&clean, &stay_x),
            clean.residual_scale(0),
            1.0,
            clean.row_band(0, lam),
        ),
        RowUpdate::Fit { .. }
    ));
    let mut untouched = clean.clone();
    untouched.cross[0][1] = 1.2;
    assert!(untouched.may_have_stood_still(0));
    untouched.step(&stay_x, &[Some(stay_y)], 1.0, 1.0);
    assert!(untouched.still(0, 1));
    assert!(untouched.cross[0][1] > 1.0, "{}", untouched.cross[0][1]);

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

/// Rescaling the feature, target, or weights by powers of two leaves the
/// switch unchanged up to floating-point rounding of the sketch and solve
/// (held to 1e-9 relative).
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

/// A schema-75 state with a still feature and a filled cross-moment restores
/// through `scale_weight` with the feature still at zero variance and clears
/// its cross-moment on the first moving row (both outside and inside the band).
#[test]
fn a_schema_75_state_with_a_filled_cross_moment_clears_on_first_move() {
    let (clean, _) = stood_still(cfg(0.5, 150.0), 0.0, true);
    let make_v75 = |cross1: f64| {
        let mut st = clean.state();
        let crate::ModelState::Robust(r) = &mut st.model else {
            unreachable!()
        };
        r.cross[0][1] = cross1;
        r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, 1);
        r.iqr.clear();
        r.level.clear();
        r.vsq.clear();
        r.wband.clear();
        st.schema_version = 75;
        let bytes = rmp_serde::to_vec(&st).unwrap();
        let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
        Robust::restore(&decoded).unwrap()
    };
    let filled_base = make_v75(1.2);
    let clean_base = make_v75(0.0);
    assert!(filled_base.still(0, 1));
    assert_eq!(filled_base.cross[0][1], 1.2);
    assert_ne!(filled_base.wj[0], clean.wj[0], "scale_weight ran");
    assert_eq!(
        filled_base.wj[0].to_bits(),
        filled_base.cov[0].n_eff().to_bits()
    );

    for off in [6.0, 1e-3] {
        let x = [1.0, 0.5, 0.5];
        let y = own(&filled_base, &x) + off;
        let mut filled = filled_base.clone();
        let mut want = clean_base.clone();
        for m in [&mut filled, &mut want] {
            m.step(&x, &[Some(y)], 1.0, 1.0);
            m.solve();
        }
        assert!(!filled.still(0, 1), "{off}");
        assert_eq!(filled.cross, want.cross, "{off}");
        assert_eq!(filled.beta, want.beta, "{off}");
    }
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
