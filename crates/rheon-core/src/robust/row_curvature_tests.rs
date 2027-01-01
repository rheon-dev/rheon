//! The default ridge's own scales, the rows that enter by their step, the
//! refined solve and the refits' sums, each against its definition
//! ([`super::row_curvature`]; PLAN 1088 and 1089). The systems are solved by
//! faer's LU and the variances summed from the rows, so none of the model's own
//! arithmetic is in what it is held to.

use super::*;
use crate::{HuberNorm, OnlineModel, oracle};

const TAUS: [f64; 3] = [0.1, 0.5, 0.95];

pub(super) fn cfg(loss: RobustLoss, fit_intercept: bool, half_life: f64) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept,
        decay: Decay::Halflife(half_life),
        loss,
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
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
        norm: HuberNorm::Huber,
    }
}

pub(super) fn model(cfg: RobustCfg) -> Robust {
    let mut m = Robust::new(cfg).unwrap();
    m.set_ridge_by_curvature(true).unwrap();
    m
}

/// Uniforms on `(0, 1)`, and sums of twelve of them less six.
pub(super) struct Draws(pub(super) u64);

impl Draws {
    pub(super) fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub(super) fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

pub(super) type Row = ([f64; 2], f64, f64);

/// `n` rows `y = 1 + 2x₀ − x₁ + e`, weights of 0 among them, and where `wild`
/// from row 300 one in fifty with `x₀` at 1e2, 1e3, … that the target has no
/// part of.
fn rows(seed: u64, n: usize, wild: bool) -> Vec<Row> {
    let mut d = Draws(seed);
    let mut at = 10.0;
    (0..n)
        .map(|i| {
            let mut x = [d.normal(), 0.3 + d.normal()];
            let y = 1.0 + 2.0 * x[0] - x[1] + 0.5 * d.normal();
            if d.uniform() < 0.02 && wild && i >= 300 {
                at *= 10.0;
                x[0] = at;
            }
            let w = [0.0, 0.5, 1.0, 1.0, 2.0][(5.0 * d.uniform()) as usize];
            (x, y, w)
        })
        .collect()
}

/// The model's own fit at `x`, without the level.
pub(super) fn own(m: &Robust, x: &[f64]) -> f64 {
    m.beta
        .as_ref()
        .map_or(f64::NAN, |b| fitted(&b[0], x, m.cfg.fit_intercept))
}

/// Target 0's sums as raw moments: `Σ z zᵀ`, `Σ z y`, over the weight `W`.
pub(super) fn raw_sums(m: &Robust) -> (Vec<f64>, Vec<f64>, f64) {
    let (k, cov) = (m.cfg.k_total(), &m.cov[0]);
    let y = m.ybar[0] + m.ybar_lo[0];
    let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = cov.cov(i, j) + cov.mean(i) * cov.mean(j);
        }
        b[i] = m.cross[0][i] + cov.mean(i) * y;
    }
    (a, b, m.wj[0])
}

/// The scale of each feature, squared: its variance over `seen`, rows at their
/// weights, or its mean square through the origin.
fn scales(seen: &[([f64; 2], f64)], intercept: bool) -> [f64; 2] {
    let total: f64 = seen.iter().map(|r| r.1).sum();
    [0, 1].map(|i| {
        let mean = seen.iter().map(|(x, v)| v * x[i]).sum::<f64>() / total;
        let about = if intercept { mean } else { 0.0 };
        seen.iter()
            .map(|(x, v)| v * (x[i] - about).powi(2))
            .sum::<f64>()
            / total
    })
}

/// `β₁ = (M + λD²)⁻¹ m` and `β₁ + λ(M + λD²)⁻¹D²β₁`, the intercept unpenalized.
fn refined(a: &[f64], b: &[f64], d2: [f64; 2], ridge: f64) -> Vec<f64> {
    let k = b.len();
    let mut a = a.to_vec();
    for (i, d2) in d2.iter().enumerate() {
        let at = k - 2 + i;
        a[at * k + at] += ridge * d2;
    }
    let first = oracle::solve(&a, b);
    let mut pull = vec![0.0; k];
    for i in 0..2 {
        pull[k - 2 + i] = ridge * d2[i] * first[k - 2 + i];
    }
    let more = oracle::solve(&a, &pull);
    first.iter().zip(more).map(|(a, b)| a + b).collect()
}

/// A row's curvature and where its score is 0, off the definition: the loss's
/// half-width `h = s·width` and the level `tau` it is smoothed at.
fn secant(w: f64, r: f64, s: f64, band: Drawn) -> (f64, f64) {
    let h = s * band.width;
    if r.abs() < h {
        return (w / (2.0 * band.width), f64::NAN);
    }
    let t0 = -2.0 * h * (band.tau - 0.5);
    let score = if r > 0.0 { band.tau } else { band.tau - 1.0 };
    (w * s * score / (r - t0), t0)
}

/// `1 + u'A⁻¹u`, or `u'A⁻¹u` through the origin, of the row at `x`.
fn leverage(m: &Robust, x: &[f64; 2], d2: [f64; 2]) -> f64 {
    let (a, _, _) = raw_sums(m);
    let k = m.cfg.k_total();
    let mut c = [0.0; 4];
    let at = |i: usize, j: usize| a[(k - 2 + i) * k + k - 2 + j];
    let mean = |i: usize| if k == 3 { a[k - 2 + i] } else { 0.0 };
    for i in 0..2 {
        for j in 0..2 {
            c[i * 2 + j] = at(i, j) - mean(i) * mean(j);
        }
        c[i * 2 + i] += m.cfg.ridge * d2[i];
    }
    let u = [x[0] - mean(0), x[1] - mean(1)];
    (if k == 3 { 1.0 } else { 0.0 }) + oracle::quad_form(&c, &u)
}

pub(super) fn close(got: f64, want: f64, rel: f64, what: impl std::fmt::Display) {
    assert!(
        (got - want).abs() <= rel * want.abs().max(1e-12),
        "{what}: {got} against {want}"
    );
}

/// Each row of a stream with wild values: the scales take it at its curvature,
/// it enters the Gram exactly where its step would pass its target, and the
/// solve is refined, at each level, with an intercept and through the origin.
#[test]
fn every_row_is_taken_as_the_rule_defines_it() {
    for (tau, intercept) in TAUS.iter().flat_map(|&t| [(t, true), (t, false)]) {
        let case = format!("{tau}, intercept {intercept}");
        let mut m = model(cfg(RobustLoss::Quantile { tau }, intercept, 300.0));
        let lam = m.cfg.decay.factor(1.0);
        let mut seen: Vec<([f64; 2], f64)> = Vec::new();
        // The scales as of the Gram's last row, which the system is made in.
        let mut d2 = [0.0; 2];
        let (mut entered, mut nudged, mut inside) = (0, 0, 0);
        for (i, (x, y, w)) in rows(3, 900, true).into_iter().enumerate() {
            let before = m.clone();
            m.step(&x, &[Some(y)], 1.0, w);
            seen.iter_mut().for_each(|r| r.1 *= lam);
            if w == 0.0 {
                // It ages the sums by its clock, and moves no scale.
                let d = |m: &Robust| m.spread[0].parts().1.to_vec();
                assert_eq!(d(&before), d(&m), "{case}, row {i}");
                assert!(m.wj[0] <= lam * before.wj[0] || i == 0, "{case}, row {i}");
                continue;
            }
            let fitted = before.beta.is_some();
            let (band, s) = (before.row_band(0, lam), before.residual_scale(0));
            let (Some(band), Some(s), true) = (band, s, fitted) else {
                // A least-squares row, whose weight is its curvature.
                seen.push((x, w));
                d2 = scales(&seen, intercept);
                continue;
            };
            let r = y - own(&before, &x);
            let (c, t0) = secant(w, r, s, band);
            let aged = lam * before.wj[0];
            if t0.is_nan() {
                inside += 1;
                close(m.wj[0], aged + c, 1e-12, format!("{case}, row {i}, inside"));
            } else {
                let step = c * leverage(&before, &x, d2) / aged;
                assert!((step - 1.0).abs() > 1e-6, "{case}, row {i}: at the edge");
                let enters = step > 1.0;
                let grown = aged + if enters { c } else { 0.0 };
                close(m.wj[0], grown, 1e-12, format!("{case}, row {i}, at {step}"));
                assert_eq!(m.wband[0], lam * before.wband[0], "{case}, row {i}");
                if enters {
                    entered += 1;
                    // At its own target: the sums of the rows before it and
                    // `c z zᵀ`, `c z (y − t₀)`.
                    let k = m.cfg.k_total();
                    let (b0, b1) = (raw_sums(&before), raw_sums(&m));
                    let mut z = vec![1.0; k];
                    z[k - 2..].copy_from_slice(&x);
                    for (i2, z) in z.iter().enumerate() {
                        let want = aged * b0.1[i2] + c * z * (y - t0);
                        let size = aged * b0.1[i2].abs() + (c * z * (y - t0)).abs();
                        let off = (grown * b1.1[i2] - want).abs();
                        assert!(off <= 1e-9 * size, "{case}, row {i}: {off} of {size}");
                    }
                } else {
                    nudged += 1;
                }
            }
            seen.push((x, c));
            if m.wj[0] > aged {
                d2 = scales(&seen, intercept);
            }
            let (got, _) = m.band_scales(0);
            for i2 in 0..2 {
                close(
                    got[i2].powi(2),
                    d2[i2],
                    1e-9,
                    format!("{case}, row {i}, scale"),
                );
            }
            let (a, b, _) = raw_sums(&m);
            let want = refined(&a, &b, d2, m.cfg.ridge);
            let got = &m.beta.as_ref().unwrap()[0];
            // Judged by the predictions, over each feature's own size.
            for (i2, (g, w)) in got.iter().zip(&want).enumerate() {
                let size = if i2 + 2 < want.len() {
                    1.0
                } else {
                    d2[i2 + 2 - want.len()].sqrt()
                };
                assert!(
                    (g - w).abs() * size < 1e-5,
                    "{case}, row {i}: {got:?} against {want:?}"
                );
            }
        }
        assert!(entered >= 3, "{case}: {entered} entered");
        assert!(nudged >= 100 && inside >= 20, "{case}: {nudged}, {inside}");
    }
}

/// On either side of the entry's edge, and it is where the definition has it.
#[test]
fn a_row_enters_where_its_step_reaches_its_target() {
    for (tau, intercept) in TAUS.iter().flat_map(|&t| [(t, true), (t, false)]) {
        let mut m = model(cfg(RobustLoss::Quantile { tau }, intercept, 300.0));
        let mut seen = Vec::new();
        for (x, y, _) in rows(5, 600, false) {
            m.step(&x, &[Some(y)], 1.0, 1.0);
            seen.push(x);
        }
        let lam = m.cfg.decay.factor(1.0);
        let (band, s) = (m.row_band(0, lam).unwrap(), m.residual_scale(0).unwrap());
        let d = m.spread[0].clone();
        let d2 = [0, 1].map(|i| if intercept { d.var(i) } else { d.raw(i) });
        for r in [20.0 * s, -20.0 * s] {
            let enters = |x0: f64| {
                let mut after = m.clone();
                let x = [x0, 0.1];
                after.step(&x, &[Some(own(&m, &x) + r)], 1.0, 1.0);
                after.wj[0] > lam * m.wj[0]
            };
            let (mut low, mut high) = (1.0, 1e6);
            assert!(!enters(low) && enters(high), "{tau}, {intercept}, {r}");
            for _ in 0..60 {
                let mid = 0.5 * (low + high);
                if enters(mid) {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let (c, _) = secant(1.0, r, s, band);
            let step = c * leverage(&m, &[high, 0.1], d2) / (lam * m.wj[0]);
            close(step, 1.0, 1e-6, format!("{tau}, {intercept}, {r}"));
        }
    }
}

/// One wild value of a feature of size 1, which the target follows, in a row
/// whose target is off by 50: the slopes stay where the other rows have them,
/// without a half-life. With every row's weight in the scales the first loses
/// part of its size or all of it, for good.
#[test]
fn a_wild_value_leaves_the_slopes() {
    for loss in [
        RobustLoss::Quantile { tau: 0.5 },
        RobustLoss::Quantile { tau: 0.9 },
        RobustLoss::Huber { delta: 1.345 },
    ] {
        for refit_rows in [0, 200] {
            let c = RobustCfg {
                refit_rows,
                ..cfg(loss, true, f64::INFINITY)
            };
            let mut on = model(c.clone());
            let mut off = Robust::new(c).unwrap();
            off.set_ridge_relative(true).unwrap();
            for (i, (mut x, mut y, _)) in rows(11, 1_500, false).into_iter().enumerate() {
                if i == 300 {
                    // A true one: the target has the slope's part of it.
                    y += 2.0 * (1e7 - x[0]);
                    x[0] = 1e7;
                    y += 50.0;
                }
                for m in [&mut on, &mut off] {
                    m.step(&x, &[Some(y)], 1.0, 1.0);
                }
            }
            let slopes = |m: &Robust| m.beta.as_ref().unwrap()[0][1..].to_vec();
            let case = format!("{loss:?}, refit {refit_rows}");
            let (on, off) = (slopes(&on), slopes(&off));
            assert!((on[0] - 2.0).abs() < 0.1, "{case}: {on:?}");
            assert!((on[1] + 1.0).abs() < 0.1, "{case}: {on:?}");
            assert!(
                (off[0] - 2.0).abs() > 0.2,
                "{case}: without the rule {off:?}"
            );
        }
    }
}

/// A refit's rebuilt sums against their definition: every row in the band at
/// `v/(2 width)`, each outside it whose step would pass its target at its
/// curvature, the band's weight the band's alone, the scales every row's
/// curvature, and a solution that is the passes' fit. Without a wild row none
/// enters, and the Gram is the one without the rule, to the bit.
#[test]
fn a_refits_sums_are_the_rules() {
    for (tau, intercept) in TAUS.iter().flat_map(|&t| [(t, true), (t, false)]) {
        for wild in [false, true] {
            let case = format!("{tau}, intercept {intercept}, wild {wild}");
            let c = RobustCfg {
                refit_rows: 700,
                ..cfg(RobustLoss::Quantile { tau }, intercept, 400.0)
            };
            let mut m = model(c);
            for (x, y, w) in rows(11, 600, wild) {
                m.step(&x, &[Some(y)], 1.0, w);
            }
            let held = m.refit[0].take();
            let rows = Rows::new(&held.rows, &held.ages, 2);
            let v = rows.decayed_weights();
            let b: Vec<f64> = if intercept {
                vec![1.1, 1.9, -0.9]
            } else {
                vec![1.9, -0.9]
            };
            let r: Vec<f64> = (0..rows.len())
                .map(|i| rows.y(i) - fitted(&b, rows.x(i), intercept))
                .collect();
            let (s, band) = (0.6, Drawn { width: 0.5, tau });
            let h = s * band.width;
            let mut off = m.clone();
            off.set_ridge_relative(true).unwrap();
            let k = b.len();
            for m in [&mut m, &mut off] {
                let mut z = vec![0.0; k];
                m.rebuild_sums(
                    0,
                    (&rows, &v),
                    (&b, &r),
                    (h, band.width, tau),
                    (false, &mut z),
                );
            }

            let c: Vec<f64> = (0..v.len())
                .map(|i| secant(v[i], r[i], s, band).0)
                .collect();
            let at = |i: usize| [rows.x(i)[0], rows.x(i)[1]];
            let all: Vec<_> = (0..v.len()).map(|i| (at(i), c[i])).collect();
            let d2 = scales(&all, intercept);
            for (i, d2) in d2.iter().enumerate() {
                close(m.band_scales(0).0[i].powi(2), *d2, 1e-9, &case);
            }
            let inside: Vec<_> = (0..v.len()).filter(|&i| r[i].abs() < h).collect();
            let in_band: f64 = inside.iter().map(|&i| v[i]).sum();
            close(m.wband[0], in_band, 1e-12, &case);
            // The band's own system, from its rows alone.
            let band_only = |at_weight: &dyn Fn(usize) -> f64| {
                let (mut a, mut w) = (vec![0.0; k * k], 0.0);
                for i in 0..v.len() {
                    let (c, x) = (at_weight(i), at(i));
                    let mut z = vec![1.0; k];
                    z[k - 2..].copy_from_slice(&x);
                    w += c;
                    for p in 0..k * k {
                        a[p] += c * z[p / k] * z[p % k];
                    }
                }
                a.iter_mut().for_each(|a| *a /= w);
                (a, w)
            };
            let (a, aged) = band_only(&|i| if r[i].abs() < h { c[i] } else { 0.0 });
            let mut centred = [0.0; 4];
            let mean = |i: usize| if intercept { a[1 + i] } else { 0.0 };
            for (p, c) in centred.iter_mut().enumerate() {
                let (i, j) = (p / 2, p % 2);
                *c = a[(k - 2 + i) * k + k - 2 + j] - mean(i) * mean(j);
                *c += if i == j { m.cfg.ridge * d2[i] } else { 0.0 };
            }
            let enters = |i: usize| {
                let u = [at(i)[0] - mean(0), at(i)[1] - mean(1)];
                let lever = oracle::quad_form(&centred, &u) + if intercept { 1.0 } else { 0.0 };
                r[i].abs() >= h && c[i] * lever / aged > 1.0
            };
            let entered = (0..v.len()).filter(|&i| enters(i)).count();
            assert_eq!(entered > 0, wild, "{case}: {entered} entered");
            let taken = |i: usize| {
                if r[i].abs() < h || enters(i) {
                    c[i]
                } else {
                    0.0
                }
            };
            let (a, total) = band_only(&taken);
            close(m.wj[0], total, 1e-12, &case);
            let (got, cross, _) = raw_sums(&m);
            for p in 0..k * k {
                let size = (a[p / k * (k + 1)] * a[p % k * (k + 1)]).sqrt();
                assert!(
                    (got[p] - a[p]).abs() <= 1e-11 * size,
                    "{case}: {got:?}, {a:?}"
                );
            }
            let fit = oracle::solve(&got, &cross);
            for i in 0..v.len() {
                let d = fitted(&fit, rows.x(i), intercept) - fitted(&b, rows.x(i), intercept);
                let size = 1.0 + fitted(&b, rows.x(i), intercept).abs();
                assert!(d.abs() < 1e-7 * size, "{case}: {fit:?} for {b:?}");
            }
            if !wild {
                assert_eq!((&m.cov, &m.wj, &m.wband), (&off.cov, &off.wj, &off.wband));
            }
        }
    }
}

/// Two groups told apart by a feature of ±1: the 0.9 quantile of the one is a
/// value its targets repeat, which the refit's band closes on, and of the other
/// it is not. One wild row among those the refit holds is then all the
/// curvature the rebuilt Gram has between the groups, and the passes stop with
/// the loss still sloping that way. Solved as the rows left them, the sums
/// served 1,686 after the refit on one of these streams; the fit stays within
/// the targets' range.
#[test]
fn a_refit_that_stops_short_leaves_sums_that_solve_to_its_fit() {
    for seed in 0..40 {
        let mut d = Draws(seed);
        let c = RobustCfg {
            refit_rows: 300,
            ..cfg(RobustLoss::Quantile { tau: 0.9 }, true, 500.0)
        };
        let mut m = model(c);
        let wild = 20 + (260.0 * d.uniform()) as usize;
        for i in 0..400 {
            let side = if d.uniform() < 0.5 { -1.0 } else { 1.0 };
            let mut x = [d.normal().exp(), side];
            let off = d.uniform() > if side > 0.0 { 0.8 } else { 0.95 };
            let mut y = if off {
                0.87 * (3.0 * d.uniform()).ceil()
            } else {
                0.0
            };
            if i == wild {
                (x, y) = ([1e6, 1.0], 0.0);
            }
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 300 {
                assert!(p.abs() < 5.0, "seed {seed}, row {i}: {p}");
            }
        }
        assert!(m.refit_status()[0].done);
    }
}

/// A row a redescending norm rejects brings the fit nothing and its features
/// move no scale; a `huber` row past the cut counts at its weight in the Gram,
/// and the refit's scales are the rows at the weights it leaves them.
#[test]
fn hubers_scales_are_its_grams() {
    for norm in [HuberNorm::Huber, HuberNorm::Tukey] {
        for refit_rows in [0, 150] {
            let delta = norm.default_delta();
            let mut m = model(RobustCfg {
                norm,
                refit_rows,
                ..cfg(RobustLoss::Huber { delta }, true, 200.0)
            });
            let mut rejected = 0;
            for (i, (mut x, mut y, w)) in rows(13, 500, false).into_iter().enumerate() {
                if i % 40 == 35 && i > 200 {
                    (x[0], y) = (1e4, if i % 80 == 35 { 1e6 } else { -1e6 });
                }
                let before = m.spread[0].clone();
                m.step(&x, &[Some(y)], 1.0, w);
                let learned = m.refit.first().is_none_or(|r| !r.open());
                if norm == HuberNorm::Tukey && i % 40 == 35 && i > 200 && learned && w > 0.0 {
                    assert_eq!(before.var(0), m.spread[0].var(0), "row {i}");
                    rejected += 1;
                }
            }
            assert!(norm == HuberNorm::Huber || rejected > 2);
            // One variance, of the features, over the rows the Gram holds.
            for i in 0..2 {
                let (got, gram) = (m.spread[0].var(i), m.cov[0].cov(i + 1, i + 1));
                close(
                    got,
                    gram,
                    1e-9,
                    format!("{norm:?}, refit {refit_rows}, {i}"),
                );
            }
            close(m.spread[0].n_eff(), m.wj[0], 1e-9, format!("{norm:?}"));
        }
    }
}

/// The flag goes with the relative ridge: it is refused where that is, leaves
/// with it, and a state with one and not the other is damaged.
#[test]
fn the_flag_goes_with_the_relative_ridge() {
    let c = cfg(RobustLoss::Quantile { tau: 0.5 }, true, 100.0);
    let mut m = model(c.clone());
    assert!(m.ridge_by_curvature() && m.ridge_relative());
    m.set_ridge_relative(true).unwrap();
    assert!(!m.ridge_by_curvature() && m.ridge_relative());
    m.set_ridge_by_curvature(true).unwrap();
    m.set_ridge_by_curvature(false).unwrap();
    assert!(!m.ridge_by_curvature() && !m.ridge_relative());
    let mut standardized = Robust::new(RobustCfg {
        standardize: true,
        ..c
    })
    .unwrap();
    assert!(standardized.set_ridge_by_curvature(true).is_err());
    assert!(!standardized.ridge_by_curvature());

    m.set_ridge_by_curvature(true).unwrap();
    for (x, y, w) in rows(1, 50, false) {
        m.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(Robust::restore(&m.state()).unwrap() == m);
    m.ridge_relative = false;
    let refused = Robust::restore(&m.state()).unwrap_err().to_string();
    assert!(refused.contains("damaged"), "{refused}");
}

/// `huber`'s MAD sketches place their band by weight where the scales are the
/// curvature's, through a refit that rebuilds them, a save and a load; a state
/// whose sketch and flag disagree is damaged.
#[test]
fn hubers_sketch_holds_the_heavier_with_the_flag() {
    let c = RobustCfg {
        refit_rows: 60,
        ..cfg(RobustLoss::Huber { delta: 1.345 }, true, 100.0)
    };
    let holds = |m: &Robust| m.mad.iter().all(EwQuantile::holds_the_heavier);
    let mut m = model(c);
    assert!(!m.mad.is_empty() && holds(&m));
    for (i, (x, y, w)) in rows(1, 100, false).into_iter().enumerate() {
        m.step(&x, &[Some(y)], 1.0, w);
        assert!(holds(&m), "{i}");
    }
    assert!(m.refit_status()[0].done);
    let back = Robust::restore(&m.state()).unwrap();
    assert!(back == m && holds(&back));
    m.mad[0].hold_the_heavier(false);
    let refused = Robust::restore(&m.state()).unwrap_err().to_string();
    assert!(
        refused.contains("residual scale keeps its band"),
        "{refused}"
    );
    m.set_ridge_relative(true).unwrap();
    assert!(!holds(&m) && Robust::restore(&m.state()).is_ok());
}
