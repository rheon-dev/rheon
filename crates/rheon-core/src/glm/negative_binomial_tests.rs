//! The negative binomial's exact upward step under the log link (the module
//! docs, *The exact step under the log link*; PLAN 916): its root against the
//! equation it solves and against the two families it lies between; the step
//! on a row and in a cadence's block against the oracle's LU, at weights, an
//! offset and more features; the rows it leaves, the Fisher step's to the
//! bit; and what the Fisher step served without it.

use super::prox_tests::{full, gamma_draw, lcg, normal, poisson_draw};
use super::tests::cfg_of;
use super::*;
use crate::oracle;

/// `h(u) = u − η − wq (y − e^u)/(1 + α e^u)`, from its definition.
fn h_of(u: f64, eta: f64, wq: f64, y: f64, alpha: f64) -> f64 {
    u - eta - wq * (y - u.exp()) / (1.0 + alpha * u.exp())
}

/// The root of [`h_of`] in `[η, ln y]` by bisection to the doubles' rounding.
fn bisect(eta: f64, wq: f64, y: f64, alpha: f64) -> f64 {
    let (mut lo, mut hi) = (eta, y.ln());
    loop {
        let mid = lo + 0.5 * (hi - lo);
        if !(mid > lo && mid < hi) {
            return mid;
        }
        if h_of(mid, eta, wq, y, alpha) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
}

/// A bound on the root's passes over the draws below: 8 or fewer on all but
/// 30 of 180,000 draws like them, and 12 at most. [`guard_root`]'s passes on
/// this equation went between the bracket's ends until the cap of 64 and
/// stopped at neither.
const MOST_ROOT_PASSES: u32 = 14;

/// **The root solves its equation in `(η, ln y]`, in a few passes**, over
/// `α` from 1e-9 to 1e6, `η` from −30 (the clip) to 5, `ln y − η` from 1e-9
/// to 600 and `wq` from 1e-12 to 1e12: it matches a bisection to the
/// rounding of `h`'s own terms, `h`'s slope being at least 1. Where `wq` is
/// not a positive, finite number the root is `ln y`.
#[test]
fn the_root_solves_its_equation() {
    let mut s = 916u64;
    let eps = f64::EPSILON;
    let (mut most, mut inner) = (0, 0);
    for alpha in [1e-9, 0.01, 0.5, 2.0, 50.0, 1e6] {
        for _ in 0..2000 {
            let eta = -30.0 + 35.0 * lcg(&mut s);
            let gap = 10f64.powf(-9.0 + (9.0 + 600f64.log10()) * lcg(&mut s).sqrt());
            let wq = 10f64.powf(-12.0 + 24.0 * lcg(&mut s));
            let y = (eta + gap).exp();
            let top = y.ln() - eta;
            if !(top > 0.0 && y.is_finite()) {
                continue;
            }
            let (d, passes) = negative_binomial_root(eta, eta.exp(), wq, alpha, y);
            let u = eta + d;
            most = most.max(passes);
            let what = format!("alpha {alpha} eta {eta} y {y} wq {wq}: move {d}");
            assert!(d >= 0.0 && d <= top, "{what} of {top}");
            inner += usize::from(d < 0.99 * top && d > 1e-6);
            let e = y / (1.0 + alpha * u.exp());
            let terms = u.abs() + eta.abs() + wq * e * (1.0 + (u - y.ln()).exp());
            // The bisection's `y − e^u` cancels near `ln y`, by an ulp of
            // `y` and of `e^u`, itself good to its argument's size in ulps.
            let slope = 1.0 + wq * e * (u - y.ln()).exp();
            let tol = 16.0 * eps * terms * (2.0 + y.ln().abs() + u.abs()) / slope;
            let b = bisect(eta, wq, y, alpha);
            assert!(
                (u - b).abs() <= tol + 8.0 * eps * (u.abs() + eta.abs()),
                "{what}: {u} against {b}, tol {tol}"
            );
        }
        for (eta, y) in [(-30.0, 1e300), (5.0, 1e300), (-30.0, 1e-12)] {
            for wq in [1e-300, 1.0, 1e300] {
                let (d, _) = negative_binomial_root(eta, eta.exp(), wq, alpha, y);
                assert!(
                    d >= 0.0 && d <= y.ln() - eta,
                    "alpha {alpha} eta {eta} y {y} wq {wq}: {d}"
                );
            }
        }
        for wq in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                negative_binomial_root(0.5, 0.5f64.exp(), wq, alpha, 10.0),
                (10f64.ln() - 0.5, 0),
                "{wq}"
            );
        }
    }
    assert!(inner > 1000, "{inner} roots inside the bracket");
    assert!(most <= MOST_ROOT_PASSES, "{most} passes");
}

/// **Between the Poisson and the Gamma.** As `α` falls to 0 the root is the
/// Poisson's, `G = y − e^u`; where `α e^u` is far above 1, `G` is the
/// Gamma's over `α`, and the root the Gamma's at `wq/α`.
#[test]
fn the_root_is_the_poissons_and_the_gammas_at_its_ends() {
    let mut s = 917u64;
    for _ in 0..2000 {
        let eta = -4.0 + 10.0 * lcg(&mut s);
        let y = (eta + 6.0 * lcg(&mut s)).exp();
        let wq = 10f64.powf(-4.0 + 6.0 * lcg(&mut s));
        let (want, _) = guard_root(eta, wq, 1.0, y.ln());
        for (alpha, tol) in [(1e-300, 1e-13), (1e-13, 1e-9)] {
            let (d, _) = negative_binomial_root(eta, eta.exp(), wq, alpha, y);
            assert!(
                (d - want).abs() <= tol * (1.0 + eta.abs()),
                "alpha {alpha} eta {eta} y {y} wq {wq}: {d} against the Poisson's {want}"
            );
        }
        let alpha = 1e14;
        let (want, _) = guard_root(eta, wq / alpha, 2.0, y.ln());
        let (d, _) = negative_binomial_root(eta, eta.exp(), wq, alpha, y);
        assert!(
            (d - want).abs() <= 1e-10 * (1.0 + eta.abs()),
            "eta {eta} y {y} wq {wq}: {d} against the Gamma's {want}"
        );
    }
}

const ALPHA: f64 = 0.5;

fn spec(nf: usize, half: f64, refit: u32) -> GlmCfg {
    GlmCfg {
        var_power: ALPHA,
        decay: if half.is_finite() {
            Decay::Halflife(half)
        } else {
            Decay::Lam(1.0)
        },
        standardize: Some(true),
        max_step: f64::INFINITY,
        ..cfg_of(GlmFamily::NegativeBinomial, nf, refit)
    }
}

/// Standard normal features at slopes `±0.4/√nf`, counts of variance `μ +
/// ½ μ²` at an intercept `level`; with `offset`, an offset in `[−1, 1]` ends
/// each row.
fn stream(nf: usize, level: f64, offset: bool, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0916;
    let b = 0.7 / (nf as f64).sqrt();
    (0..n)
        .map(|_| {
            let mut x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
            let sum: f64 = x
                .iter()
                .enumerate()
                .map(|(i, v)| if i % 2 == 0 { b * v } else { -b * v })
                .sum();
            let o = if offset { 2.0 * lcg(&mut s) - 1.0 } else { 0.0 };
            let rate = gamma_draw(&mut s, 1.0 / ALPHA, ALPHA * (level + sum + o).exp());
            let y = poisson_draw(&mut s, rate);
            if offset {
                x.push(o);
            }
            (x, y)
        })
        .collect()
}

/// **An upward row's `η` lands on its proximal root along the Fisher step,
/// a downward row takes the Fisher step to the bit, and the smaller of a
/// cap's scale and the root's holds.** `q = x̃'(λG + P)⁻¹x̃` before the row
/// is the oracle's LU's, and the root a bisection's. At 2 and 6 features, no
/// decay and a half-life of 50 rows, weights 1 and 2.5, with and without an
/// offset, on targets of 3, 30 and a million times the mean.
#[test]
fn an_upward_row_lands_on_its_proximal_root() {
    let (mut free, mut held_by_root) = (0, 0);
    for nf in [2usize, 6] {
        let k = nf + 1;
        for half in [f64::INFINITY, 50.0] {
            for offset in [false, true] {
                let c = GlmCfg {
                    offset,
                    ..spec(nf, half, 40)
                };
                let fam = c.family();
                let lam = c.decay.factor(1.0);
                let rows = stream(nf, 0.5, offset, 41, 3);
                let mut m = Glm::new(c).unwrap();
                for (x, y) in &rows[..40] {
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                }
                assert!(m.refit_status()[0].done);
                let row = &rows[40].0;
                let (x, o) = (&row[..nf], if offset { row[nf] } else { 0.0 });
                let xt: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
                for w in [1.0, 2.5] {
                    let g: Vec<f64> = m.gram[0].iter().map(|v| v * lam).collect();
                    // The row's penalty, and the fit re-solved at it.
                    let mut e = m.clone();
                    e.ensure_work();
                    e.gram[0].clone_from(&g);
                    e.decay_rows_share(0, lam);
                    e.learn_scales(0, x, lam, w, e.short_history(0, lam, w), None);
                    let pen = e.work.pen.clone();
                    e.rescale(0);
                    let before = e.beta[0].clone();
                    let eta = dot_aug(&before, x, true) + o;
                    let mu = eta.exp();
                    let q = oracle::quad_form(&full(&g, k, &pen), &xt);
                    for far in [0.01, 3.0, 30.0, 1e6] {
                        let y = far * mu;
                        let what = format!("nf {nf} half {half} offset {offset} w {w} y/mu {far}");
                        let wk = fam.working(eta, y).unwrap();
                        let mut gt = g.clone();
                        for i in 0..k {
                            for j in 0..=i {
                                gt[at(i, j)] += w * wk.w * xt[i] * xt[j];
                            }
                        }
                        let d = oracle::solve(&full(&gt, k, &pen), &xt);
                        let qp: f64 = xt.iter().zip(&d).map(|(a, b)| a * b).sum();
                        let fisher = w * wk.score * qp;
                        let mut off = m.clone();
                        off.work.unguarded = true;
                        off.step(row, &[Some(y)], 1.0, w);
                        let mut on = m.clone();
                        on.step(row, &[Some(y)], 1.0, w);
                        let fired = on.guarded_rows() - m.guarded_rows();
                        assert_eq!(fired, u64::from(far > 1.0), "{what}");
                        assert_eq!(on.gram, off.gram, "{what}: G takes the row alike");
                        if far < 1.0 {
                            assert_eq!(on.beta, off.beta, "{what}");
                            continue;
                        }
                        let u = bisect(eta, w * q, y, ALPHA);
                        assert!(u > eta && u < y.ln() && u - eta < fisher, "{what}");
                        for cap in [f64::INFINITY, 1.0, 0.25] {
                            let mut c = m.clone();
                            c.cfg.max_step = cap;
                            c.step(row, &[Some(y)], 1.0, w);
                            let delta = (u - eta).min(cap);
                            free += usize::from(fisher > cap && u - eta < cap);
                            held_by_root += usize::from(u - eta > cap);
                            for i in 0..k {
                                let want = before[i] + delta / qp * d[i];
                                assert!(
                                    (c.beta[0][i] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                                    "{what} cap {cap} coef {i}: {} against {want}",
                                    c.beta[0][i]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(free > 0 && held_by_root > 0, "{free} {held_by_root}");
}

/// **A block's step is held by the same root**, read at the last solve's
/// factor, which its own product rebuilds for the oracle: each row adds `κ s
/// x̃`, `κ` the root's move over the Fisher step's on an upward row and 1 on
/// a downward one. Weighted rows, an offset, 4 features, under decay.
#[test]
fn a_blocks_steps_are_held_by_the_root() {
    let nf = 4;
    let k = nf + 1;
    let c = GlmCfg {
        offset: true,
        solve_every: Some(1e9),
        ..spec(nf, 60.0, 60)
    };
    let fam = c.family();
    let lam = c.decay.factor(1.0);
    let rows = stream(nf, 0.5, true, 200, 5);
    let mut m = Glm::new(c).unwrap();
    m.work.no_share_solve = true;
    for (x, y) in &rows[..61] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let held = |m: &Glm| m.schedule.as_ref().unwrap().held[0].clone().unwrap();
    let (mut up, mut down) = (0, 0);
    for (i, (row, y)) in rows.iter().enumerate().skip(61) {
        let w = [0.5, 1.0, 3.0][i % 3];
        let y = if i % 10 == 0 { 40.0 * (y + 1.0) } else { *y };
        let was = held(&m);
        let mut a = vec![0.0; k * k];
        for r in 0..k {
            for s in 0..k {
                a[r * k + s] = (0..=r.min(s))
                    .map(|t| was.factor[at(r, t)] * was.factor[at(s, t)])
                    .sum();
            }
        }
        let xt: Vec<f64> = std::iter::once(1.0)
            .chain(row[..nf].iter().copied())
            .collect();
        let q = oracle::quad_form(&a, &xt);
        let eta = dot_aug(&m.beta[0], &row[..nf], true) + row[nf];
        let wk = fam.working(eta, y).unwrap();
        let (c, s) = (w * wk.w, w * wk.score);
        let kappa = if y > wk.mu {
            up += 1;
            (bisect(eta, w * q, y, ALPHA) - eta) / (s * q / (1.0 + c * q))
        } else {
            down += 1;
            1.0
        };
        m.step(row, &[Some(y)], 1.0, w);
        let now = held(&m);
        assert_eq!(was.factor, now.factor, "no solve");
        for (j, xt) in xt.iter().enumerate().take(k) {
            let want = lam * was.score[j] + kappa * s * xt;
            assert!(
                (now.score[j] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                "row {i} coef {j}: {} against {want}",
                now.score[j]
            );
        }
    }
    assert!(up > 30 && down > 30, "{up} {down}");
}

/// The served rows of six streams under the default refit, once it has run:
/// how many, the root mean square of their `η`'s error over the standard
/// error the gate states, and the largest error.
fn served(half: f64, level: f64, unguarded: bool) -> (usize, f64, f64) {
    let b = 0.7 / 3f64.sqrt();
    let (mut n, mut sum, mut worst) = (0usize, 0.0, 0.0_f64);
    for seed in 0..6 {
        let mut m = Glm::new(GlmCfg {
            adaptive_refit: true,
            emit_se_eta: true,
            max_se: 1.0,
            ..spec(3, half, 0)
        })
        .unwrap();
        m.work.unguarded = unguarded;
        for (x, y) in &stream(3, level, false, 1500, seed) {
            let run = m.refit_status()[0].done;
            let out = m.step(x, &[Some(*y)], 1.0, 1.0);
            let Some(crate::Extra::Glm { se_eta }) = &out.extra else {
                panic!("no se_eta")
            };
            if run && out.pred[0].is_finite() {
                let off = out.pred[0].ln() - (level + b * (x[0] - x[1] + x[2]));
                n += 1;
                sum += (off / se_eta[0]).powi(2);
                worst = worst.max(off.abs());
            }
        }
    }
    (n, (sum / n as f64).sqrt(), worst)
}

/// **At a short half-life a served row errs by what the gate states.** Under
/// the default refit, at half-lives of 3 and 5 rows and means of `e` and
/// `e^4`: the error over the stated one is 0.75 to 0.83 and no served `η` is
/// 3 off. The Fisher step's upward moves threw the fits of a few rows, on
/// which it read 1.04 to 5.8, with `η` up to 26 off. At 20 rows, where the
/// fits rest on enough of them, the two are alike (0.90 and 0.96).
#[test]
fn a_served_row_errs_as_stated_at_a_short_half_life() {
    for (half, level) in [(3.0, 1.0), (3.0, 4.0), (5.0, 1.0), (5.0, 4.0)] {
        let (n, z, worst) = served(half, level, false);
        let what = format!("half {half} level {level}: {n} served, {z}, {worst}");
        assert!(n > 6000 && z < 0.95 && worst < 3.0, "{what}");
        let (_, z, worst) = served(half, level, true);
        assert!(
            z > 1.0 && worst > 3.5,
            "the Fisher step: {what}: {z}, {worst}"
        );
    }
    let (n, z, _) = served(20.0, 4.0, false);
    assert!(n > 6000 && z < 1.05, "{n} served, {z}");
}
