//! GLM-4, the target guard under the log link (the module docs, *The
//! target guard*): its root against the equation it solves; a guarded
//! step against the row's proximal problem, `q` and the step's direction
//! from the oracle's LU; the rows it does not fire on, the Fisher step's to
//! the bit; and the runaways it ends, with no refit and no cap and after
//! the default spec's refit.

use super::prox_tests::{full, gamma_draw, lcg, normal, poisson_draw, tweedie_draw};
use super::tests::cfg_of;
use super::*;
use crate::oracle;

/// The log-link families the guard serves, each with its variance power.
const LOG_FAMILIES: [(GlmFamily, f64); 7] = [
    (GlmFamily::Poisson, 1.0),
    (GlmFamily::Gamma, 2.0),
    (GlmFamily::Tweedie, 1.2),
    (GlmFamily::Tweedie, 1.5),
    (GlmFamily::Tweedie, 1.8),
    (GlmFamily::Tweedie, 2.5),
    (GlmFamily::Tweedie, 3.0),
];

fn log_cfg(family: GlmFamily, p: f64, refit: u32) -> GlmCfg {
    GlmCfg {
        var_power: if family == GlmFamily::Tweedie { p } else { 1.5 },
        ..cfg_of(family, 2, refit)
    }
}

/// `h(u) = u − η + wq e^((1−p)u)(e^u − y)`, the root's equation written
/// from its definition, `f'(u) = μ^(1−p)(μ − y)` at `μ = e^u`, its two
/// exponents summed (`y e^((1−p)u) (e^(u − ln y) − 1)`) so that the far
/// targets below stay in range.
fn h_of(u: f64, eta: f64, wq: f64, ln_y: f64, p: f64) -> f64 {
    u - eta + wq * (ln_y + (1.0 - p) * u).exp() * (u - ln_y).exp_m1()
}

/// The root of [`h_of`] in `[η, ln y]` by bisection to the doubles'
/// rounding: an algorithm the model does not run.
fn bisect(eta: f64, wq: f64, ln_y: f64, p: f64) -> f64 {
    let (mut lo, mut hi) = (eta, ln_y);
    loop {
        let mid = lo + 0.5 * (hi - lo);
        if !(mid > lo && mid < hi) {
            return mid;
        }
        if h_of(mid, eta, wq, ln_y, p) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
}

/// The most passes [`guard_root`] took over the draws below (2026-11-24,
/// macOS arm64; 4.4 on average). Newton's passes on `h` alone, from `ln
/// y`, took up to 56 with `ln y − η` to 30, and with it to 700 reached the
/// cap of 64 short of the root: a pass on a wrong slope fails here.
const MOST_ROOT_PASSES: u32 = 21;

/// **The guard's root solves its equation, in `(η, ln y]`, in a few
/// passes.** Over every power, `η` from −30 (the clip) to 5, `ln y − η`
/// from 1e-12 to 700 (a target near the doubles' largest) and `wq` from
/// 1e-12 to 1e12: `h(u)` is within the rounding of its own terms (each
/// `exp` good to its argument's size in ulps) of 0, `u` matches a
/// bisection to the doubles' rounding within that rounding over `h`'s
/// slope, at least 1, and no root takes more than [`MOST_ROOT_PASSES`]
/// passes. Where `wq` is not a positive, finite number the penalty has
/// vanished and the root is `ln y`.
#[test]
fn the_guards_root_solves_its_equation() {
    let mut s = 4u64;
    let eps = f64::EPSILON;
    let (mut most, mut total, mut roots) = (0, 0, 0);
    for (_, p) in LOG_FAMILIES {
        for _ in 0..2000 {
            let eta = -30.0 + 35.0 * lcg(&mut s);
            let gap = if lcg(&mut s) < 0.1 {
                1e-12
            } else {
                700f64.powf(lcg(&mut s))
            };
            let wq = 10f64.powf(-12.0 + 24.0 * lcg(&mut s));
            let ln_y = (eta + gap).exp().ln();
            if !(ln_y > eta && ln_y.is_finite()) {
                continue;
            }
            let (d, passes) = guard_root(eta, wq, p, ln_y);
            let u = eta + d;
            (most, total, roots) = (most.max(passes), total + passes, roots + 1);
            let what = format!("p {p} eta {eta} ln y {ln_y} wq {wq}: u {u}");
            assert!(d >= 0.0 && d <= ln_y - eta, "{what}");
            let e = (ln_y + (1.0 - p) * u).exp();
            let terms = u.abs() + eta.abs() + wq * e * (2.0 + (u - ln_y).exp());
            let tol = 16.0 * eps * terms * (2.0 + ln_y.abs() + u.abs() * p.max(1.0));
            let h = h_of(u, eta, wq, ln_y, p);
            assert!(h.abs() <= tol, "{what}: h(u) {h}, tol {tol}");
            let b = bisect(eta, wq, ln_y, p);
            assert!(
                (u - b).abs() <= 2.0 * tol + 4.0 * eps * u.abs(),
                "{what} vs {b}"
            );
        }
        // The far ends: a target at the doubles' largest, a mean at the
        // clip, and no penalty left.
        for (eta, y) in [(-30.0, 1e300), (5.0, 1e300), (-30.0, 1e-12)] {
            let ln_y: f64 = f64::ln(y);
            for wq in [1e-300, 1.0, 1e300] {
                let (d, _) = guard_root(eta, wq, p, ln_y);
                let u = eta + d;
                assert!(
                    d >= 0.0 && d <= ln_y - eta,
                    "p {p} eta {eta} y {y} wq {wq}: u {u}"
                );
            }
        }
        for wq in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(guard_root(0.0, wq, p, 10f64.ln()), (10f64.ln(), 0), "{wq}");
        }
    }
    assert!(
        most <= MOST_ROOT_PASSES,
        "{most} passes, {} on average",
        f64::from(total) / f64::from(roots)
    );
}

/// C's design (Rheon C's oracle test): an intercept and two standard
/// normal features, `μ = e^(0.5 + 0.3 x1 − 0.2 x2)`; Poisson counts, Gamma
/// amounts of shape 1/2 (dispersion 2), Tweedie amounts at dispersion 2;
/// 300 rows. With `outlier`, row 250's target (at least 1) is 1000 times
/// its draw.
fn c_stream(family: GlmFamily, p: f64, seed: u64, outlier: bool) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x6c4d_0004 ^ (p * 10.0) as u64;
    let mut rows: Vec<(Vec<f64>, f64)> = (0..300)
        .map(|_| {
            let x = vec![normal(&mut s), normal(&mut s)];
            let mu = (0.5 + 0.3 * x[0] - 0.2 * x[1]).exp();
            let y = match family {
                GlmFamily::Poisson => poisson_draw(&mut s, mu),
                GlmFamily::Gamma => gamma_draw(&mut s, 0.5, 2.0 * mu),
                _ => tweedie_draw(&mut s, mu, p),
            };
            (x, y)
        })
        .collect();
    if outlier {
        rows[250].1 = rows[250].1.max(1.0) * 1000.0;
    }
    rows
}

/// The full `x̃'`.
fn aug(x: &[f64]) -> Vec<f64> {
    std::iter::once(1.0).chain(x.iter().copied()).collect()
}

/// **A guarded step lands the row's `η` on its proximal root, along the
/// Fisher step.** After 40 rows of each family's stream, refit on the 40th, no
/// cap, a row whose target is a million times its mean: the Fisher step
/// carries `η` past `ln y` (the model with the guard off), and the guarded
/// model's `η` lands on the root of `h(u) = u − η + w q f'(u)` in `(η, ln
/// y]`, found by bisection, with `q = x̃'(λG + R I)⁻¹x̃` before the row from
/// the oracle's LU rather than by Sherman-Morrison; its move is the Fisher
/// step's direction, `(G_t + R I)⁻¹x̃` by the LU, scaled to that root.
/// The Poisson's target is `y − ½ μ v`, its second-order term, `v` formed
/// as `x̃'A G A x̃` by the LU and `ρ` from the model's sums.
/// Under no decay and a half-life of 50 rows, weights 1 and 2.5. Bounds:
/// `q` from the Cholesky and Sherman-Morrison against the LU's, a relative
/// 1e-12 at these conditions, moves the root by less than that over the
/// root's slope in `q`; held at 1e-9 relative.
#[test]
fn a_guarded_step_lands_eta_on_the_rows_proximal_root() {
    for (family, p) in LOG_FAMILIES {
        for half in [f64::INFINITY, 50.0] {
            for w in [1.0, 2.5] {
                let c = GlmCfg {
                    decay: if half.is_finite() {
                        Decay::Halflife(half)
                    } else {
                        Decay::Lam(1.0)
                    },
                    ..log_cfg(family, p, 40)
                };
                let fam = c.family();
                let lam = c.decay.factor(1.0);
                let rows = c_stream(family, p, 3, false);
                let mut m = Glm::new(c.clone()).unwrap();
                // The row's `G` as the oracle builds it, unscaled.
                m.work.frozen_curvature = true;
                for (x, y) in &rows[..40] {
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                }
                let x = rows[40].0.clone();
                let xt = aug(&x);
                let (_, mu) = fam.mean(dot_aug(&m.beta[0], &x, true)).unwrap();
                let y = 1e6 * mu;
                let what = format!("{family:?} {p} half {half} w {w}");
                let g: Vec<f64> = m.gram[0].iter().map(|v| v * lam).collect();
                // The penalty at the row: its features' spreads with it;
                // the row is scored at the fit re-solved at it.
                let mut e = m.clone();
                e.ensure_work();
                e.learn_scales(0, &x, lam, w, None);
                let pen = e.work.pen.clone();
                // The ridge the row leaves, `R` at the weights' own size.
                let r = e.ridge_row(0);
                let hold = r * r / (r + g[0]);
                let held = |p: &[f64]| -> Vec<f64> {
                    let mut p = p.to_vec();
                    p[0] += hold;
                    p
                };
                let share = m.rows_share_of(0) * lam;
                let s_vec: Vec<f64> = pen
                    .iter()
                    .zip(&e.work.pen_before)
                    .zip(&m.beta[0])
                    .map(|((p, q), b)| (p - q) * b * share)
                    .collect();
                let d_res = oracle::solve(&full(&g, 3, &held(&pen)), &s_vec);
                let before: Vec<f64> = m.beta[0].iter().zip(&d_res).map(|(b, d)| b - d).collect();
                let eta = dot_aug(&before, &x, true);
                let q = oracle::quad_form(&full(&g, 3, &pen), &xt);
                let wk = fam.working(eta, y).unwrap();
                // The Poisson's row is scored at `y − ½ μ v`, `v` the fit's
                // variance at the row, `x̃'A G A x̃` with `A = (λG + P)⁻¹`
                // by the LU (the module docs, *The second-order term*).
                let y_eff = if family == GlmFamily::Poisson {
                    let a = oracle::solve(&full(&g, 3, &pen), &xt);
                    let ga: Vec<f64> = (0..3)
                        .map(|i| (0..3).map(|j| g[at(i.max(j), i.min(j))] * a[j]).sum())
                        .collect();
                    let rho = lam * m.w_target_d2[0] / m.w_target[0];
                    let v = (rho * oracle::dot(a.iter().copied().zip(ga))).min(ADAPTIVE_H_CUT);
                    y - 0.5 * wk.mu * v
                } else {
                    y
                };
                let u = bisect(eta, w * q, y_eff.ln(), p);
                let mut gt = g.clone();
                for i in 0..3 {
                    for j in 0..=i {
                        gt[at(i, j)] += w * wk.w * xt[i] * xt[j];
                    }
                }
                let d = oracle::solve(&full(&gt, 3, &pen), &xt);
                let qp: f64 = xt.iter().zip(&d).map(|(a, b)| a * b).sum();
                let mut off = m.clone();
                off.work.unguarded = true;
                off.step(&x, &[Some(y)], 1.0, w);
                assert!(
                    dot_aug(&off.beta[0], &x, true) > y.ln(),
                    "{what}: the Fisher step stops short of ln y"
                );
                let fired = m.guarded_rows();
                m.step(&x, &[Some(y)], 1.0, w);
                assert_eq!(m.guarded_rows(), fired + 1, "{what}");
                let got = dot_aug(&m.beta[0], &x, true);
                assert!(u > eta && u <= y_eff.ln(), "{what}");
                assert!(
                    (got - u).abs() <= 1e-9 * (1.0 + u.abs()),
                    "{what}: eta {got} against the root {u}"
                );
                for i in 0..3 {
                    let want = before[i] + (u - eta) / qp * d[i];
                    assert!(
                        (m.beta[0][i] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                        "{what}: coef {i} {} against {want}",
                        m.beta[0][i]
                    );
                }
                // `G` takes the row as the Fisher step does, at `η`.
                assert!(
                    m.gram[0]
                        .iter()
                        .zip(&off.gram[0])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{what}"
                );
            }
        }
    }
}

/// **Every row the guard does not fire on is the Fisher step's, to the
/// bit, and it fires only where it should.** The guarded model and the
/// same with the guard off run side by side over each log-link family's
/// stream, calm and with a target 1000 times its draw at row 250; no
/// refit, a refit of 40 rows run and given up; no cap and a cap of 1; no
/// decay and a half-life of 50 rows; weights 1, or 0 to 3. Until a row
/// fires, each row's prediction, coefficients and `G` are the same bits;
/// a row fires only on an upward step (`y > μ`) and never while the
/// start's cap holds the target (the refit waiting or given up); and both
/// sides are reached: streams on which it never fires (whole, to the
/// bit), streams on which it does, and upward rows on which it does not.
/// The logit link never fires.
#[test]
fn the_rows_the_guard_leaves_are_the_fisher_steps_to_the_bit() {
    let (mut calm, mut fired, mut upward_left) = (0, 0, 0);
    for (family, p) in LOG_FAMILIES {
        for (refit, give_up) in [(0, false), (40, false), (40, true)] {
            for cap in [f64::INFINITY, 1.0] {
                for half in [f64::INFINITY, 50.0] {
                    for (seed, outlier, weighted) in
                        [(0, false, false), (1, true, false), (2, true, true)]
                    {
                        let c = GlmCfg {
                            decay: if half.is_finite() {
                                Decay::Halflife(half)
                            } else {
                                Decay::Lam(1.0)
                            },
                            max_step: cap,
                            ..log_cfg(family, p, refit)
                        };
                        let fam = c.family();
                        let mut m = Glm::new(c).unwrap();
                        if give_up {
                            m.refit_give_up();
                        }
                        let mut e = m.clone();
                        e.work.unguarded = true;
                        let mut s = seed + 77;
                        let mut parted = false;
                        for (i, (x, y)) in c_stream(family, p, seed, outlier).iter().enumerate() {
                            let w = if weighted {
                                [0.0, 0.5, 1.0, 3.0][(4.0 * lcg(&mut s)) as usize]
                            } else {
                                1.0
                            };
                            let held = m.refit.first().is_some_and(|r| !r.done || r.over_budget);
                            let mu = fam.mean(dot_aug(&m.beta[0], x, true)).unwrap().1;
                            let before = m.guarded_rows();
                            let a = m.step(x, &[Some(*y)], 1.0, w).pred[0];
                            let b = e.step(x, &[Some(*y)], 1.0, w).pred[0];
                            if parted {
                                continue;
                            }
                            let what = format!(
                                "{family:?} {p} refit {refit} {give_up} cap {cap} half {half} \
                                 seed {seed} row {i}"
                            );
                            assert_eq!(a.to_bits(), b.to_bits(), "{what}");
                            if m.guarded_rows() > before {
                                assert!(!held, "{what}: fired under the start's cap");
                                assert!(*y > mu && w > 0.0, "{what}: fired downward");
                                parted = true;
                                continue;
                            }
                            if *y > mu && w > 0.0 && !held {
                                upward_left += 1;
                            }
                            let same = |u: &[f64], v: &[f64]| {
                                u.iter().zip(v).all(|(a, b)| a.to_bits() == b.to_bits())
                            };
                            assert!(same(&m.beta[0], &e.beta[0]), "{what}");
                            assert!(same(&m.gram[0], &e.gram[0]), "{what}");
                        }
                        if parted {
                            fired += 1;
                        } else {
                            calm += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        calm > 0 && fired > 0 && upward_left > 0,
        "{calm} {fired} {upward_left}"
    );
    // The logit link: a target's score is `y − μ`, at most 1 either way.
    let c = cfg_of(GlmFamily::Binomial, 2, 0);
    let mut m = Glm::new(c).unwrap();
    let mut s = 9u64;
    for _ in 0..300 {
        let x = [normal(&mut s), normal(&mut s)];
        let mu = 1.0 / (1.0 + (-(-6.0 + 2.0 * x[0])).exp());
        m.step(&x, &[Some(f64::from(lcg(&mut s) < mu))], 1.0, 1.0);
    }
    assert_eq!(m.guarded_rows(), 0);
}

/// Over `seeds` of each log-link family's stream ([`c_stream`]): the
/// seeds on which the Fisher step with the guard off passes `|coef|` 10
/// (or leaves the doubles) at any row, the same with it on, and the rows
/// it fired on. `default` runs the default spec (its refit of
/// [`default_glm_refit_rows`] rows, no cap after it) on the streams with
/// the outlier at row 250; otherwise no refit and no cap on the calm ones.
fn runaways(seeds: std::ops::Range<u64>, default: bool) -> Vec<(usize, usize, u64)> {
    LOG_FAMILIES
        .iter()
        .map(|&(family, p)| {
            let refit = if default {
                default_glm_refit_rows(2, 1)
            } else {
                0
            };
            let c = GlmCfg {
                max_step: default_glm_max_step(refit),
                ..log_cfg(family, p, refit)
            };
            let c = if default {
                c
            } else {
                GlmCfg {
                    max_step: f64::INFINITY,
                    ..c
                }
            };
            let (mut off, mut on, mut fires) = (0, 0, 0);
            for seed in seeds.clone() {
                let rows = c_stream(family, p, seed, default);
                for guarded in [false, true] {
                    // The exact step on its own: the recursion from every
                    // coefficient 0, without the level's wait.
                    let mut m = Glm::new(c.clone()).unwrap().unlevelled();
                    m.work.unguarded = !guarded;
                    let mut away = false;
                    for (x, y) in &rows {
                        m.step(x, &[Some(*y)], 1.0, 1.0);
                        // While the refit waits its rows are held to the
                        // start's cap, and the refit replaces what they
                        // leave: the guard has nothing to do there.
                        let acting = m.refit.first().is_none_or(|r| r.done);
                        away |= acting && !m.beta[0].iter().all(|b| b.abs() < 10.0);
                    }
                    if guarded {
                        on += usize::from(away);
                        fires += m.guarded_rows();
                    } else {
                        off += usize::from(away);
                    }
                }
            }
            (off, on, fires)
        })
        .collect()
}

/// The seeds, of those run, on which the Fisher step with the guard off
/// ran away, per family in [`LOG_FAMILIES`]' order (Poisson, Gamma,
/// Tweedie 1.2, 1.5, 1.8, 2.5, 3), measured 2026-12-01 (each slope's
/// penalty `R` times its feature's mean square, the intercept's none, the
/// fit re-solved at each row's penalty): with no refit and no cap, and
/// under the default spec with the outlier at row 250. A seed runs away only on a row the guard can act on, the refit no
/// longer waiting. Re-measured 2026-12-20 with the past rows' curvature
/// re-read at each step's fit before its solve (the `curvature` module),
/// which moves the unguarded recursion: over 100 seeds no refit 2, 14, 0,
/// 8, 14, 33, 53 became the figures below (the Tweedie at 1.2 and 1.5 run
/// away more often unguarded: a runaway's upward rows scale `G` up by
/// `(1 + a)^(2−p)`, so the next row's step sees less of the penalty), and
/// under the default spec 23, 34, 26, 29, 28, 42, 43; the guarded step runs
/// away on none, before and after.
const ESSENTIAL_SEEDS: std::ops::Range<u64> = 0..8;
const MEASURED_NO_REFIT_8: [usize; 7] = [0, 1, 1, 0, 0, 3, 5];
const MEASURED_DEFAULT_8: [usize; 7] = [4, 3, 3, 2, 3, 6, 3];
const MEASURED_NO_REFIT_100: [usize; 7] = [2, 14, 12, 14, 18, 33, 53];
const MEASURED_DEFAULT_100: [usize; 7] = [24, 34, 30, 31, 27, 46, 46];

fn hold_runaways(seeds: std::ops::Range<u64>, default: bool, measured: [usize; 7]) {
    let got = runaways(seeds, default);
    let off: Vec<usize> = got.iter().map(|g| g.0).collect();
    let on: Vec<usize> = got.iter().map(|g| g.1).collect();
    assert_eq!(off, measured, "the unguarded runaways moved");
    assert!(off.iter().sum::<usize>() > 0, "nothing to stop");
    assert_eq!(on, [0; 7], "the guarded step ran away");
    assert!(
        got.iter().all(|g| g.2 > 0),
        "a family the guard never fired on"
    );
}

/// **The guard ends the log link's runaways**, which the Fisher step's
/// upward steps cause (`y μ^(1−p)` grows without bound as `μ` falls):
/// with no refit and no cap, and under the default spec after its refit,
/// where the cap is off, on a stream with one target 1000 times its draw.
/// Over C's design ([`c_stream`]), a seed runs away where a coefficient
/// passes 10 at any row; the counts with the guard off are asserted as
/// measured, so the test cannot pass on streams with nothing to stop.
/// The essentials run 8 seeds a family; the extended form 100.
#[test]
fn the_guard_ends_the_log_links_runaways() {
    hold_runaways(ESSENTIAL_SEEDS, false, MEASURED_NO_REFIT_8);
    hold_runaways(ESSENTIAL_SEEDS, true, MEASURED_DEFAULT_8);
}

#[test]
#[ignore = "extended: 100 seeded streams a family, seven families, two specs"]
fn the_guard_ends_the_log_links_runaways_over_100_seeds() {
    hold_runaways(0..100, false, MEASURED_NO_REFIT_100);
    hold_runaways(0..100, true, MEASURED_DEFAULT_100);
}

const BINOMIAL_LINKS: [GlmLink; 3] = [GlmLink::Logit, GlmLink::Probit, GlmLink::CLogLog];

fn binomial_bisect(link: GlmLink, eta: f64, wq: f64, y: f64) -> f64 {
    let (lo, hi) = link.clip();
    let h = |u: f64| (u - eta) - wq * binomial_score(link, u, y);
    let s0 = binomial_score(link, eta, y);
    if s0 == 0.0 {
        return eta;
    }
    let (mut a, mut b) = if s0 > 0.0 {
        if eta >= hi || h(hi) <= 0.0 {
            return hi;
        }
        (eta, hi)
    } else {
        if eta <= lo || h(lo) >= 0.0 {
            return lo;
        }
        (lo, eta)
    };
    loop {
        let mid = a + 0.5 * (b - a);
        if !(mid > a && mid < b) {
            return mid;
        }
        if h(mid) > 0.0 {
            b = mid;
        } else {
            a = mid;
        }
    }
}

/// **The binomial proximal root solves `u − η − wq · score(u, y) = 0` inside
/// each link's clip `[lo, hi]` across logit, probit and cloglog.**
#[test]
fn the_binomial_prox_root_solves_its_equation() {
    let mut most = 0u32;
    let mut s = 0x872_u64;
    for link in BINOMIAL_LINKS {
        let (lo, hi) = link.clip();
        let etas = [lo, 0.5 * lo, 0.0, 0.5 * hi, hi];
        let ys = [0.0, 0.01, 0.5, 0.99, 1.0];
        let wqs = [1e-10, 1e-4, 1e-1, 1.0, 10.0, 1e3, 1e6, 1e12, 1e18, 1e300];
        for &eta in &etas {
            for &y in &ys {
                for &wq in &wqs {
                    let (u, passes) = binomial_prox_root(link, eta, wq, y);
                    most = most.max(passes);
                    let what = format!("{link:?} eta={eta} y={y} wq={wq}: u={u} passes={passes}");
                    assert!(u >= lo && u <= hi && u.is_finite(), "{what}");
                    let b = binomial_bisect(link, eta, wq, y);
                    let tol = 1e-11 * (1.0 + u.abs());
                    assert!((u - b).abs() <= tol, "{what} vs bisect {b}");
                    if u > lo && u < hi && wq <= 1e18 {
                        let sc = binomial_score(link, u, y);
                        let h = (u - eta) - wq * sc;
                        let hp = 1.0 + wq * binomial_obs_info(link, u, y);
                        let tol = 16.0
                            * f64::EPSILON
                            * (1.0 + u.abs() + eta.abs() + (wq * sc).abs() + hp * (1.0 + u.abs()));
                        assert!(h.abs() <= tol, "{what}: h={h} tol={tol}");
                    }
                }
                // Vanished prior penalty (`wq <= 0` or non-finite) returns the
                // link of `y` clamped to `[lo, hi]`.
                for wq in [0.0, -1.0, f64::INFINITY, f64::NAN] {
                    let (u, passes) = binomial_prox_root(link, eta, wq, y);
                    assert_eq!(passes, 0);
                    assert!(u >= lo && u <= hi && u.is_finite());
                    if y == 0.0 {
                        assert_eq!(u, lo);
                    } else if y == 1.0 {
                        assert_eq!(u, hi);
                    }
                }
            }
        }
        // Random interior combinations across the clip.
        for _ in 0..200 {
            let eta = lo + (hi - lo) * lcg(&mut s);
            let y = lcg(&mut s);
            let wq = 10f64.powf(-8.0 + 20.0 * lcg(&mut s));
            let (u, passes) = binomial_prox_root(link, eta, wq, y);
            most = most.max(passes);
            let b = binomial_bisect(link, eta, wq, y);
            assert!(
                (u - b).abs() <= 1e-11 * (1.0 + u.abs()),
                "{link:?} eta={eta} y={y} wq={wq}: {u} vs {b}"
            );
        }
    }
    assert!(
        most < PROX_PASSES,
        "binomial_prox_root hit pass cap: {most}"
    );
}

fn binomial_spec(link: GlmLink, half: f64) -> GlmCfg {
    GlmCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half),
        family: GlmFamily::Binomial,
        link,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: true,
        standardize: Some(true),
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: DEFAULT_GLM_DISPERSION_CONFIDENCE,
        max_se: DEFAULT_GLM_MAX_SE,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

fn binomial_stream(link: GlmLink, beta: [f64; 4], n: usize, seed: u64) -> Vec<([f64; 3], f64)> {
    let fam = Family::new("t", GlmFamily::Binomial, link, 1.5).unwrap();
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0872_u64;
    (0..n)
        .map(|_| {
            let x = [normal(&mut s), normal(&mut s), normal(&mut s)];
            let eta = beta[0] + beta[1] * x[0] + beta[2] * x[1] + beta[3] * x[2];
            let mu = fam.mean(eta).unwrap().1;
            (x, f64::from(lcg(&mut s) < mu))
        })
        .collect()
}

fn binomial_logloss(fam: &Family, eta: f64, y: f64) -> f64 {
    let mu = fam.mean(eta).unwrap().1;
    -(y * mu.ln() + (1.0 - y) * (1.0 - mu).ln())
}

/// **On informed stationary streams across logit, probit and cloglog (balanced
/// and rare probabilities), the binomial proximal guard fires on 0 rows and
/// leaves every prediction, coefficient and Gram matrix bit-exact.**
#[test]
fn binomial_guard_leaves_informed_streams_to_the_bit() {
    let mut total_rows = 0usize;
    for link in BINOMIAL_LINKS {
        let b0s: &[f64] = match link {
            GlmLink::Logit => &[-0.2, -2.0, -4.0],
            GlmLink::Probit => &[-0.2, -1.2, -2.2],
            GlmLink::CLogLog => &[-0.2, -2.0, -3.0],
            _ => unreachable!(),
        };
        for &b0 in b0s {
            for seed in 0..4u64 {
                let c = binomial_spec(link, 200.0);
                let rows = binomial_stream(link, [b0, 0.5, -0.3, 0.4], 1500, seed);
                let mut m = Glm::new(c.clone()).unwrap();
                let mut u = Glm::new(c).unwrap();
                u.work.unguarded = true;
                for (i, (x, y)) in rows.iter().enumerate() {
                    let pm = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                    let pu = u.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                    assert_eq!(
                        pm.to_bits(),
                        pu.to_bits(),
                        "{link:?} b0={b0} seed={seed} row={i}"
                    );
                    if i >= 1200 {
                        total_rows += 1;
                    }
                }
                assert_eq!(m.guarded_rows(), 0, "{link:?} b0={b0} seed={seed}");
                assert!(
                    m.beta[0]
                        .iter()
                        .zip(&u.beta[0])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert!(
                    m.gram[0]
                        .iter()
                        .zip(&u.gram[0])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }
    assert_eq!(total_rows, 3 * 3 * 4 * 300);
}

/// **When a binomial row's Fisher step exceeds `WAITING_CAP`, the guarded step
/// lands `η` on the clip-bounded proximal root along the Fisher direction,
/// keeps `G` bit-identical to the unguarded update, and respects `max_step`.**
#[test]
fn binomial_guard_step_matches_oracle_proximal_root() {
    for link in BINOMIAL_LINKS {
        for w in [1.0, 2.5] {
            let mut c = binomial_spec(link, 200.0);
            c.adaptive_refit = false;
            c.refit_rows = 400;
            let fam = c.family();
            let rows = binomial_stream(link, [2.0, 0.5, -0.3, 0.4], 1200, 7);
            let mut m = Glm::new(c.clone()).unwrap();
            for (x, y) in &rows {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert!(m.refit_status()[0].done);
            // A 7 half-life gap keeps `w_target > 1` (no restart) while
            // dropping `G` enough that a surprising `y = 0` row at `η ≈ 4`
            // has `|moved| > 1.0`.
            let d_clock = 1.0 + 7.0 * 200.0;
            let lam = c.decay.factor(d_clock);
            let x = [2.5, -1.5, 2.0];
            let xt = aug(&x);
            let y = 0.0;
            let k = 4;
            let mut g: Vec<f64> = m.gram[0].iter().map(|v| v * lam).collect();
            let mut e = m.clone();
            e.ensure_work();
            e.learn_scales(0, &x, lam, w, None);
            let pen = e.work.pen.clone();
            let share = m.rows_share_of(0) * lam;
            let s_vec: Vec<f64> = pen
                .iter()
                .zip(&e.work.pen_before)
                .zip(&m.beta[0])
                .map(|((p, q), b)| (p - q) * b * share)
                .collect();
            let d_res = oracle::solve(&full(&g, k, &pen), &s_vec);
            let before: Vec<f64> = m.beta[0].iter().zip(&d_res).map(|(b, d)| b - d).collect();
            let eta = dot_aug(&before, &x, true);
            let wk = fam.working(eta, y).unwrap();
            let q = oracle::quad_form(&full(&g, k, &pen), &xt);
            let u = binomial_bisect(link, wk.eta, w * q, y);
            for i in 0..k {
                for j in 0..=i {
                    g[at(i, j)] += w * wk.w * xt[i] * xt[j];
                }
            }
            let d = oracle::solve(&full(&g, k, &pen), &xt);
            let qp: f64 = xt.iter().zip(&d).map(|(a, b)| a * b).sum();
            let mut off = m.clone();
            off.work.unguarded = true;
            off.step(&x, &[Some(y)], d_clock, w);
            let unguarded_move = (dot_aug(&off.beta[0], &x, true) - eta).abs();
            assert!(
                unguarded_move > WAITING_CAP,
                "{link:?} w={w}: unguarded move {unguarded_move} <= {WAITING_CAP}"
            );
            let before_fires = m.guarded_rows();
            let mut capped = m.clone();
            capped.cfg.max_step = 0.5;
            m.step(&x, &[Some(y)], d_clock, w);
            assert_eq!(m.guarded_rows(), before_fires + 1, "{link:?} w={w}");
            let delta = u - wk.eta;
            let got_eta = dot_aug(&m.beta[0], &x, true);
            assert!(
                (got_eta - (eta + delta)).abs() <= 1e-9 * (1.0 + u.abs()),
                "{link:?} w={w}: eta {got_eta} vs {}",
                eta + delta
            );
            for i in 0..k {
                let want = before[i] + delta / qp * d[i];
                assert!(
                    (m.beta[0][i] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "{link:?} w={w} coef {i}: {} vs {want}",
                    m.beta[0][i]
                );
            }
            // `G` is bit-for-bit identical to the unguarded update.
            assert!(
                m.gram[0]
                    .iter()
                    .zip(&off.gram[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{link:?} w={w}: G differed"
            );
            // A tighter `max_step` still caps `|delta|`.
            capped.step(&x, &[Some(y)], d_clock, w);
            let cap_move = (dot_aug(&capped.beta[0], &x, true) - eta).abs();
            assert!(
                cap_move <= 0.5 + 1e-9,
                "{link:?} w={w}: max_step 0.5 breached: {cap_move}"
            );
        }
    }
}

/// **After 6 to 8 half-life gaps (below the restart threshold), the binomial
/// proximal guard cuts post-gap excess log-loss dramatically across logit,
/// probit and cloglog, and recovers cleanly under a post-gap regime shift.**
#[test]
fn binomial_guard_bounds_low_info_gap_excess_logloss() {
    let h = 200.0;
    for link in BINOMIAL_LINKS {
        let fam = Family::new("t", GlmFamily::Binomial, link, 1.5).unwrap();
        let (b_stat, b_shift) = match link {
            GlmLink::Logit => (3.0, -1.0),
            GlmLink::Probit => (2.0, -0.7),
            GlmLink::CLogLog => (1.2, -1.0),
            _ => unreachable!(),
        };
        for gap_hl in [6.0, 7.0, 8.0] {
            let mut sum_off = 0.0;
            let mut sum_on = 0.0;
            let mut fires = 0u64;
            let seeds = 15u64;
            for seed in 0..seeds {
                let mut c = binomial_spec(link, h);
                c.adaptive_refit = false;
                c.refit_rows = 1000;
                let bt = [b_stat, 0.5, -0.3, 0.4];
                let rows = binomial_stream(link, bt, 2060, 100 + seed);
                let mut m = Glm::new(c).unwrap();
                for (x, y) in &rows[..2000] {
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                }
                assert!(m.refit_status()[0].done);
                let mut off = m.clone();
                off.work.unguarded = true;
                // Surprising row `y = 0` at a confident `x` right after the gap.
                let x0 = [1.5, -1.0, 1.0];
                let d_clock = 1.0 + gap_hl * h;
                m.step(&x0, &[Some(0.0)], d_clock, 1.0);
                off.step(&x0, &[Some(0.0)], d_clock, 1.0);
                assert_eq!(m.restarts(), 0, "{link:?} gap={gap_hl}");
                fires += m.guarded_rows();
                let mut ex_on = 0.0;
                let mut ex_off = 0.0;
                for (x, y) in &rows[2001..2051] {
                    let e_true = bt[0] + bt[1] * x[0] + bt[2] * x[1] + bt[3] * x[2];
                    let ll_true = binomial_logloss(&fam, e_true, *y);
                    ex_on += binomial_logloss(&fam, dot_aug(&m.beta[0], x, true), *y) - ll_true;
                    ex_off += binomial_logloss(&fam, dot_aug(&off.beta[0], x, true), *y) - ll_true;
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                    off.step(x, &[Some(*y)], 1.0, 1.0);
                }
                sum_on += ex_on / 50.0;
                sum_off += ex_off / 50.0;
            }
            let mean_on = sum_on / seeds as f64;
            let mean_off = sum_off / seeds as f64;
            assert!(fires > 0, "{link:?} gap={gap_hl}: guard never fired");
            assert!(
                mean_on < mean_off && mean_on < 0.15,
                "{link:?} gap={gap_hl}: guarded {mean_on:+.4} vs unguarded {mean_off:+.4}"
            );
        }

        // Regime shift after 7 HL: intercept flips from `b_stat` to `b_shift`.
        let mut shift_on = 0.0;
        let mut shift_off = 0.0;
        for seed in 0..10u64 {
            let mut c = binomial_spec(link, h);
            c.adaptive_refit = false;
            c.refit_rows = 1000;
            let bt_old = [b_stat, 0.5, -0.3, 0.4];
            let bt_new = [b_shift, 0.5, -0.3, 0.4];
            let pre = binomial_stream(link, bt_old, 2000, 200 + seed);
            let post = binomial_stream(link, bt_new, 51, 300 + seed);
            let mut m = Glm::new(c).unwrap();
            for (x, y) in &pre {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            assert!(m.refit_status()[0].done);
            let mut off = m.clone();
            off.work.unguarded = true;
            m.step(&post[0].0, &[Some(post[0].1)], 1.0 + 7.0 * h, 1.0);
            off.step(&post[0].0, &[Some(post[0].1)], 1.0 + 7.0 * h, 1.0);
            let mut ex_on = 0.0;
            let mut ex_off = 0.0;
            for (x, y) in &post[1..51] {
                let e_true = bt_new[0] + bt_new[1] * x[0] + bt_new[2] * x[1] + bt_new[3] * x[2];
                let ll_true = binomial_logloss(&fam, e_true, *y);
                ex_on += binomial_logloss(&fam, dot_aug(&m.beta[0], x, true), *y) - ll_true;
                ex_off += binomial_logloss(&fam, dot_aug(&off.beta[0], x, true), *y) - ll_true;
                m.step(x, &[Some(*y)], 1.0, 1.0);
                off.step(x, &[Some(*y)], 1.0, 1.0);
            }
            shift_on += ex_on / 50.0;
            shift_off += ex_off / 50.0;
        }
        let mean_on = shift_on / 10.0;
        let mean_off = shift_off / 10.0;
        assert!(
            mean_on <= mean_off + 0.01 && mean_on < 0.25,
            "{link:?} shift 7HL: guarded {mean_on:+.4} vs unguarded {mean_off:+.4}"
        );
    }
}

/// **Concordant low-information binomial rows are never amplified past the
/// expected-Fisher step, `max_step` is never breached, and a Logit
/// second-order sign opposition never flips the step backwards.**
#[test]
fn binomial_guard_never_amplifies_concordant_rows_or_breaches_max_step() {
    // Part 1: Direct `RowGuard::scale` checks on concordant rows (both `y = 1`
    // with `μ ≥ 0.5` and `y = 0` with `μ ≤ 0.5`) across all three links where
    // `1 < |moved| <= max_step < |delta|`, plus the Logit `second_order`
    // opposite-sign case.
    let cap = 2.0;
    let concordant_cases: [(GlmLink, f64, f64, f64); 6] = [
        // (link, eta, y, q): `μ >= 0.5` for `y = 1`, `μ <= 0.5` for `y = 0`.
        (GlmLink::Logit, 0.1, 1.0, 100.0),
        (GlmLink::Logit, -0.1, 0.0, 100.0),
        (GlmLink::Probit, 0.05, 1.0, 200.0),
        (GlmLink::Probit, -0.05, 0.0, 200.0),
        (GlmLink::CLogLog, -0.25, 1.0, 200.0),
        (GlmLink::CLogLog, -0.5, 0.0, 200.0),
    ];
    for (link, eta, y, q) in concordant_cases {
        let fam = Family::new("t", GlmFamily::Binomial, link, 1.5).unwrap();
        let wk = fam.working(eta, y).unwrap();
        let c = wk.w;
        let qp = q / (1.0 + c * q);
        let moved = wk.score * qp;
        let (u, _) = binomial_prox_root(link, wk.eta, q, y);
        let delta = u - wk.eta;
        // Activation proof: Fisher step is in `(1, cap]` while the 1D proximal
        // root overshoots both `|moved|` and `cap`.
        assert!(
            moved.abs() > WAITING_CAP && moved.abs() <= cap && delta.abs() > cap,
            "{link:?} eta={eta} y={y}: moved={moved} delta={delta} cap={cap}"
        );
        let g = RowGuard::Binomial {
            link,
            eta: wk.eta,
            y,
            w: 1.0,
        };
        assert_eq!(
            g.scale(moved, false, 1.0, qp, c),
            None,
            "{link:?} eta={eta} y={y}: concordant step must not be amplified"
        );
        // Also when `max_step` itself caps the Fisher step (`capped = true`).
        let tight = 1.1;
        let cap_scale = tight / moved.abs();
        assert_eq!(
            g.scale(moved, true, cap_scale, qp, c),
            None,
            "{link:?} eta={eta} y={y}: capped concordant step must stay at cap"
        );
    }

    // Surprising tail row (`|delta| < |moved|`): guard fires when tighter than
    // `scale`, and defers (`None`) when `max_step` is tighter than `|delta|`.
    {
        let link = GlmLink::Logit;
        let (eta, y, q) = (3.5_f64, 0.0_f64, 5.0_f64);
        let fam = Family::new("t", GlmFamily::Binomial, link, 1.5).unwrap();
        let wk = fam.working(eta, y).unwrap();
        let qp = q / (1.0 + wk.w * q);
        let moved = wk.score * qp;
        let (u, _) = binomial_prox_root(link, wk.eta, q, y);
        let delta = u - wk.eta;
        assert!(moved.abs() > WAITING_CAP && delta.abs() < moved.abs() && delta * moved > 0.0);
        let g = RowGuard::Binomial {
            link,
            eta: wk.eta,
            y,
            w: 1.0,
        };
        // Guard tighter than cap (`|delta| < cap < |moved|`).
        let loose_cap = 0.5 * (delta.abs() + moved.abs());
        let got = g.scale(moved, true, loose_cap / moved.abs(), qp, wk.w);
        assert_eq!(got, Some(delta / moved));
        // Cap tighter than guard (`cap < |delta| < |moved|`).
        let tight_cap = 0.5 * delta.abs();
        assert_eq!(
            g.scale(moved, true, tight_cap / moved.abs(), qp, wk.w),
            None
        );
    }

    // Opposite-sign Logit `second_order` edge case: raw score `y - μ > 0`
    // (`delta > 0`) while bias-corrected `moved < -1.0`. Must return `Some(0.0)`
    // (no backward sign flip, and no overshoot).
    {
        let link = GlmLink::Logit;
        let eta = -1.0_f64;
        let mu = 1.0 / (1.0 + (-eta).exp());
        let y = mu + 0.001;
        let fam = Family::new("t", GlmFamily::Binomial, link, 1.5).unwrap();
        let wk = fam.working(eta, y).unwrap();
        let q = 200.0;
        let qp = q / (1.0 + wk.w * q);
        let moved = -1.5; // bias-corrected Fisher move opposing `y - mu > 0`
        let (u, _) = binomial_prox_root(link, wk.eta, q, y);
        assert!(u > wk.eta, "expected delta > 0 opposing moved < 0");
        let g = RowGuard::Binomial {
            link,
            eta: wk.eta,
            y,
            w: 1.0,
        };
        assert_eq!(
            g.scale(moved, false, 1.0, qp, wk.w),
            Some(0.0),
            "opposite-sign moved vs prox delta must clamp to 0, never flip sign"
        );
    }

    // Part 2: End-to-end `Glm::step` on concordant post-gap rows (`y = 1` with
    // `μ >= 0.5` and `y = 0` with `μ <= 0.5`) with `max_step = 2.0`:
    // `1 < |moved| <= max_step < |delta|` (`capped == false`), yet `|Δη| <= max_step`,
    // `guarded_rows()` does not increment, and coefficients match the unguarded
    // Fisher step to the bit.
    for link in BINOMIAL_LINKS {
        let (b0_pos, b0_neg) = match link {
            GlmLink::Logit => (0.25, -0.25),
            GlmLink::Probit => (0.10, -0.10),
            GlmLink::CLogLog => (-0.22, -0.50),
            _ => unreachable!(),
        };
        for (b0, y) in [(b0_pos, 1.0), (b0_neg, 0.0)] {
            let mut c = binomial_spec(link, 200.0);
            c.adaptive_refit = false;
            c.refit_rows = 400;
            c.ridge = 0.02;
            c.standardize = Some(false);
            c.max_step = cap;
            let fam = c.family();
            let rows = binomial_stream(link, [b0, 0.0, 0.0, 0.0], 1200, 17);
            let mut m = Glm::new(c).unwrap();
            for (x, yr) in &rows {
                m.step(x, &[Some(*yr)], 1.0, 1.0);
            }
            assert!(m.refit_status()[0].done);
            // Choose `x` orthogonal to the fitted slopes so `η = β_0` stays
            // concordant with `y` while `‖x‖² = 196` produces high leverage `q`.
            let (b1, b2) = (m.beta[0][1], m.beta[0][2]);
            let norm = (b1 * b1 + b2 * b2).sqrt();
            let x = if norm > 1e-12 {
                [-14.0 * b2 / norm, 14.0 * b1 / norm, 0.0]
            } else {
                [0.0, 0.0, 14.0]
            };
            let xt = aug(&x);
            let d_clock = 1.0 + 7.5 * 200.0;
            let lam = m.cfg.decay.factor(d_clock);
            let mut off = m.clone();
            off.work.unguarded = true;
            let eta_before = dot_aug(&m.beta[0], &x, true);
            let (eta_clip, mu_before) = fam.mean(eta_before).unwrap();
            assert!(
                (y == 1.0 && mu_before >= 0.5) || (y == 0.0 && mu_before <= 0.5),
                "{link:?} y={y}: pre-row not concordant: mu={mu_before} (eta={eta_before})"
            );
            // Activation proof: exact proximal root overshoots `max_step`.
            let g_dec: Vec<f64> = m.gram[0].iter().map(|v| v * lam).collect();
            let pen = vec![0.0, m.cfg.ridge, m.cfg.ridge, m.cfg.ridge];
            let q = oracle::quad_form(&full(&g_dec, 4, &pen), &xt);
            let (u, _) = binomial_prox_root(link, eta_clip, q, y);
            let prox_delta = (u - eta_clip).abs();
            assert!(
                prox_delta > cap,
                "{link:?} y={y}: prox delta {prox_delta} did not exceed cap {cap}"
            );
            let before_fires = m.guarded_rows();
            m.step(&x, &[Some(y)], d_clock, 1.0);
            off.step(&x, &[Some(y)], d_clock, 1.0);
            assert_eq!(m.restarts(), 0, "{link:?} y={y}: unexpected restart");
            let step_on = dot_aug(&m.beta[0], &x, true) - eta_before;
            let step_off = dot_aug(&off.beta[0], &x, true) - eta_before;
            assert!(
                step_off.abs() > WAITING_CAP && step_off.abs() <= cap,
                "{link:?} y={y}: Fisher step {step_off} not in (1, {cap}]"
            );
            assert!(
                step_on.abs() <= cap + 1e-9,
                "{link:?} y={y}: max_step={cap} breached: |step|={} (Fisher {step_off})",
                step_on.abs()
            );
            assert_eq!(
                m.guarded_rows(),
                before_fires,
                "{link:?} y={y}: concordant row falsely incremented guarded_rows"
            );
            assert!(
                m.beta[0]
                    .iter()
                    .zip(&off.beta[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{link:?} y={y}: concordant row departed from Fisher step: on={step_on} off={step_off}"
            );
        }
    }
}
