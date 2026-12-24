//! PLAN 584 (the glm ledger's ruling, item 1): the Poisson's and the
//! binomial's second-order term, `s' = w (y − μ) − ½ w μ''(η) v`, `v` the
//! fit's variance at the row (the module docs, *The second-order term*).
//! Each test holds one side of a condition and its other side; `v` and the
//! step are formed here by the oracle's LU, which shares no arithmetic
//! with the model's Cholesky and Sherman-Morrison.

use super::prox_tests::{full, lcg};
use super::tests::cfg_of;
use super::*;
use crate::oracle;

/// `x̃'A G A x̃`, `A = (G + P)⁻¹`, by the oracle's LU: the variance the
/// term reads, with no Sherman-Morrison.
fn sandwich(g: &[f64], pen: &[f64], xt: &[f64]) -> f64 {
    let k = xt.len();
    let a = oracle::solve(&full(g, k, pen), xt);
    let ga: Vec<f64> = (0..k)
        .map(|i| oracle::dot((0..k).map(|j| (g[at(i.max(j), i.min(j))], a[j]))))
        .collect();
    oracle::dot(a.iter().copied().zip(ga))
}

/// `a' = (G + c x̃x̃' + P)⁻¹x̃` and `q' = x̃'a'` by the oracle's LU: what
/// the step's solve hands [`row_variance`].
fn after(g: &[f64], pen: &[f64], xt: &[f64], c: f64) -> (Vec<f64>, f64) {
    let k = xt.len();
    let mut gt = g.to_vec();
    for i in 0..k {
        for m in 0..=i {
            gt[at(i, m)] += c * xt[i] * xt[m];
        }
    }
    let a = oracle::solve(&full(&gt, k, pen), xt);
    let q = oracle::dot(xt.iter().copied().zip(a.iter().copied()));
    (a, q)
}

/// **`v` is the penalized fit's sampling variance at the row.** A hand
/// case at 3 coefficients, `G` definite and well inside the bound, the
/// intercept unpenalized: [`row_variance`] from the solve after the row
/// (Sherman-Morrison) against `x̃'A G A x̃` formed by the LU with `G`
/// before it, to 1e-12 relative; `ρ` scales it; and `q` alone, which the
/// penalty's share inflates, is not it.
#[test]
fn the_variance_is_the_sandwich_at_the_row() {
    let g = [80.0, 12.0, 60.0, -8.0, 10.0, 50.0];
    let pen = [0.0, 0.7, 1.3];
    let xt = [1.0, 0.8, -1.1];
    let c = 2.5;
    let (a, qp) = after(&g, &pen, &xt, c);
    let want = sandwich(&g, &pen, &xt);
    let q = oracle::quad_form(&full(&g, 3, &pen), &xt);
    assert!(want < ADAPTIVE_H_CUT && q > want * 1.01, "{want} {q}");
    for rho in [1.0, 0.37] {
        let got = row_variance(qp, c, &a, &pen, pen[0], rho);
        assert!(
            (got - rho * want).abs() <= 1e-12 * want,
            "rho {rho}: {got} vs {}",
            rho * want
        );
    }
    // The intercept held where the solve fell back: its penalty is the
    // hold's, and the sandwich is at it.
    let held = [0.4, 0.7, 1.3];
    let (a, qp) = after(&g, &held, &xt, c);
    let got = row_variance(qp, c, &a, &held, 0.4, 1.0);
    let want = sandwich(&g, &held, &xt);
    assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
}

/// **The bound, from both sides.** One coefficient, `G = g`, no penalty:
/// `v = 1/g`. At `g = 16.5` it is `v` itself, under the bound; at `g =
/// 15.5` the bound, `1/16`. Where `1 − c q'` is 0 or below (the first
/// learned row, `q` infinite) `v` is the bound too, and so where the
/// spread is not a number.
#[test]
fn the_variance_is_held_to_its_bound() {
    let c = 3.0;
    for (g, want) in [(16.5, 1.0 / 16.5), (15.5, ADAPTIVE_H_CUT)] {
        let (a, qp) = after(&[g], &[0.0], &[1.0], c);
        let got = row_variance(qp, c, &a, &[0.0], 0.0, 1.0);
        assert!((got - want).abs() <= 1e-14, "g {g}: {got} vs {want}");
    }
    for qp in [1.0 / c, 0.5, f64::NAN] {
        assert_eq!(row_variance(qp, c, &[qp], &[0.0], 0.0, 1.0), ADAPTIVE_H_CUT);
    }
    // `1 − c q'` just above 0: `q` and `Σ P a²` both enormous, their
    // difference not a number where both are infinite.
    let qp = (1.0 - 1e-300) / c;
    assert_eq!(
        row_variance(qp, c, &[qp, 1e200], &[0.0, 1.0], 0.0, 1.0),
        ADAPTIVE_H_CUT
    );
    // A spread below 0 (a penalty larger than the solve's) is 0, not the
    // bound; the same row at its own penalty is `1/g`.
    let (a, qp) = after(&[1e6], &[0.0], &[1.0], c);
    assert!((row_variance(qp, c, &a, &[0.0], 0.0, 1.0) - 1e-6).abs() <= 1e-18);
    assert_eq!(row_variance(qp, c, &a, &[0.0], 1e7, 1.0), 0.0);
}

/// **Where the penalty, not the rows, holds a direction, `v` is near 0.**
/// A feature no row has shown (`G`'s entry 0, its slope held by `R`): `q`
/// is about `1/R`, large, while the fit's variance in that direction is 0,
/// and `v` is the intercept's alone.
#[test]
fn a_direction_the_penalty_holds_has_no_variance() {
    let g = [1000.0, 0.0, 0.0];
    let pen = [0.0, 1.0];
    let xt = [1.0, 1.0];
    let (a, qp) = after(&g, &pen, &xt, 0.5);
    let v = row_variance(qp, 0.5, &a, &pen, 0.0, 1.0);
    let q = oracle::quad_form(&full(&g, 2, &pen), &xt);
    assert!(q > 1.0, "{q}");
    assert!((v - 1e-3).abs() <= 1e-15, "{v}");
}

fn stream(family: GlmFamily, n: usize, seed: u64) -> Vec<([f64; 2], f64)> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let x = [2.0 * lcg(&mut s) - 1.0, 2.0 * lcg(&mut s) - 1.0];
            let eta = 0.3 + 0.4 * x[0] - 0.2 * x[1];
            let u = lcg(&mut s);
            let y = match family {
                GlmFamily::Binomial => f64::from(u < 1.0 / (1.0 + (-eta).exp())),
                // A Poisson draw by inversion.
                _ => {
                    let mu = eta.exp();
                    let (mut k, mut p) = (0.0, (-mu).exp());
                    let mut cdf = p;
                    while u > cdf && k < 50.0 {
                        k += 1.0;
                        p *= mu / k;
                        cdf += p;
                    }
                    k
                }
            };
            (x, y)
        })
        .collect()
}

/// **Each row's step is `s' a'`.** Poisson and binomial, no refit, no
/// cap, the exact step off, a half-life of 50 rows and weights 1 to 2:
/// on every row from the 20th, a clone replays it longhand -- `G` decayed,
/// the fit re-solved at the row's penalty, `v = min(ρ x̃'A G A x̃, 1/16)`
/// by the LU, `ρ = λ Σ λ^{2a} w² / Σ λ^a w` from sums kept here (the
/// decay's share `λ Σ λ^{2a} w / Σ λ^a w` at the weights over their own
/// size `Σ λ^{2a} w² / Σ λ^{2a} w`), `s' = w
/// (y − μ) − ½ w μ'' v` (`μ''` = `μ`, `μ (1 − μ)(1 − 2μ)`), and `β' + s'
/// a'` with `a'` by the LU, the Poisson's at the penalty over its
/// curvature's re-read `σ` -- and the model's coefficients are that to 1e-10
/// relative. With the term switched off they are not (its size is held
/// above 1e-8 on some row), which is the other side.
#[test]
fn each_rows_step_is_the_shifted_score_along_the_solve() {
    for family in [GlmFamily::Poisson, GlmFamily::Binomial] {
        let c = GlmCfg {
            decay: Decay::Halflife(50.0),
            max_step: f64::INFINITY,
            ..cfg_of(family, 2, 0)
        };
        let fam = c.family();
        let lam = c.decay.factor(1.0);
        let mut m = Glm::new(c.clone()).unwrap().unlevelled();
        m.work.unguarded = true;
        let (mut sw, mut sq) = (0.0, 0.0);
        let mut largest = 0.0_f64;
        for (i, (x, y)) in stream(family, 120, 7).iter().enumerate() {
            let w = 1.0 + (i % 3) as f64 * 0.5;
            if i >= 20 {
                let mut e = m.clone();
                e.ensure_work();
                e.learn_scales(0, x, lam, w, e.short_history(0, lam, w), None);
                let pen = e.work.pen.clone();
                let g: Vec<f64> = m.gram[0].iter().map(|v| v * lam).collect();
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
                let xt = [1.0, x[0], x[1]];
                let wk = fam.working(dot_aug(&before, x, true), *y).unwrap();
                // The Poisson's past curvature re-read at the step's fit:
                // the step at the penalty over `σ = 1 + a`, `a` the row's
                // score on the intercept over `G'₀₀` (the `curvature`
                // module); the binomial's is no power of its mean.
                let sigma = match family {
                    GlmFamily::Poisson => 1.0 + w * wk.score / (g[0] + w * wk.w),
                    _ => 1.0,
                };
                let pen: Vec<f64> = pen.iter().map(|p| p / sigma).collect();
                let rho = lam * sq / sw;
                let v = (rho * sandwich(&g, &pen, &xt)).min(ADAPTIVE_H_CUT);
                let mu2 = match family {
                    GlmFamily::Poisson => wk.mu,
                    _ => wk.mu * (1.0 - wk.mu) * (1.0 - 2.0 * wk.mu),
                };
                let s2 = w * wk.score - 0.5 * w * mu2 * v;
                let (a, _) = after(&g, &pen, &xt, w * wk.w);
                let mut off = m.clone();
                off.work.first_order = true;
                off.step(x, &[Some(*y)], 1.0, w);
                m.step(x, &[Some(*y)], 1.0, w);
                for t in 0..3 {
                    let want = before[t] + s2 * a[t];
                    assert!(
                        (m.beta[0][t] - want).abs() <= 1e-10 * (1.0 + want.abs()),
                        "{family:?} row {i} coef {t}: {} vs {want}",
                        m.beta[0][t]
                    );
                    largest = largest.max((off.beta[0][t] - m.beta[0][t]).abs());
                }
            } else {
                m.step(x, &[Some(*y)], 1.0, w);
            }
            sw = lam * sw + w;
            sq = lam * lam * sq + w * w;
        }
        assert!(largest > 1e-8, "{family:?}: the term moved nothing");
    }
}

/// **`ρ` is 1 to the bit without decay, and the variance's share under
/// it.** A Poisson stream with weights 0 to 2 and a null target every
/// fifth row: with no decay [`Glm::decay_share`] is exactly 1.0 before
/// every row; under a half-life of 30 rows it is `λ Σ λ^{2a} w / Σ λ^a w`
/// over the rows that carried the target, summed here, to 1e-13.
#[test]
fn rho_is_one_without_decay_and_the_variances_share_under_it() {
    for half in [f64::INFINITY, 30.0] {
        let c = GlmCfg {
            decay: if half.is_finite() {
                Decay::Halflife(half)
            } else {
                Decay::Lam(1.0)
            },
            ..cfg_of(GlmFamily::Poisson, 2, 0)
        };
        let lam = c.decay.factor(1.0);
        let mut m = Glm::new(c).unwrap();
        let (mut sw, mut sw2) = (0.0, 0.0);
        for (i, (x, y)) in stream(GlmFamily::Poisson, 200, 3).iter().enumerate() {
            let w = (i % 5) as f64 * 0.5;
            let carried = i % 5 != 3;
            let rho = m.decay_share(0, lam, w);
            if half.is_infinite() {
                assert_eq!(rho.to_bits(), 1.0_f64.to_bits(), "row {i}");
            } else if sw > 0.0 {
                let want = lam * sw2 / sw;
                assert!((rho - want).abs() <= 1e-13, "row {i}: {rho} vs {want}");
                assert!(rho < 1.0, "row {i}");
            } else {
                assert_eq!(rho, 1.0);
            }
            m.step(x, &[carried.then_some(*y)], 1.0, w);
            let add = if carried { w } else { 0.0 };
            sw = lam * sw + add;
            sw2 = lam * lam * sw2 + add;
        }
    }
}

/// **A row of weight 0 and a null target age `d` alike, and the term moves
/// nothing on them** (rule 9). From the same state under a half-life, a
/// row of weight 0 and a row of weight 1 with no target each leave `d` at
/// `λ² d`; the zero-weight row leaves every coefficient's bits, and the
/// null target leaves them as the model with the term off does (its
/// re-solve at the row's penalty is not the term's).
#[test]
fn rows_that_teach_nothing_age_d_and_take_no_term() {
    let c = GlmCfg {
        decay: Decay::Halflife(20.0),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let lam = c.decay.factor(1.0);
    let mut m = Glm::new(c).unwrap();
    let rows = stream(GlmFamily::Poisson, 60, 11);
    for (x, y) in &rows[..59] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let x = &rows[59].0;
    let d = m.w_target_d2[0];
    assert!(d > 0.0);
    let mut zero = m.clone();
    zero.step(x, &[Some(3.0)], 1.0, 0.0);
    assert_eq!(zero.w_target_d2[0].to_bits(), (lam * lam * d).to_bits());
    assert_eq!(zero.beta, m.beta);
    let mut null = m.clone();
    let mut null_off = m.clone();
    null_off.work.first_order = true;
    null.step(x, &[None], 1.0, 1.0);
    null_off.step(x, &[None], 1.0, 1.0);
    assert_eq!(null.w_target_d2[0].to_bits(), (lam * lam * d).to_bits());
    assert_eq!(null.beta, null_off.beta);
    // The other side: a row that teaches the target adds its weight.
    let mut taught = m.clone();
    taught.step(x, &[Some(3.0)], 1.0, 1.0);
    assert_eq!(taught.w_target_d2[0], lam * lam * d + 1.0);
}

/// **The first learned row takes the bound.** No refit, no level's wait,
/// no cap, the exact step off: before the first row `G` is 0 and the
/// intercept unpenalized, so `q` is infinite (`1 − c q'` rounds to 0 or
/// below), and the step is `s' a'` with `v = 1/16`: `a'` by the LU on `c
/// x̃x̃' + P`, to 1e-12.
#[test]
fn the_first_learned_row_takes_the_bound() {
    for family in [GlmFamily::Poisson, GlmFamily::Binomial] {
        let c = GlmCfg {
            max_step: f64::INFINITY,
            ..cfg_of(family, 2, 0)
        };
        let fam = c.family();
        let mut m = Glm::new(c).unwrap().unlevelled();
        m.work.unguarded = true;
        let x = [0.6, -0.9];
        let y = 1.0;
        m.step(&x, &[Some(y)], 1.0, 1.0);
        let wk = fam.working(0.0, y).unwrap();
        let pen = m.work.pen.clone();
        let (a, _) = after(&[0.0; 6], &pen, &[1.0, x[0], x[1]], wk.w);
        let mu2 = match family {
            GlmFamily::Poisson => wk.mu,
            _ => wk.mu * (1.0 - wk.mu) * (1.0 - 2.0 * wk.mu),
        };
        let s2 = wk.score - 0.5 * mu2 * ADAPTIVE_H_CUT;
        for (t, at_t) in a.iter().enumerate() {
            let want = s2 * at_t;
            assert!(
                (m.beta[0][t] - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "{family:?} coef {t}: {} vs {want}",
                m.beta[0][t]
            );
        }
    }
}

/// **With the term off the Poisson's and the binomial's rows are the
/// Fisher step of the code before it, to the bit.** Every prediction's and
/// the final state's bits over a Poisson and a binomial stream (default
/// adaptive refit, a half-life of 40 rows, weights 0 to 2), with the
/// switch on, digested and held to the digest the build before the term
/// (b6ebef9b4) gives for the same streams. The Gamma and the Tweedie take
/// no term: their own goldens and fixtures hold their bits.
///
/// The streams pass through the platform's `exp` (the links' inverses)
/// and `exp2` (the decay), whose last bits differ between Apple's library,
/// glibc and each Windows build's, so the digest is the platform's that
/// the build before the term ran on, macOS on arm64, and is held there.
/// What it holds, the switch restoring the old step's arithmetic, is the
/// same code on every platform; elsewhere the streams still run, every
/// number finite.
#[test]
fn the_term_off_is_the_fisher_step_to_the_bit() {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |b: f64| {
        h = (h ^ b.to_bits())
            .wrapping_mul(0x0100_0000_01b3)
            .rotate_left(7)
    };
    for family in [GlmFamily::Poisson, GlmFamily::Binomial] {
        let c = GlmCfg {
            adaptive_refit: true,
            decay: Decay::Halflife(40.0),
            ..cfg_of(family, 2, 0)
        };
        let mut m = Glm::new(c).unwrap().unlevelled();
        m.work.first_order = true;
        m.work.no_cut_gate = true;
        m.work.frozen_curvature = true;
        m.work.full_rescale = true;
        m.work.no_floor = true;
        for (i, (x, y)) in stream(family, 400, 5).iter().enumerate() {
            let w = (i % 5) as f64 * 0.5;
            let p = m.step(x, &[Some(*y)], 1.0, w).pred[0];
            assert!(p.is_finite() || i == 0, "{family:?} row {i}: {p}");
            eat(p);
        }
        for b in m.beta.iter().chain(&m.gram).flatten() {
            assert!(b.is_finite(), "{family:?}: {b}");
            eat(*b);
        }
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert_eq!(h, FIRST_ORDER_DIGEST);
    }
}

/// [`the_term_off_is_the_fisher_step_to_the_bit`]'s digest, from the build
/// before the term (b6ebef9b4), the same body without the switch; taken
/// again when the ridge became `R` pseudo-rows of the weights' own size
/// (PLAN 782), when that size became the rows' mean weight (PLAN 788), and
/// when the refit buffer's weights moved to one running decay factor (PLAN
/// 828, last-bit rounding only): the switch's Fisher step at that ridge,
/// the term's code otherwise as it was.
const FIRST_ORDER_DIGEST: u64 = 0x11b2_f783_4461_b6ff;
