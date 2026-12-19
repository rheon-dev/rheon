//! The offset and the exposure (the module docs, *The offset*; docs/PLAN.md
//! task 803). Each test holds one place the offset enters `η`: the refit
//! (its score equations, written longhand), the level's first pass (the
//! Fisher pass of the rows, written longhand and solved by the oracle's
//! LU), the level's sums under a constant offset (the model of `y e^(−c)`
//! at its weights, read `e^c` times), the prediction, an exposure as the
//! offset of its log, and a row whose exposure has no log.

use super::tests::cfg_of;
use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn poisson(s: &mut u64, mu: f64) -> f64 {
    // A normal approximation past 30 keeps Knuth's product off its floor.
    if mu > 30.0 {
        return (mu + mu.sqrt() * normal(s)).round().max(0.0);
    }
    let l = (-mu).exp();
    let (mut k, mut p) = (0.0, 1.0);
    loop {
        p *= lcg(s);
        if p <= l {
            return k;
        }
        k += 1.0;
    }
}

/// A Gamma amount of shape 2 and mean `mu` (a sum of two exponentials).
fn gamma2(s: &mut u64, mu: f64) -> f64 {
    -0.5 * mu * (lcg(s).ln() + lcg(s).ln())
}

/// Two standard normal features, an offset from `lo` to `hi`, and a target
/// of `family` of mean `e^(0.3 + 0.4 x₁ − 0.2 x₂ + o)` (log link) or
/// `1/(1 + 0.1 x₁ − 0.05 x₂ + o)` (inverse link).
fn rows(
    family: GlmFamily,
    link: GlmLink,
    n: usize,
    lo: f64,
    hi: f64,
    seed: u64,
) -> Vec<([f64; 2], f64, f64)> {
    let mut s = seed ^ 803;
    (0..n)
        .map(|_| {
            let x = [normal(&mut s), normal(&mut s)];
            let o = lo + (hi - lo) * lcg(&mut s);
            let mu = match link {
                GlmLink::Inverse => 1.0 / (1.0 + 0.1 * x[0] - 0.05 * x[1] + o),
                _ => (0.3 + 0.4 * x[0] - 0.2 * x[1] + o).exp(),
            };
            let y = match family {
                GlmFamily::Poisson => poisson(&mut s, mu),
                GlmFamily::Gamma => gamma2(&mut s, mu),
                // A Tweedie amount: exact zeros, and a Gamma amount past them.
                _ => {
                    if lcg(&mut s) < 0.7 {
                        gamma2(&mut s, mu) / 0.7
                    } else {
                        0.0
                    }
                }
            };
            (x, o, y)
        })
        .collect()
}

fn cfg(family: GlmFamily, link: GlmLink, refit_rows: u32) -> GlmCfg {
    GlmCfg {
        link,
        ridge: 1e-10,
        offset: true,
        ..cfg_of(family, 2, refit_rows)
    }
}

fn row(x: [f64; 2], o: f64) -> [f64; 3] {
    [x[0], x[1], o]
}

/// The variance power `p` of the families here: `V(μ) = μ^p`.
fn power(family: GlmFamily) -> f64 {
    match family {
        GlmFamily::Poisson => 1.0,
        GlmFamily::Gamma => 2.0,
        _ => 1.5,
    }
}

/// **A refit of every row solves the score equations with the offset.** At a
/// ridge of `1e-10` the refit's fit is the maximum likelihood: `Σ w (y − μ)
/// μ'(η)/V(μ) x̃ = 0`, `μ = g⁻¹(x̃'β + o)`, written longhand: `(y − μ) μ^(1−p)`
/// under the log link, `−(y − μ)` for the Gamma under the inverse link. Each
/// sum is held to `1e-8` of the sum of its terms' sizes, at no decay and
/// under one (a row's weight `λ^age`).
#[test]
fn a_refit_of_every_row_solves_the_score_equations_with_the_offset() {
    let cases = [
        (GlmFamily::Poisson, GlmLink::Log, -1.5, 1.5),
        (GlmFamily::Gamma, GlmLink::Log, -1.5, 1.5),
        (GlmFamily::Tweedie, GlmLink::Log, -1.5, 1.5),
        (GlmFamily::Gamma, GlmLink::Inverse, 0.0, 0.5),
    ];
    for (family, link, lo, hi) in cases {
        for lam in [1.0, 0.995] {
            let n = 800;
            let data = rows(family, link, n, lo, hi, 1);
            let mut m = Glm::new(GlmCfg {
                decay: Decay::Lam(lam),
                ..cfg(family, link, n as u32)
            })
            .unwrap();
            for (x, o, y) in &data {
                m.step(&row(*x, *o), &[Some(*y)], 1.0, 1.0);
            }
            assert!(m.refit[0].done, "{family:?} {link:?}: the refit ran");
            let b = &m.beta[0];
            let (mut score, mut size) = ([0.0; 3], [0.0; 3]);
            for (i, (x, o, y)) in data.iter().enumerate() {
                let v = lam.powi((n - 1 - i) as i32);
                let eta = b[0] + b[1] * x[0] + b[2] * x[1] + o;
                let term = match link {
                    GlmLink::Inverse => -(y - 1.0 / eta),
                    _ => {
                        let mu = eta.exp();
                        (y - mu) * mu.powf(1.0 - power(family))
                    }
                };
                for (j, xj) in [1.0, x[0], x[1]].into_iter().enumerate() {
                    score[j] += v * term * xj;
                    size[j] += (v * term * xj).abs();
                }
            }
            for j in 0..3 {
                assert!(
                    score[j].abs() <= 1e-8 * size[j],
                    "{family:?} {link:?} λ {lam}: score {j} {} of {}",
                    score[j],
                    size[j]
                );
            }
        }
    }
}

/// **The level's first pass is the rows' Fisher pass with their offsets.**
/// With no refit a log-link target waits for its level; once identified,
/// its fit is one Fisher-scoring pass of the rows so far from `β₀ = (ln ȳ,
/// 0, 0)`, `ȳ = Σ w e^((1−p) o) y / Σ w e^((2−p) o)` the intercept-only MLE
/// at the offsets, every row at its own mean `μᵢ = e^(oᵢ) ȳ`: `G = Σ w
/// μᵢ^(2−p) x̃x̃'`, `β = β₀ + G⁻¹ Σ w (y − μᵢ) μᵢ^(1−p) x̃`, solved by the
/// oracle's LU (the ridge of `1e-10` left out, within the tolerance).
#[test]
fn the_levels_first_pass_is_the_rows_fisher_pass_with_their_offsets() {
    for family in [GlmFamily::Poisson, GlmFamily::Gamma, GlmFamily::Tweedie] {
        let p = power(family);
        let data = rows(family, GlmLink::Log, 4000, -2.0, 2.0, 2);
        let mut m = Glm::new(GlmCfg {
            max_step: f64::INFINITY,
            ..cfg(family, GlmLink::Log, 0)
        })
        .unwrap();
        let mut seen = 0;
        for (x, o, y) in &data {
            m.step(&row(*x, *o), &[Some(*y)], 1.0, 1.0);
            seen += 1;
            if !m.waits(0) {
                break;
            }
        }
        assert!(!m.waits(0), "{family:?}: identified");
        assert!(seen > 1, "{family:?}: identified on its first row");
        let used = &data[..seen];
        let (num, den) = used.iter().fold((0.0, 0.0), |(a, b), (_, o, y)| {
            (a + ((1.0 - p) * o).exp() * y, b + ((2.0 - p) * o).exp())
        });
        let ybar = num / den;
        let mut g = vec![0.0; 9];
        let mut s = [0.0; 3];
        for (x, o, y) in used {
            let mu = o.exp() * ybar;
            let xt = [1.0, x[0], x[1]];
            for i in 0..3 {
                for j in 0..3 {
                    g[i * 3 + j] += mu.powf(2.0 - p) * xt[i] * xt[j];
                }
                s[i] += (y - mu) * mu.powf(1.0 - p) * xt[i];
            }
        }
        let d = oracle::solve(&g, &s);
        let want = [ybar.ln() + d[0], d[1], d[2]];
        for (j, (got, want)) in m.beta[0].iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-7 * (1.0 + want.abs()),
                "{family:?} at row {seen}: β {j} {got} against {want}"
            );
        }
    }
}

/// **A constant offset `c` is the model of `y e^(−c)` read `e^c` times.**
/// Under the log link a Tweedie row of mean `e^c μ` is a row of `y e^(−c)`
/// of mean `μ` at the weight `w e^((2−p) c)`, its dispersion `φ e^((p−2) c)`:
/// the level's spread and its bound move together, its degrees of freedom
/// are the rows' own, so the level is identified on the same row, and every
/// prediction after is `e^c` times the plain model's of `y e^(−c)` (the ridge
/// of `1e-10` moving them by no more than `1e-9`). Read with the rows' own
/// `Σ w` in place of `Σ w e^((2−p) c)`, the degrees of freedom would be
/// `e^(c/2)` times too many at `c = 3`, and the level identified early.
#[test]
fn a_constant_offset_is_the_model_of_the_scaled_target() {
    let c = 3.0;
    for family in [GlmFamily::Gamma, GlmFamily::Tweedie] {
        let data = rows(family, GlmLink::Log, 1500, c, c, 3);
        let base = GlmCfg {
            max_step: f64::INFINITY,
            ..cfg(family, GlmLink::Log, 0)
        };
        let mut with = Glm::new(base.clone()).unwrap();
        let mut plain = Glm::new(GlmCfg {
            offset: false,
            ..base
        })
        .unwrap();
        let mut first = [None, None];
        for (i, (x, o, y)) in data.iter().enumerate() {
            let a = with.step(&row(*x, *o), &[Some(*y)], 1.0, 1.0).pred[0];
            let b = plain.step(x, &[Some(y * (-c).exp())], 1.0, 1.0).pred[0];
            assert_eq!(a.is_nan(), b.is_nan(), "{family:?} row {i}");
            if a.is_finite() {
                first[0].get_or_insert(i);
                let want = b * c.exp();
                assert!(
                    (a - want).abs() <= 1e-9 * want.abs(),
                    "{family:?} row {i}: {a} against {want}"
                );
            }
            if !with.waits(0) {
                first[1].get_or_insert(i);
            }
        }
        assert!(first[0].is_some(), "{family:?}: a prediction");
        assert!(first[1] > Some(1), "{family:?}: the level waited");
    }
}

/// **The prediction holds the row's own offset**, at the fit before the
/// row: `e^(x̃'β + o)` under the log link, and from `predict` the same.
#[test]
fn the_prediction_holds_the_rows_own_offset() {
    let data = rows(GlmFamily::Poisson, GlmLink::Log, 600, -1.0, 1.0, 4);
    let mut m = Glm::new(cfg(GlmFamily::Poisson, GlmLink::Log, 100)).unwrap();
    for (x, o, y) in &data {
        let b = m.beta[0].clone();
        let pred = m.step(&row(*x, *o), &[Some(*y)], 1.0, 1.0).pred[0];
        if pred.is_finite() {
            let want = (b[0] + b[1] * x[0] + b[2] * x[1] + o).exp();
            assert!((pred - want).abs() <= 1e-12 * want, "{pred} against {want}");
        }
    }
    let b = m.beta[0].clone();
    for o in [-2.0, 0.0, 2.5] {
        let got = m.predict(&[0.3, -0.7, o], 1.0).pred[0];
        let want = (b[0] + 0.3 * b[1] - 0.7 * b[2] + o).exp();
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "offset {o}: {got} against {want}"
        );
    }
}

/// **An exposure is the offset of its log**: the same model to the bit, the
/// log taken by the same function in each, and with an offset beside it
/// the two add.
#[test]
fn an_exposure_is_the_offset_of_its_log() {
    let data = rows(GlmFamily::Tweedie, GlmLink::Log, 700, -1.0, 1.0, 5);
    let base = cfg(GlmFamily::Tweedie, GlmLink::Log, 60);
    let mut by_offset = Glm::new(base.clone()).unwrap();
    let mut by_exposure = Glm::new(GlmCfg {
        offset: false,
        exposure: true,
        ..base.clone()
    })
    .unwrap();
    let mut both = Glm::new(GlmCfg {
        exposure: true,
        ..base
    })
    .unwrap();
    for (i, (x, o, y)) in data.iter().enumerate() {
        let u = (o * 1.5).exp();
        let a = by_offset.step(&row(*x, u.ln()), &[Some(*y)], 1.0, 1.0);
        let b = by_exposure.step(&row(*x, u), &[Some(*y)], 1.0, 1.0);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
        // An offset of `−ln u / 3` beside an exposure of `u^(4/3)`.
        let c = both.step(
            &[x[0], x[1], -u.ln() / 3.0, u.powf(4.0 / 3.0)],
            &[Some(*y)],
            1.0,
            1.0,
        );
        assert_eq!(a.pred[0].is_nan(), c.pred[0].is_nan(), "row {i}");
        if a.pred[0].is_finite() {
            assert!((a.pred[0] - c.pred[0]).abs() <= 1e-9 * a.pred[0], "row {i}");
        }
    }
    assert_eq!(by_offset.beta, by_exposure.beta);
}

/// **A row whose exposure has no log is a row the model cannot read**: it
/// reports nothing and is learned as a row with a feature that is not
/// usable is (at weight 0, every feature 0), so the rows after it are
/// those of a stream with that row's feature unusable. `predict` reads
/// nothing for it either.
#[test]
fn a_row_whose_exposure_has_no_log_is_a_row_the_model_cannot_read() {
    let data = rows(GlmFamily::Poisson, GlmLink::Log, 300, -1.0, 1.0, 6);
    let base = GlmCfg {
        offset: false,
        exposure: true,
        ..cfg(GlmFamily::Poisson, GlmLink::Log, 50)
    };
    for bad in [0.0, -1.0, f64::NAN] {
        let mut a = Glm::new(base.clone()).unwrap();
        let mut b = Glm::new(base.clone()).unwrap();
        for (i, (x, o, y)) in data.iter().enumerate() {
            let u = o.exp();
            let (sa, sb) = if i == 120 {
                (
                    a.step(&[x[0], x[1], bad], &[Some(*y)], 2.0, 1.0),
                    b.step(&[f64::NAN, x[1], u], &[Some(*y)], 2.0, 1.0),
                )
            } else {
                (
                    a.step(&[x[0], x[1], u], &[Some(*y)], 1.0, 1.0),
                    b.step(&[x[0], x[1], u], &[Some(*y)], 1.0, 1.0),
                )
            };
            assert_eq!(
                sa.pred[0].to_bits(),
                sb.pred[0].to_bits(),
                "exposure {bad} row {i}"
            );
            assert_eq!(
                sa.n_eff.to_bits(),
                sb.n_eff.to_bits(),
                "exposure {bad} row {i}"
            );
            if i == 120 {
                assert!(sa.pred[0].is_nan(), "exposure {bad}: a prediction");
            }
        }
        assert_eq!(a.beta, b.beta, "exposure {bad}");
        let read = a.predict(&[0.1, 0.2, bad], 1.0);
        assert!(
            read.pred[0].is_nan(),
            "exposure {bad}: predict read a value"
        );
        assert!(a.predict(&[0.1, 0.2, 1.0], 1.0).pred[0].is_finite());
    }
}

/// **A saved buffer holds the rows' exposures as given**, and a state whose
/// buffered exposure is not above 0, which no stream writes, is refused.
#[test]
fn a_saved_buffer_holds_the_exposures_as_given() {
    let base = GlmCfg {
        offset: true,
        exposure: true,
        ..cfg(GlmFamily::Poisson, GlmLink::Log, 500)
    };
    let mut m = Glm::new(base).unwrap();
    let data = rows(GlmFamily::Poisson, GlmLink::Log, 40, -1.0, 1.0, 7);
    for (x, o, y) in &data {
        m.step(&[x[0], x[1], 0.25, o.exp()], &[Some(*y)], 1.0, 1.0);
    }
    let width = m.cfg.buffer_width();
    assert_eq!(width, 6);
    let buf = &m.refit[0].rows;
    assert_eq!(buf.len(), 40 * width);
    for (r, (_, o, _)) in buf.chunks_exact(width).zip(&data) {
        assert_eq!(r[4], 0.25);
        assert_eq!(r[5].to_bits(), o.exp().to_bits());
    }
    let restored = Glm::restore(&m.state()).unwrap();
    assert_eq!(restored.refit[0].rows, m.refit[0].rows);
    let mut bad = m.clone();
    bad.refit[0].rows[width + 5] = 0.0;
    assert!(Glm::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.refit[0].rows[width + 3] = -1.0;
    assert!(Glm::restore(&bad.state()).is_err(), "a negative weight");
}

/// **A level's rows' own weight is kept only under an offset**, and a state
/// that says otherwise is refused.
#[test]
fn a_levels_own_weight_is_kept_only_under_an_offset() {
    let mut m = Glm::new(GlmCfg {
        max_step: f64::INFINITY,
        ..cfg(GlmFamily::Gamma, GlmLink::Log, 0)
    })
    .unwrap();
    m.step(&[0.1, 0.2, 0.5], &[Some(1.0)], 1.0, 2.0);
    m.step(&[0.1, 0.2, -0.5], &[Some(2.0)], 1.0, 3.0);
    assert!(m.waits(0));
    assert_eq!(m.level[0].as_ref().unwrap().raw, Some(5.0));
    assert!(Glm::restore(&m.state()).is_ok());
    let mut bad = m.clone();
    bad.level[0].as_mut().unwrap().raw = None;
    assert!(Glm::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.level[0].as_mut().unwrap().raw = Some(-1.0);
    assert!(Glm::restore(&bad.state()).is_err());
    let mut plain = Glm::new(GlmCfg {
        offset: false,
        max_step: f64::INFINITY,
        ..cfg(GlmFamily::Gamma, GlmLink::Log, 0)
    })
    .unwrap();
    plain.step(&[0.1, 0.2], &[Some(1.0)], 1.0, 2.0);
    assert_eq!(plain.level[0].as_ref().unwrap().raw, None);
    let mut bad = plain.clone();
    bad.level[0].as_mut().unwrap().raw = Some(2.0);
    assert!(Glm::restore(&bad.state()).is_err());
}

/// **Under the logit an offset waits for no level**: rows of different
/// offsets have no one mean, and the target starts at once, as one without
/// an intercept does; under the log link the level waits.
#[test]
fn under_the_logit_an_offset_waits_for_no_level() {
    let logit = Glm::new(GlmCfg {
        max_step: f64::INFINITY,
        ..cfg(GlmFamily::Binomial, GlmLink::Logit, 0)
    })
    .unwrap();
    assert!(!logit.level_waits());
    let plain = Glm::new(GlmCfg {
        offset: false,
        max_step: f64::INFINITY,
        ..cfg(GlmFamily::Binomial, GlmLink::Logit, 0)
    })
    .unwrap();
    assert!(plain.level_waits());
    let log = Glm::new(GlmCfg {
        max_step: f64::INFINITY,
        ..cfg(GlmFamily::Poisson, GlmLink::Log, 0)
    })
    .unwrap();
    assert!(log.level_waits());
}

/// **A buffered row's width counts its offset and exposure** in the
/// default adaptive refit's room: at a cap that holds `2k` rows of the
/// features alone and not of the wider rows, the default refit is off.
#[test]
fn the_adaptive_default_counts_a_rows_offset_and_exposure() {
    let (nf, k) = (3usize, 4u32);
    let fits =
        |extras: usize, cap: u64| crate::default_glm_adaptive_refit_with(nf, extras, 1, true, cap);
    let cap = (0..1 << 20)
        .map(|c| c as u64)
        .find(|&c| crate::adaptive_glm_refit_cap_rows(nf, 1, c) >= 2 * k)
        .unwrap();
    assert!(fits(0, cap));
    assert_eq!(
        fits(0, cap),
        crate::default_glm_adaptive_refit(nf, 1, true, cap)
    );
    assert!(!fits(2, cap));
}
