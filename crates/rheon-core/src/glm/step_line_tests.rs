//! One row's step held line by line: the dispersion it seeds, the factor it
//! keeps, the curvature it re-reads and the reads at a queried row.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

/// A Gaussian-free family's dispersion starts from a batch fit's sums: the
/// deviance and the Pearson statistic, each over `W − u · edf` residual
/// degrees of freedom, `u` a row's weight (1 at unit weights).
#[test]
fn the_dispersion_starts_at_the_residual_degrees_of_freedom() {
    let cfg = GlmCfg {
        n_targets: 2,
        ..cfg_of(GlmFamily::Gamma, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    m.dispersion = vec![0.0; 2 * DISPERSION_SUMS];
    m.seed_dispersion(1, 3.0, 5.0, 10.0, 2.0, true);
    assert_eq!(m.dispersion, [0.0, 0.0, 0.0, 0.0, 3.0, 8.0, 5.0, 8.0]);
}

/// A row read before the level is known has no reading: the gate reads NaN,
/// the bare inflation stays infinite.
#[test]
fn a_waiting_level_has_no_reading_at_the_gate() {
    let m = Glm::new(cfg_of(GlmFamily::Poisson, 1, 0)).unwrap();
    assert!(m.waits(0));
    let mut out = Vec::new();
    assert!(m.error_inflation_gate_into(&[0.5], 1.0, &mut out, 2.0));
    assert!(out[0].is_nan(), "{out:?}");
    assert!(m.row_error_inflation_into(&[0.5], 1.0, &mut out));
    assert_eq!(out, [f64::INFINITY]);
}

/// The inflation is `√(1 + W s²)` with `W` the Fisher weight at the row's own
/// `η`, the offset in it: `s²` does not move with the offset, and the
/// Poisson's `W = μ = e^η`, so `I² − 1` grows by `e^o`.
#[test]
fn a_rows_offset_scales_its_fisher_weight() {
    let cfg = GlmCfg {
        offset: true,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    for (i, (x, y)) in stream_of(GlmFamily::Poisson, 2, 200, 7).iter().enumerate() {
        let offset = (i % 5) as f64 * 0.1 - 0.2;
        m.step(&[x[0], offset], &[Some(*y)], 1.0, 1.0);
    }
    let excess = |offset: f64| {
        let mut out = Vec::new();
        assert!(m.row_error_inflation_into(&[0.5, offset], 1.0, &mut out));
        out[0] * out[0] - 1.0
    };
    assert!(excess(0.0) > 1e-4, "{}", excess(0.0));
    for offset in [-1.0, 0.75] {
        let ratio = excess(offset) / excess(0.0);
        assert!(
            (ratio / f64::exp(offset) - 1.0).abs() < 1e-9,
            "{offset}: {ratio}"
        );
    }
}

/// A model with a workspace and no rows, for one step taken by hand.
fn bare(cfg: GlmCfg, x: &[f64]) -> Glm {
    let mut m = Glm::new(cfg).unwrap();
    m.ensure_work();
    m.work.x = x.to_vec();
    m.work.pen = vec![0.0; x.len()];
    m
}

/// A step of exactly the start's cap is not cut: only one past it leaves the
/// next row `not_identified`. `G = diag(3, 1)` and a row of `x̃ = (1, 0)` at
/// weight 1 make `G'₀₀ = 4`, so a score of 4 steps by exactly 1.
#[test]
fn a_step_of_exactly_the_waiting_cap_is_not_cut() {
    for (score, cut) in [(4.0, false), (4.5, true)] {
        let mut m = bare(cfg_of(GlmFamily::Gamma, 1, 100), &[1.0, 0.0]);
        m.gram[0] = vec![3.0, 0.0, 1.0];
        assert!(m.learn(0, 1.0, score, None, None, None));
        assert_eq!(
            m.beta[0],
            [score / 4.0, 0.0].map(|b: f64| b.min(WAITING_CAP))
        );
        assert_eq!(m.is_cut(0), cut, "{score}");
    }
}

/// A solve that fails moves nothing and keeps the row in `G`: the curvature
/// re-read for it is undone, leaving `G' = G + c x̃x̃'`. Two features that
/// hold the same numbers make `G` singular; `1 + s/G'₀₀ = 4` re-reads it by 4.
#[test]
fn a_failed_solve_leaves_the_curvature_as_it_was() {
    let mut m = bare(cfg_of(GlmFamily::Poisson, 2, 0), &[1.0, 0.0, 0.0]);
    m.gram[0] = vec![4.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    assert!(m.learn(0, 1.0, 15.0, None, None, Some(1.0)));
    assert_eq!(m.gram[0], [5.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    assert_eq!(m.beta[0], [0.0; 3]);
    assert_eq!(m.solve_failures, 1);
}

/// Under a link not defined at 0 there is no gate to read a kept factor, and
/// none is kept.
#[test]
fn a_link_not_defined_at_zero_keeps_no_factor() {
    let cfg = GlmCfg {
        link: GlmLink::Sqrt,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 100)
    };
    let mut m = bare(cfg, &[1.0, 0.5]);
    m.gram[0] = vec![3.0, 0.0, 1.0];
    assert!(m.learn(0, 1.0, 1.0, None, None, None));
    assert!(m.work.l_valid.is_empty());
}

fn gated() -> Glm {
    let cfg = GlmCfg {
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = bare(cfg, &[1.0, 0.5]);
    m.work.pen = vec![0.0, 1.0];
    m.x_square = vec![1.0];
    m.x_mean = vec![0.0];
    m.w_target[0] = 1.0;
    assert!(m.uses_se_gate());
    m
}

/// The factor a step leaves is read by the rows after it only where it is the
/// one a read would take of `G`: not where the step's solve was unheld and
/// `G₀₀` is below the floor a read holds the intercept under.
#[test]
fn a_factor_a_read_would_not_take_is_not_kept() {
    let mut m = gated();
    assert!(m.learn(0, 1e-300, 1e-300, None, None, None));
    assert!(m.gram[0][0] < RESCALE_MIN_G00);
    assert!(!m.work.l_valid[0]);
    let cached = m
        .row_quad_and_rho_mut(0)
        .map(|(q, s2)| (q.to_bits(), s2.to_bits()));
    let fresh = crate::scratch::lend(&GLM_BUFS, |b| {
        fill_aug(&[0.5], true, &mut b.x);
        m.row_quad_and_rho_in(0, b)
    });
    assert_eq!(cached, fresh.map(|(q, s2)| (q.to_bits(), s2.to_bits())));
}

/// Where the step held the intercept, its factor is the read's, whatever `G₀₀`:
/// the next read factors nothing.
#[test]
fn a_held_factor_serves_the_next_read() {
    let mut m = gated();
    assert!(m.learn(0, 0.0, 0.0, None, None, None));
    assert!(m.work.l_valid[0] && m.work.l_held[0]);
    let before = FACTORS_HELD.with(std::cell::Cell::get);
    assert!(m.row_quad_and_rho_mut(0).is_some());
    assert_eq!(FACTORS_HELD.with(std::cell::Cell::get), before);
}

/// A re-read scale past the doubles (the fit's `η` falls by 160 orders, the
/// weight it moves by 320) leaves the past curvature unread and the row
/// learned all the same. A fit of an intercept alone holding 20 rows at a mean
/// of `1e-100`, `G₀₀ = 20 μ²`, takes a row of `1e62`.
#[test]
fn a_scale_past_the_doubles_leaves_the_past_curvature() {
    let cfg = GlmCfg {
        link: GlmLink::Inverse,
        ridge: 1e-300,
        ..cfg_of(GlmFamily::Gamma, 1, 20)
    };
    let mut m = bare(cfg, &[1.0, 0.0]);
    m.work.pen = vec![0.0, 1e-300];
    let held = 20.0 * 1e-200;
    m.gram[0] = vec![held, 0.0, 0.0];
    m.beta[0] = vec![1e100, 0.0];
    assert!(m.prox_learn(0, 1.0, 1e62, 1e100, Some(1e-100), true, 0.0));
    assert!(m.beta[0][0] < 1e-50, "{:?}", m.beta[0]);
    // The row enters at the weight of the fit before, `μ² = 1e-200`.
    assert!((m.gram[0][0] / (held + 1e-200) - 1.0).abs() < 1e-12);
}

/// Under a link that is not the log, the past rows' curvature is re-read at
/// the fit each row moves to, by the power of `η` the Fisher weight is. A fit
/// of an intercept alone (the feature is 0) over rows of one weight is then
/// the maximum likelihood estimate on every row: the running mean. The
/// identity link's rows rise and the power links' fall, so that each row
/// enters at the weight of its own fit. Each starts from a batch
/// fit of the first 20 rows, which are constant.
#[test]
fn an_intercept_fit_under_a_re_read_is_the_running_mean() {
    for (family, link, power, refit) in [
        (GlmFamily::Poisson, GlmLink::Identity, 1.0, 20),
        (GlmFamily::Gamma, GlmLink::Identity, 2.0, 20),
        (GlmFamily::Tweedie, GlmLink::Identity, 3.0, 20),
        (GlmFamily::Gamma, GlmLink::Inverse, 2.0, 20),
        (GlmFamily::Tweedie, GlmLink::Power, 1.5, 20),
    ] {
        let cfg = GlmCfg {
            link,
            var_power: power,
            ridge: 1e-12,
            ..cfg_of(family, 1, refit)
        };
        let rising = link == GlmLink::Identity;
        let mut m = Glm::new(cfg).unwrap();
        let (mut sum, mut n) = (0.0, 0.0);
        for i in 0..150 {
            let step = f64::from((i as i32 - 20).max(0));
            let y = if rising {
                100.0 + step
            } else {
                100.0 - 0.5 * step
            };
            let pred = m.step(&[0.0], &[Some(y)], 1.0, 1.0).pred[0];
            if i > 20 {
                let mean: f64 = sum / n;
                assert!(
                    (pred / mean - 1.0).abs() < 1e-6,
                    "{family:?} {link:?} row {i}: {pred} against {mean}"
                );
            }
            sum += y;
            n += 1.0;
        }
    }
}

/// A re-read scale that underflows (the identity link's `η` rises from `1e-85`
/// to `1e25`, the ratio to the power 1.5 being 0 in a double) leaves the past
/// curvature unread too.
#[test]
fn a_scale_that_underflows_leaves_the_past_curvature() {
    let cfg = GlmCfg {
        link: GlmLink::Identity,
        var_power: 3.0,
        ridge: 1e-300,
        ..cfg_of(GlmFamily::Tweedie, 1, 20)
    };
    let mut m = bare(cfg, &[1.0, 0.0]);
    m.work.pen = vec![0.0, 1e-300];
    let (mu, rows) = (1e-85f64, 20.0);
    let held = rows * mu.powi(-3);
    m.gram[0] = vec![held, 0.0, 0.0];
    m.beta[0] = vec![mu, 0.0];
    assert!(m.prox_learn(0, 1.0, (rows + 1.0) * 1e25, mu, Some(mu), true, 0.0));
    assert!(m.beta[0][0] > 1e24, "{:?}", m.beta[0]);
    assert!(
        (m.gram[0][0] / held - 1.0).abs() < 1e-12,
        "{}",
        m.gram[0][0]
    );
}

/// A re-solve at a moved penalty that fails is counted and moves nothing: two
/// features that hold the same numbers make `G` singular.
#[test]
fn a_failed_resolve_at_a_moved_penalty_is_counted() {
    let mut m = bare(cfg_of(GlmFamily::Poisson, 2, 0), &[1.0, 0.0, 0.0]);
    m.gram[0] = vec![5.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    m.beta[0] = vec![0.0, 1.0, 1.0];
    m.work.pen_before = vec![0.0, 1.0, 1.0];
    assert!(!m.rescale(0));
    assert_eq!(m.solve_failures, 1);
    assert_eq!(m.beta[0], [0.0, 1.0, 1.0]);
}

/// The deletion of one row moves each buffered row's mean by a share of it,
/// read from the step `x̃'d` of its linear predictor: `step / (η (1 − η))` for
/// the binomial's identity link (a share of its variance), `2 step / η` under
/// the square root (`μ = η²`). With the factor the identity, `d` is `pull x̃ᵢ`.
#[test]
fn a_deletions_move_is_the_relative_move_of_the_mean() {
    for (family, link, b, want) in [
        (
            GlmFamily::Binomial,
            GlmLink::Identity,
            [0.5, 0.25],
            0.5 / 0.1875,
        ),
        (
            GlmFamily::Poisson,
            GlmLink::Sqrt,
            [2.0, 1.0],
            2.0 * 0.5 / 3.0,
        ),
    ] {
        let cfg = GlmCfg {
            link,
            ..cfg_of(family, 1, 20)
        };
        // Rows (x, y, w) at x = −1 and x = 1; the second is deleted.
        let rows = [-1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let mut d = Vec::new();
        let moved = deletion_move(&cfg, &b, &rows, &[1.0, 0.0, 1.0], &mut d, 1, 0.25);
        assert_eq!(d, [0.25, 0.25]);
        assert!((moved - want).abs() < 1e-15 * want, "{family:?}: {moved}");
    }
}

/// What a bank reads of a fit: a level still waiting is its own reason, the
/// Kish floor is off until set on, and from then each target reads the Kish
/// size of its rows, `(Σw)² / Σw²`, three for three rows of weight 2.
#[test]
fn a_fit_reports_its_wait_and_its_kish_size() {
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 1, 0)).unwrap();
    assert_eq!(m.own_reason(), crate::Reason::NotIdentified);
    let mut kish = vec![f64::NAN];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut kish));
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    for y in [1.0, 2.0, 3.0] {
        m.step(&[0.5], &[Some(y)], 1.0, 2.0);
    }
    assert!(m.target_kish_into(&mut kish));
    assert_eq!(kish, [3.0]);
}
