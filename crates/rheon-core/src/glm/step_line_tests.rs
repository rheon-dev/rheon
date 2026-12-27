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
            let step = f64::from((i - 20).max(0));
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

/// Counts of a rare event, a rate of about 0.05 a row on one feature: the
/// first event comes after some rows, and a later one is a step past
/// [`WAITING_CAP`].
fn rare_counts(n: usize) -> Vec<(Vec<f64>, f64)> {
    let mut data = stream_of(GlmFamily::Poisson, 2, n, 7);
    for (i, row) in data.iter_mut().enumerate() {
        row.1 = f64::from(u8::from(i % 20 == 12));
    }
    data
}

/// A row the fit withholds as `not_identified` has no reading at the noise
/// gate, which would otherwise name it `above_max_error_inflation`: while the
/// level waits, with rows already learned, and on the row after a cut step.
/// The bare inflation of a waiting level stays infinite.
#[test]
fn a_row_the_fit_withholds_has_no_reading_at_the_noise_gate() {
    let cfg = GlmCfg {
        decay: Decay::Halflife(15.0),
        max_se: f64::INFINITY,
        ..cfg_of(GlmFamily::Poisson, 1, 500)
    };
    let mut m = Glm::new(cfg).unwrap();
    let (mut gate, mut row) = (Vec::new(), Vec::new());
    let (mut waited, mut cut, mut read) = (0, 0, 0);
    for (i, (x, y)) in rare_counts(200).iter().enumerate() {
        assert!(m.error_inflation_gate_into(x, 1.0, &mut gate, 2.0));
        assert!(m.row_error_inflation_into(x, 1.0, &mut row));
        if m.waits(0) {
            assert!(gate[0].is_nan(), "row {i}, the level waits: {gate:?}");
            assert_eq!(row, [f64::INFINITY], "row {i}, the level waits");
            waited += usize::from(m.w_target[0] > 0.0);
        } else if m.is_cut(0) {
            assert!(gate[0].is_nan(), "row {i}, after a cut step: {gate:?}");
            assert!(row[0].is_finite(), "row {i}: {row:?}");
            cut += 1;
        } else {
            read += usize::from(gate[0].is_finite());
        }
        let out = m.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(
            gate[0].is_nan(),
            out.withheld == crate::Reason::NotIdentified,
            "row {i}: {gate:?}, {:?}",
            out.withheld
        );
    }
    assert!(waited > 3 && cut > 1 && read > 100, "{waited} {cut} {read}");
}

/// The average inflation of a target reads its own features' spreads, not
/// those of the target before it: a second target seen only on rows of small
/// features, which the ridge holds harder. It is the exact `√(1 + edf /
/// n_kish)` for each target, and a reloaded model gives the same number.
#[test]
fn each_targets_average_inflation_reads_its_own_spreads() {
    let mut m = Glm::new(GlmCfg {
        n_targets: 2,
        ridge: 5.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    for (i, (x, y)) in stream_of(GlmFamily::Poisson, 3, 240, 19).iter().enumerate() {
        let calm = i % 4 == 0;
        let x: Vec<f64> = x.iter().map(|v| if calm { 0.2 * v } else { *v }).collect();
        m.step(&x, &[Some(*y), calm.then_some(*y)], 1.0, 1.0);
    }
    assert!(!m.waits(0) && !m.waits(1));
    let x = [0.1, -0.1];
    m.step(&x, &[Some(1.0), Some(1.0)], 1.0, 1.0);
    let (mut live, mut loaded) = (Vec::new(), Vec::new());
    assert!(m.error_inflation_into(&mut live));
    for (j, got) in live.iter().enumerate() {
        let n_kish = m.w_target[j] * m.w_target[j] / m.w_target_d2[j];
        let want = (1.0 + super::se_gate_tests::oracle_edf(&m, j) / n_kish).sqrt();
        assert!(
            (got / want - 1.0).abs() < 1e-12,
            "target {j}: {got}, {want}"
        );
    }
    let back = Glm::restore(&m.state()).unwrap();
    assert!(back.error_inflation_into(&mut loaded));
    assert_eq!(live, loaded);
}

/// A row refused at the state's cap is still told why it has no prediction. A
/// Poisson fit whose cap holds twelve rows refuses the rest: those near the
/// twelve are predicted, with no reason, and those far out, where the fit's
/// error is past `max_se`, are null as `not_identified`.
#[test]
fn a_row_refused_at_the_cap_names_why_it_is_withheld() {
    let mut m = Glm::new(GlmCfg {
        refit_clock: Some(1e12),
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    })
    .unwrap();
    // Room for twelve rows of `n_features + 2` numbers, and the stamp.
    let stamp = std::mem::size_of::<Option<Stamp>>() as u64;
    m.cfg.max_state_bytes = Some(stamp + 12 * 24);
    let (mut served, mut withheld) = (0, 0);
    for (i, (x, y)) in stream_of(GlmFamily::Poisson, 2, 60, 11).iter().enumerate() {
        let x = [if i % 3 == 0 && i >= 12 {
            8.0 * x[0]
        } else {
            x[0]
        }];
        m.stamp_next(Stamp::Ns(i as i128 * 1_000_000_000));
        let out = m.step(&x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(m.state_over_cap().is_some(), i >= 12, "row {i}");
        if i < 12 {
            continue;
        }
        assert!(!m.level_waits(), "the level has its rows");
        if out.pred[0].is_nan() {
            assert_eq!(out.withheld, crate::Reason::NotIdentified, "row {i}");
            withheld += 1;
        } else {
            assert_eq!(out.withheld, crate::Reason::None, "row {i}");
            served += 1;
        }
    }
    assert!(served > 20 && withheld > 5, "{served} {withheld}");
}
