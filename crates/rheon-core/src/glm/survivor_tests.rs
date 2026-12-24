//! Tests for mutants of `glm/risk.rs`, `glm/refit.rs` and `glm/adaptive.rs`
//! that the module's other tests did not tell from the code.

use super::prox_tests::lcg;
use super::refit::{LOOKS, refit_fit_with};
use super::risk_tests::{Rule, spec, stream};
use super::tests::{cfg_of, stream_of};
use super::*;
use crate::oracle;

/// A spec writes `se_gate` only where it is not the default, log-odds, and
/// reads it back as written.
#[test]
fn only_the_probability_gate_is_written_in_a_spec() {
    let spec = |se_gate| GlmCfg {
        se_gate,
        ..cfg_of(GlmFamily::Binomial, 1, 0)
    };
    for gate in [GlmSeGate::LogOdds, GlmSeGate::Probability] {
        let bytes = rmp_serde::to_vec_named(&spec(gate)).unwrap();
        let key = b"se_gate";
        let written = bytes.windows(key.len()).any(|w| w == key);
        assert_eq!(written, gate == GlmSeGate::Probability, "{gate:?}");
        let back: GlmCfg = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.se_gate, gate);
    }
}

/// Under an offset the probability gate judges the row at the log-odds it is
/// served at, `x̃'β + o`: every row's serving is [`Rule`]'s with that `eta`.
#[test]
fn the_probability_gate_reads_the_log_odds_with_the_offset() {
    let mut m = Glm::new(GlmCfg {
        offset: true,
        adaptive_refit: false,
        max_step: 1.0,
        ..spec(GlmSeGate::Probability)
    })
    .unwrap();
    let mut rules = [Rule::default(), Rule::default()];
    let mut seed = 31;
    let (mut added, mut held) = (0, 0);
    for (i, (mut x, y)) in stream(400, 5).into_iter().enumerate() {
        let o = 6.0 * lcg(&mut seed) - 3.0;
        let read: Vec<(Option<f64>, f64)> = (0..2)
            .map(|j| {
                (
                    m.reading_at_ref(j, &x, o),
                    dot_aug(&m.beta[j], &x, true) + o,
                )
            })
            .collect();
        let floor: Vec<bool> = (0..2).map(|j| m.w_target[j] >= 3.0).collect();
        x.push(o);
        let out = m.step(&x, &y, 1.0, 1.0);
        let lam = Decay::Halflife(20.0).factor(1.0);
        for j in 0..2 {
            let (r, eta) = read[j];
            let s = r.map(f64::sqrt);
            let want = floor[j] && s.is_some_and(|s| rules[j].serves(eta, s, 1.0));
            assert_eq!(out.pred[j].is_finite(), want, "row {i}, target {j}");
            added += usize::from(want && s > Some(1.0));
            held += usize::from(!want && s > Some(1.0));
            let add = s.filter(|s| s.is_finite() && *s > 0.0);
            rules[j].learn(lam, add.map(|s| (1.0, eta, s)));
        }
    }
    assert!(added >= 20 && held >= 20, "{added} added, {held} held");
}

/// An infinite reading places the row nowhere, and no limit serves it: not
/// even one so large that the error it allows rounds to `ln 2`, the error of
/// that row's own expected divergence.
#[test]
fn an_infinite_reading_is_served_under_no_limit() {
    let mut m = Glm::new(GlmCfg {
        max_se: 1e17,
        ..spec(GlmSeGate::Probability)
    })
    .unwrap();
    m.risk_sums[..3].copy_from_slice(&[1.0, 0.0, 0.0]);
    let x = [0.0; 3];
    assert!(m.passes(0, &x, 0.0, 1.0));
    assert!(!m.passes(0, &x, 0.0, f64::INFINITY));
}

/// A Poisson log-link fit of two features whose refit buffer holds `rows`,
/// each `(x, y)` at weight 1, under the buffer's running `decay`.
fn pending(rows: &[([f64; 2], f64)], decay: f64) -> Glm {
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 2, 1000)).unwrap();
    for (x, y) in rows {
        m.refit[0].rows.extend_from_slice(&[x[0], x[1], *y, 1.0]);
    }
    m.refit[0].decay = decay;
    m
}

/// `bulk` rows at the origin and `rare` along each feature's axis, all of
/// target `y`. A rare row's leverage is near `1/rare`, a bulk row's near
/// `1/bulk`, and each feature's slope is pinned by its rare rows alone.
fn axes(bulk: usize, rare: usize, y: f64) -> Vec<([f64; 2], f64)> {
    let mut rows = vec![([0.0, 0.0], y); bulk];
    rows.extend(vec![([1.0, 0.0], y); rare]);
    rows.extend(vec![([0.0, 1.0], y); rare]);
    rows
}

/// The first fit is installed from the refit buffer only where the rows of
/// ordinary leverage, at most `2 k / n`, determine half the fit's effective
/// degrees of freedom: not where two of the three coefficients rest on rows
/// past it (4 rows of leverage 1/4 among 48), and so where they rest on rows
/// within it (16 of leverage 1/16 among 72). `G` is at the buffer's weights.
#[test]
fn a_first_fit_that_rests_on_rows_of_high_leverage_is_not_installed() {
    for decay in [1.0, 0.5] {
        let mut m = pending(&axes(40, 4, 100.0), decay);
        assert!(!m.try_install_start_irls(0), "decay {decay}");
        assert_eq!(m.beta[0], vec![0.0; 3]);

        let mut m = pending(&axes(40, 16, 100.0), decay);
        assert!(m.try_install_start_irls(0), "decay {decay}");
        assert!((m.beta[0][0] - 100.0_f64.ln()).abs() < 1e-9);
        let want = 72.0 * decay * 100.0;
        assert!(
            (m.gram[0][0] - want).abs() < 1e-9 * want,
            "{}",
            m.gram[0][0]
        );
    }
}

/// A buffered row whose fitted log-mean is at the link's clip is not read by
/// the first fit: at a target of `e^30` it is left to the refit, one of
/// `e^29` is installed.
#[test]
fn a_first_fit_at_the_links_clip_is_not_installed() {
    let mut m = pending(&axes(40, 16, 30.0_f64.exp()), 1.0);
    assert!(!m.try_install_start_irls(0));
    assert_eq!(m.beta[0], vec![0.0; 3]);
    let mut m = pending(&axes(40, 16, 29.0_f64.exp()), 1.0);
    assert!(m.try_install_start_irls(0));
}

/// While a target's level waits, a row whose sums would not stay finite
/// teaches it nothing: here the sum of the squared targets alone (an offset
/// of -600), or of the squared weights alone (an offset of 600 under a weight
/// of 1e40), passes the largest double.
#[test]
fn a_row_whose_level_sums_would_not_stay_finite_teaches_the_level_nothing() {
    for (o, y, w) in [(-600.0, 1e40, 1.0), (600.0, 1.0, 1e40)] {
        let mut m = Glm::new(GlmCfg {
            offset: true,
            ..cfg_of(GlmFamily::Poisson, 1, 0)
        })
        .unwrap();
        m.step(&[0.5, 0.0], &[Some(1.0)], 1.0, 1.0);
        let (gram, level) = (m.gram[0].clone(), m.level[0].clone());
        assert!(level.is_some(), "the level waits");
        m.step(&[0.5, o], &[Some(y)], 1.0, w);
        assert_eq!(m.gram[0], gram, "offset {o}");
        assert_eq!(m.level[0], level, "offset {o}");
        // The same row without the excess is taken.
        m.step(&[0.5, 0.0], &[Some(1.0)], 1.0, 1.0);
        assert_ne!(m.gram[0], gram);
    }
}

/// Up to `2 k` rows there is no bulk to ask: a first fit of six rows and
/// three coefficients is installed however its leverage lies, one of seven is
/// not where the rows of ordinary leverage pin only the intercept.
#[test]
fn a_first_fit_of_two_rows_a_coefficient_is_installed_whatever_its_leverage() {
    assert!(pending(&axes(4, 1, 100.0), 1.0).try_install_start_irls(0));
    assert!(!pending(&axes(5, 1, 100.0), 1.0).try_install_start_irls(0));
}

/// Where a level identifies with no refit pending, the fit starts from one
/// Fisher pass of the rows at their mean `ȳ`, and the dispersion's sums start
/// at the rows' Pearson statistic `Σ w (y − ȳ)²/ȳ²` on `Σw − Σw²/Σw` degrees
/// of freedom, with the mean unit deviance the Gamma's estimate inverts to,
/// `2φ(φ + 3)/(φ + 6)` at `φ` the statistic per degree.
#[test]
fn an_identified_level_starts_the_fit_and_its_dispersion_from_the_rows() {
    let mut m = Glm::new(GlmCfg {
        ridge: 1e-12,
        standardize: Some(true),
        n_targets: 2,
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap();
    let mut rows = Vec::new();
    for (i, (x, y)) in stream_of(GlmFamily::Gamma, 3, 400, 3)
        .into_iter()
        .enumerate()
    {
        let w = [2.0, 0.5, 1.0][i % 3];
        m.step(&x, &[Some(y), Some(y)], 1.0, w);
        rows.push((x, y, w));
        if m.level.is_empty() {
            break;
        }
    }
    assert!(m.level.is_empty() && rows.len() >= 3, "{}", rows.len());
    let sw: f64 = rows.iter().map(|r| r.2).sum();
    let ybar = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / sw;
    let pearson: f64 = rows
        .iter()
        .map(|r| r.2 * (r.1 - ybar).powi(2) / (ybar * ybar))
        .sum();
    let df = sw - rows.iter().map(|r| r.2 * r.2).sum::<f64>() / sw;
    let phi = pearson / df;
    let dev = df * 2.0 * phi * (phi + 3.0) / (phi + 6.0);
    for d in m.dispersion.as_chunks::<4>().0 {
        for (got, want) in d.iter().zip([dev, df, pearson, df]) {
            assert!((got - want).abs() <= 1e-9 * want, "{got} against {want}");
        }
    }
    assert_eq!(m.beta[0], m.beta[1], "each target from its own sums");
    // The Gamma's log link weighs every row by 1 at `ȳ`, and `g'(ȳ) = 1/ȳ`.
    let (mut g, mut s) = (vec![0.0; 9], vec![0.0; 3]);
    for (x, y, w) in &rows {
        let xt = [1.0, x[0], x[1]];
        for i in 0..3 {
            for j in 0..3 {
                g[i * 3 + j] += w * xt[i] * xt[j];
            }
            if i > 0 {
                s[i] += w * (y - ybar) * xt[i] / ybar;
            }
        }
    }
    let d = oracle::solve(&g, &s);
    for (i, want) in [ybar.ln() + d[0], d[1], d[2]].into_iter().enumerate() {
        assert!(
            (m.beta[0][i] - want).abs() <= 1e-9,
            "beta {i}: {} against {want}",
            m.beta[0][i]
        );
    }
}

/// A level that identifies while its target's refit is pending leaves the
/// dispersion's sums empty, for the rows after it and the refit to fill.
#[test]
fn an_identified_level_leaves_a_pending_refits_dispersion_empty() {
    let mut m = Glm::new(GlmCfg {
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 1000)
    })
    .unwrap();
    let mut waited = 0;
    for (x, y) in stream_of(GlmFamily::Gamma, 3, 400, 3) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        waited += 1;
        if m.level.is_empty() {
            break;
        }
    }
    assert!(m.level.is_empty() && waited >= 2);
    assert_eq!(m.dispersion[..4], [0.0; 4]);
}

/// A Pearson statistic the rows' mean gives no number to is not one: at a
/// Tweedie power of 3 and targets near 1e-110, `ȳ³` is 0 and the statistic
/// infinite, and the dispersion's sums stay empty.
#[test]
fn an_infinite_pearson_statistic_seeds_no_dispersion() {
    let mut m = Glm::new(GlmCfg {
        var_power: 3.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Tweedie, 1, 0)
    })
    .unwrap();
    for i in 0..400 {
        let y = if i % 2 == 0 { 1e-110 } else { 3e-110 };
        m.step(&[f64::from(i % 3) - 1.0], &[Some(y)], 1.0, 1.0);
        if m.level.is_empty() {
            break;
        }
    }
    assert!(m.level.is_empty(), "the level identified");
    assert_eq!(m.dispersion[..4], [0.0; 4]);
}

/// A first pass whose solve fails is counted and leaves the fit at the rows'
/// mean: two features equal to each other, at a ridge too small to tell them
/// apart, give a matrix that is singular to the bit.
#[test]
fn a_first_pass_that_cannot_be_solved_is_counted() {
    let mut m = Glm::new(GlmCfg {
        ridge: 1e-300,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    })
    .unwrap();
    for x in [-1.0, 1.0] {
        m.step(&[x, x], &[Some(3.0)], 1.0, 2.0);
    }
    assert!(m.level.is_empty(), "the level identified");
    assert_eq!(m.solve_failures, 1);
    assert_eq!(m.beta[0], vec![3.0_f64.ln(), 0.0, 0.0]);
}

/// A sliding buffer's fit starts from the recursion's: at the fit itself a
/// refit of a buffer with frozen rows takes one pass, where a buffer with none
/// starts from the targets' mean and takes several.
#[test]
fn a_sliding_buffers_refit_starts_from_the_recursions_fit() {
    let pending = |frozen: u32| {
        let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 3, 1000)).unwrap();
        for (x, y) in stream_of(GlmFamily::Poisson, 4, 60, 11) {
            m.refit[0]
                .rows
                .extend_from_slice(&[x[0], x[1], x[2], y, 1.0]);
        }
        m.work.x = vec![1.0; 4];
        m.refit[0].frozen = frozen;
        m.refit[0].frozen_gram = vec![0.0; if frozen > 0 { 10 } else { 0 }];
        m.refit[0].frozen_score = vec![0.0; if frozen > 0 { 4 } else { 0 }];
        m
    };
    let mut cold = pending(0);
    cold.run_refit(0, None);
    let fit = cold.beta[0].clone();
    assert!(cold.refit[0].passes > 2, "{}", cold.refit[0].passes);
    let mut warm = pending(1);
    warm.beta[0] = fit;
    warm.run_refit(0, None);
    assert!(warm.refit[0].passes <= 2, "{}", warm.refit[0].passes);
}

/// A target's first pass is penalized at its own rows' mean squares: in a
/// model of two targets, one taught on the small rows alone, each identifies
/// at the fit its single-target twin does, to the bit.
#[test]
fn each_targets_first_pass_is_penalized_at_its_own_rows() {
    let cfg = |n_targets| GlmCfg {
        n_targets,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 0)
    };
    let mut both = Glm::new(cfg(2)).unwrap();
    let mut twins = [Glm::new(cfg(1)).unwrap(), Glm::new(cfg(1)).unwrap()];
    for (i, (x, y)) in stream_of(GlmFamily::Gamma, 3, 200, 3)
        .into_iter()
        .enumerate()
    {
        let large = i % 2 == 0;
        let x: Vec<f64> = x
            .iter()
            .map(|v| v * if large { 30.0 } else { 0.1 })
            .collect();
        let ys = [Some(y), (!large).then_some(y)];
        both.step(&x, &ys, 1.0, 1.0);
        for (j, twin) in twins.iter_mut().enumerate() {
            twin.step(&x, &[ys[j]], 1.0, 1.0);
            assert_eq!(both.beta[j], twin.beta[0], "row {i}, target {j}");
        }
    }
    assert!(both.level.is_empty(), "both identified");
}

/// An adaptive Poisson fit of one feature, 0 on every row, whose buffer holds
/// `n` rows of target 4: the fit is `(ln 4, 0)` and its information at the
/// intercept `4 n`.
fn at_the_room(n: usize) -> Glm {
    let mut m = Glm::new(GlmCfg {
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    })
    .unwrap();
    m.work.x = vec![1.0, 0.0];
    for _ in 0..n {
        m.refit[0].rows.extend_from_slice(&[0.0, 4.0, 1.0]);
    }
    m.refit[0].learned = n as u32;
    m
}

/// At the room a replay of exactly the cut has passed, and the refit commits:
/// a one-pass fit 1/16 off at the intercept, whose information is 16, reads
/// 1/4.
#[test]
fn a_replay_at_the_cut_commits_at_the_room() {
    let mut m = at_the_room(4);
    m.refit[0].tried = 2;
    m.beta[0] = vec![4.0_f64.ln() + 0.0625, 0.0];
    m.run_refit(
        0,
        Some(RefitDue {
            doubling: true,
            room: true,
        }),
    );
    let check = m.work.checks.last().unwrap();
    assert_eq!(check.replay, 0.25, "the reading sits at the cut");
    assert!(!check.commit, "the check alone does not commit");
    assert!(m.refit[0].done, "the room commits");
    assert_eq!(m.refit[0].frozen, 0);
}

/// A try at the room between two doublings takes the last doubling's replay:
/// passed, the refit commits; not passed, the buffer slides.
#[test]
fn a_try_between_doublings_reads_the_last_doublings_replay() {
    for replayed in [true, false] {
        let mut m = at_the_room(16);
        m.refit[0].replayed = replayed;
        m.run_refit(
            0,
            Some(RefitDue {
                doubling: false,
                room: true,
            }),
        );
        assert_eq!(m.refit[0].done, replayed);
        assert_eq!(m.refit[0].frozen > 0, !replayed);
    }
}

/// The refit's commit starts the dispersion from the buffer's rows at the
/// fit: the deviance `Σ v d(y, μ)`, Pearson's `Σ v (y − μ)²/μ²` and `Σ v`
/// less the fit's degrees of freedom, three here (the penalty is nothing
/// beside the rows).
#[test]
fn a_commit_starts_the_dispersion_from_the_rows_at_the_fit() {
    let mut m = Glm::new(GlmCfg {
        ridge: 1e-12,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 1000)
    })
    .unwrap();
    m.work.x = vec![1.0, 0.0, 0.0];
    let rows = stream_of(GlmFamily::Gamma, 3, 60, 5);
    for (x, y) in &rows {
        m.refit[0].rows.extend_from_slice(&[x[0], x[1], *y, 1.0]);
    }
    m.run_refit(0, None);
    let (mut dev, mut pearson) = (0.0, 0.0);
    for (x, y) in &rows {
        let b = &m.beta[0];
        let mu = (b[0] + b[1] * x[0] + b[2] * x[1]).exp();
        dev += 2.0 * ((y - mu) / mu - (y / mu).ln());
        pearson += (y - mu).powi(2) / (mu * mu);
    }
    let df = 60.0 - 3.0;
    for (got, want) in m.dispersion.iter().zip([dev, df, pearson, df]) {
        assert!((got - want).abs() <= 1e-8 * want, "{got} against {want}");
    }
}

/// The refit's own start is the intercept at the link of the rows' weighted
/// mean `ȳ = Σvy/Σv`, at the decayed weights `v`: under an offset, `ln(Σvy /
/// Σve^o)` for the log link (with `Σve^o` past the doubles, `ln ȳ`), and
/// `g(ȳ) − Σvo/Σv` for the inverse. A refit given that start is the refit
/// given none, to the bit and to the pass.
#[test]
fn the_refit_starts_from_the_rows_level() {
    // `(cfg, rows, decay)`, a row `[x, y, weight]` or `[x, y, weight, offset]`.
    let poisson = cfg_of(GlmFamily::Poisson, 1, 100);
    let offset = GlmCfg {
        offset: true,
        ..poisson.clone()
    };
    let inverse = GlmCfg {
        link: GlmLink::Inverse,
        offset: true,
        ..cfg_of(GlmFamily::Gamma, 1, 100)
    };
    let plain = |w: f64, y: f64| {
        let rows: Vec<f64> = (0..8)
            .flat_map(|i| [f64::from(i % 3) - 1.0, y * f64::from(1 + i % 4), w])
            .collect();
        rows
    };
    let with_offsets = |o: &dyn Fn(u8) -> f64, y: f64| {
        let rows: Vec<f64> = (0..8_u8)
            .flat_map(|i| [f64::from(i % 3) - 1.0, y * f64::from(1 + i % 4), 1.0, o(i)])
            .collect();
        rows
    };
    // A buffer decayed by 1e-150 stores its weights 1e150 times over.
    let cases = [
        (&poisson, plain(1e150, 1e9), 1e-150),
        (
            &offset,
            with_offsets(&|i| f64::from(i) / 4.0 + 1.0, 3.0),
            1.0,
        ),
        (&offset, with_offsets(&|_| -800.0, 3.0), 1.0),
        (
            &inverse,
            with_offsets(&|i| f64::from(u8::from(i > 0)), 0.1),
            1.0,
        ),
    ];
    for (n, (cfg, rows, decay)) in cases.iter().enumerate() {
        let (mut sv, mut svy, mut sve, mut svo) = (0.0, 0.0, 0.0, 0.0);
        for row in rows.chunks_exact(cfg.buffer_width()) {
            let v = row[2] * decay;
            sv += v;
            svy += v * row[1];
            if let Some(o) = row.get(3) {
                sve += v * o.exp();
                svo += v * o;
            }
        }
        let level = match cfg.link {
            GlmLink::Inverse => sv / svy - svo / sv,
            _ if sve > 0.0 => (svy / sve).ln().clamp(-30.0, 30.0),
            _ => (svy / sv).ln().clamp(-30.0, 30.0),
        };
        let own = refit_fit_with(cfg, rows, 1, *decay, None, None).unwrap();
        let given = refit_fit_with(cfg, rows, 1, *decay, None, Some(&[level, 0.0])).unwrap();
        assert_eq!(own, given, "case {n}");
        // Given the fit itself, a refit stays at it, whatever the link's
        // domain, so long as it lies inside.
        let again = refit_fit_with(cfg, rows, 1, *decay, None, Some(&own.0)).unwrap();
        assert!(again.1 <= 2, "case {n}: {} passes", again.1);
        // A start of another length is no start of this fit.
        let other = refit_fit_with(cfg, rows, 1, *decay, None, Some(&[level])).unwrap();
        assert_eq!(own, other, "case {n}");
    }
}

/// Where Fisher scoring overshoots, the line search halves the step by the
/// slopes once the objective cannot show the change, and the fit still runs
/// to its rounding: a Gamma log-link fit whose curvature along the slope is
/// five times its Fisher information.
#[test]
fn a_fit_that_overshoots_converges_by_the_slopes() {
    let cfg = GlmCfg {
        ridge: 1e-12,
        ..cfg_of(GlmFamily::Gamma, 1, 100)
    };
    let mut rows = vec![1.0, 10.0, 1.0, -1.0, 8.0, 1.0];
    rows.extend([0.0, 1e-3, 1.0].repeat(8));
    let (b, passes, converged) = refit_fit_with(&cfg, &rows, 1, 1.0, None, None).unwrap();
    assert!(converged && passes < GLM_REFIT_PASSES, "{passes} passes");
    // The score equations, `Σ (y/μ − 1) x̃ = 0`.
    for i in 0..2 {
        let score: f64 = rows
            .as_chunks::<3>()
            .0
            .iter()
            .map(|r| (r[1] / (b[0] + b[1] * r[0]).exp() - 1.0) * if i == 0 { 1.0 } else { r[0] })
            .sum();
        assert!(score.abs() < 1e-6, "score {i}: {score}");
    }
}

/// Where the rows' level leaves the link's domain (some row's `η` at it
/// outside), the refit starts inside it: `g(ȳ)` past the lowest offset, or,
/// for the binomial's identity link, the middle of `(0, 1)` across the
/// offsets, `0.5 − (lowest + highest)/2`. A refit given that start is the
/// refit given none, to the bit and to the pass.
#[test]
fn a_start_outside_the_links_domain_starts_inside_it() {
    let cfg = |family, link| GlmCfg {
        family,
        link,
        offset: true,
        ..cfg_of(GlmFamily::Gamma, 1, 100)
    };
    let rows = |y: f64, offset: &dyn Fn(u8) -> f64| -> Vec<f64> {
        (0..8_u8)
            .flat_map(|i| {
                [
                    f64::from(i % 3) - 1.0,
                    y * f64::from(1 + i % 4),
                    1.0,
                    offset(i),
                ]
            })
            .collect()
    };
    let one_low = |low: f64, high: f64| move |i: u8| if i == 0 { low } else { high };
    let cases = [
        // (family, link, rows, the start inside the domain)
        (
            cfg(GlmFamily::Binomial, GlmLink::Identity),
            rows(0.04, &one_low(0.0, 0.9)),
            0.5 - 0.5 * (0.0 + 0.9),
        ),
        (
            cfg(GlmFamily::Poisson, GlmLink::Identity),
            rows(0.4, &one_low(-3.0, 5.0)),
            1.0 + 3.0,
        ),
        (
            cfg(GlmFamily::Gamma, GlmLink::Inverse),
            rows(0.8, &one_low(-0.25, 4.0)),
            1.0 / 2.0 + 0.25,
        ),
    ];
    // A buffer of no weight has no level to start inside the domain from.
    let weightless: Vec<f64> = cases[0]
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|r| [r[0], r[1], 0.0, r[3]])
        .collect();
    assert!(refit_fit_with(&cases[0].0, &weightless, 1, 1.0, None, None).is_none());
    for (n, (cfg, rows, level)) in cases.iter().enumerate() {
        let own = refit_fit_with(cfg, rows, 1, 1.0, None, None);
        let given = refit_fit_with(cfg, rows, 1, 1.0, None, Some(&[*level, 0.0]));
        assert!(own.is_some(), "case {n}");
        assert_eq!(own, given, "case {n}");
    }
}

/// Beside frozen rows a pass reads their score, `h_f − G_f b`, and the fit
/// solves the whole objective's equations: `Σ v (y − μ) x̃ + h_f − G_f b = 0`
/// for a Poisson log link, whose penalty here is nothing beside the rows.
#[test]
fn a_refit_beside_frozen_rows_solves_the_whole_score() {
    let cfg = GlmCfg {
        ridge: 1e-12,
        ..cfg_of(GlmFamily::Poisson, 1, 100)
    };
    let rows: Vec<f64> = stream_of(GlmFamily::Poisson, 2, 40, 7)
        .iter()
        .flat_map(|(x, y)| [x[0], *y, 1.0])
        .collect();
    let (held, old) = rows.split_at(3 * 20);
    // The frozen rows' information and score at the point they were read at.
    let at = [0.3, -0.2];
    let (mut gram, mut score) = (vec![0.0; 3], vec![0.0; 2]);
    for r in old.as_chunks::<3>().0 {
        let x = [1.0, r[0]];
        let mu = (at[0] + at[1] * r[0]).exp();
        for i in 0..2 {
            for m in 0..=i {
                gram[i * (i + 1) / 2 + m] += mu * x[i] * x[m];
                let h = mu * x[i] * x[m] * at[m];
                score[i] += h;
                if m < i {
                    score[m] += mu * x[m] * x[i] * at[i];
                }
            }
            score[i] += (r[1] - mu) * x[i];
        }
    }
    let frozen = Frozen {
        gram: &gram,
        score: &score,
    };
    let (b, passes, converged) = refit_fit_with(&cfg, held, 1, 1.0, Some(frozen), None).unwrap();
    assert!(converged && passes < GLM_REFIT_PASSES, "{passes} passes");
    for i in 0..2 {
        let held: f64 = held
            .as_chunks::<3>()
            .0
            .iter()
            .map(|r| (r[1] - (b[0] + b[1] * r[0]).exp()) * [1.0, r[0]][i])
            .sum();
        let gb = gram[i * (i + 1) / 2] * b[0] + if i == 0 { gram[1] } else { gram[2] } * b[1];
        let total = held + score[i] - gb;
        assert!(total.abs() < 1e-8, "score {i}: {total}");
    }
}

/// Fits whose last steps sit at the rounding, where the stopping rule
/// decides: two rows a billionth apart, a fit at 0, five rows near-collinear,
/// and targets near 1e8. Each runs to its rounding and says so, from a far
/// start too, and reaches the optimum the start from the rows' level does.
#[test]
fn a_fit_at_the_rounding_converges_and_says_so() {
    use GlmFamily::{Binomial, Poisson};
    use GlmLink::{Identity, Log, Logit};
    // (family, link, features, ridge, rows of x, y, weight, a far start)
    type Case = (
        GlmFamily,
        GlmLink,
        usize,
        f64,
        &'static [f64],
        &'static [f64],
    );
    let cases: [Case; 5] = [
        (
            Poisson,
            Identity,
            1,
            1e-12,
            &[
                -0.00800237842741557,
                30.0,
                1.0,
                0.005881299674028524,
                30.000000030000002,
                1.0,
            ],
            &[-1.823923022800706, 0.13278684756066372],
        ),
        (
            Binomial,
            Logit,
            1,
            1e-6,
            &[
                0.0019692201399863275,
                0.5,
                1.0,
                -0.0033685684516333017,
                0.5,
                1.0,
                -0.00142609158946435,
                0.5,
                1.0,
            ],
            &[2.605079651130472, -1.4496660594329183],
        ),
        (
            Poisson,
            Log,
            2,
            1e-6,
            &[
                -0.11937084013884791,
                -0.11934306996591708,
                0.5420594594145558,
                2.2866647948189995,
                -0.9955731443704087,
                -0.9949721266153226,
                0.7115453498311866,
                7.597995147420191,
                -0.6884207503798717,
                -0.6886191153274446,
                1.3956312881486692,
                8.55498208950696,
                0.31861525539174984,
                0.3186780470214666,
                1.3129621729186582,
                2.474979141294345,
                0.9673221973280559,
                0.96647339064458,
                0.7499607798830477,
                4.715915118056753,
            ],
            &[
                -2.0719719638010496,
                -1.7768267305740015,
                -1.6092463207038055,
            ],
        ),
        (
            Poisson,
            Log,
            2,
            1.0,
            &[
                -0.005229782214139079,
                -0.0021054224630933926,
                1.0,
                1.0,
                -0.0046792600039396014,
                -0.004415159431134016,
                1.000000001,
                1.0,
            ],
            &[-0.8954117490108087, 0.3488834456112211, 1.6206203545144486],
        ),
        (
            Poisson,
            Log,
            2,
            1e-12,
            &[
                0.27765695212389474,
                0.41135327012815637,
                165379299.6669804,
                1.0,
                -7.7348460631785985,
                -1.0533849021511144,
                168916459.835452,
                1.0,
                9.805209985016695,
                9.640617053676097,
                192181858.30327335,
                1.0,
                -2.1082261892375955,
                1.2424841280920607,
                41490316.533579476,
                1.0,
                6.171138289051061,
                7.616697407811985,
                2169723.4203882026,
                1.0,
            ],
            &[-2.38546732101917, -2.0276760536707155, -2.6078055057152394],
        ),
    ];
    for (n, (family, link, nf, ridge, rows, far)) in cases.into_iter().enumerate() {
        let cfg = GlmCfg {
            family,
            link,
            ridge,
            ..cfg_of(GlmFamily::Gamma, nf, 100)
        };
        let own = refit_fit_with(&cfg, rows, nf, 1.0, None, None).unwrap();
        let from_far = refit_fit_with(&cfg, rows, nf, 1.0, None, Some(far)).unwrap();
        for (b, passes, converged) in [&own, &from_far] {
            assert!(*converged, "case {n}: {passes} passes, {b:?}");
            assert!(*passes < GLM_REFIT_PASSES, "case {n}");
        }
        for (a, b) in own.0.iter().zip(&from_far.0) {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
                "case {n}: {a} and {b}"
            );
        }
    }
}

/// The line search reads a step's change from the slopes exactly where the
/// fall it predicts, `t s'd (1 − t/2)` for the Fisher step `d` along the
/// score `s`, is at most `1e-10 (1 + |F|)`, and from `F` itself past it: a
/// Gamma log-link fit, whose Fisher steps shrink by a factor at a time, so
/// that some land near that line. The fall, the step and `F` are formed here
/// from the rows, the step by the oracle's LU.
#[test]
fn the_line_search_reads_the_slopes_where_the_predicted_fall_is_unseen() {
    let cfg = GlmCfg {
        ridge: 1e-12,
        ..cfg_of(GlmFamily::Gamma, 2, 100)
    };
    let fam = cfg.family();
    let rows: Vec<f64> = stream_of(GlmFamily::Gamma, 3, 40, 17)
        .iter()
        .flat_map(|(x, y)| [x[0], x[1], *y * 4.0, 1.0])
        .collect();
    let (mut near, mut counted) = (0, 0);
    for start in [None, Some([2.0, 1.0, -1.0])] {
        crate::scratch::with_borrow_mut(&LOOKS, Vec::clear);
        let start = start.as_ref().map(|s| &s[..]);
        let (_, _, converged) = refit_fit_with(&cfg, &rows, 2, 1.0, None, start).unwrap();
        assert!(converged);
        for (b, t, by_slopes) in LOOKS.with_borrow(Clone::clone) {
            let (mut h, mut s, mut f) = (vec![0.0; 9], vec![0.0; 3], 0.0);
            for r in rows.as_chunks::<4>().0 {
                let x = [1.0, r[0], r[1]];
                let eta = b[0] + b[1] * r[0] + b[2] * r[1];
                let wk = fam.working(eta, r[2]).unwrap();
                f += 0.5 * fam.unit_deviance(r[2], wk.mu);
                for i in 0..3 {
                    s[i] += wk.score * x[i];
                    for m in 0..3 {
                        h[i * 3 + m] += wk.w * x[i] * x[m];
                    }
                }
            }
            let d = oracle::solve(&h, &s);
            let slope: f64 = s.iter().zip(&d).map(|(a, b)| a * b).sum();
            let ratio = t * (1.0 - 0.5 * t) * slope / (1e-10 * (1.0 + f.abs()));
            // At the line itself the two forms of the step round apart.
            if (ratio - 1.0).abs() > 0.02 {
                assert_eq!(by_slopes, ratio < 1.0, "t {t}: {ratio} of the line");
                counted += 1;
                near += usize::from(ratio > 0.25 && ratio < 4.0);
            }
        }
    }
    assert!(
        near >= 2 && counted >= 10,
        "{near} near the line of {counted}"
    );
}

/// Where no step along `d` lowers `F`, the fit has converged only if the full
/// step's predicted fall is one `F` cannot show: two rows, one target 0, under
/// an identity link whose best fit sits on the domain's edge, converge.
#[test]
fn a_fit_at_the_edge_of_the_domain_says_it_converged() {
    let cfg = GlmCfg {
        link: GlmLink::Identity,
        ridge: 1e-12,
        ..cfg_of(GlmFamily::Poisson, 2, 100)
    };
    let rows = [
        2.5126732978646293,
        -0.6831781583764707,
        30.0,
        1.0,
        -3.705331494624172,
        -1.5683485169472855,
        0.0,
        1.0,
    ];
    let start = [1.0758414696718255, 0.2896467969523746, -2.4128414689684594];
    let (b, passes, converged) = refit_fit_with(&cfg, &rows, 2, 1.0, None, Some(&start)).unwrap();
    assert!(converged, "{passes} passes, {b:?}");
}

/// The frozen rows' score is in the slope the line search reads, or the
/// search halves the wrong steps: a Gamma fit beside frozen rows, its last
/// steps under what `F` shows, converges.
#[test]
fn a_fit_beside_frozen_rows_converges_by_its_slopes() {
    let cfg = cfg_of(GlmFamily::Gamma, 2, 100);
    let rows = [
        -0.007457091274178643,
        0.00461257775998845,
        4014208.048845635,
        1000000.0,
        0.008049032492078268,
        0.000950967064807795,
        68560092.55063583,
        1000000.0,
        -0.005627660055545748,
        -0.0018372698950056522,
        67050692.39660522,
        1000000.0,
    ];
    let gram = [
        1912580.0971697036,
        0.0,
        4123951.6128378017,
        0.0,
        0.0,
        4709527.395151109,
    ];
    let score = [1014743.9895595767, -329793.293903087, -459039.7052675328];
    let frozen = Frozen {
        gram: &gram,
        score: &score,
    };
    let (b, passes, converged) = refit_fit_with(&cfg, &rows, 2, 1.0, Some(frozen), None).unwrap();
    assert!(converged, "{passes} passes, {b:?}");
}

/// A target whose refit buffer holds `rows` of `[x0, x1, y, v]`, each at
/// `v · decay`, beside frozen rows' information `G_f` where there is one.
fn buffered(family: GlmFamily, rows: &[f64], decay: f64, frozen: Option<&[f64; 6]>) -> Glm {
    let cfg = GlmCfg {
        standardize: Some(true),
        ..cfg_of(family, 2, 0)
    };
    let cfg = GlmCfg {
        adaptive_refit: true,
        ..cfg
    };
    let mut m = Glm::new(cfg).unwrap();
    m.work.x = vec![1.0; 3];
    let r = &mut m.refit[0];
    r.rows = rows.to_vec();
    r.decay = decay;
    r.learned = (rows.len() / 4) as u32;
    if let Some(g) = frozen {
        r.frozen = 3;
        r.learned += 3;
        r.frozen_gram = g.to_vec();
        r.frozen_score = vec![0.0; 3];
    }
    m
}

/// Rows of two features and a positive target; the last one, at a feature of
/// 1000, is one the log link clips.
const HELD: [f64; 24] = [
    0.3, -1.2, 2.0, 1.0, //
    -0.7, 0.4, 0.5, 2.0, //
    1.1, 0.9, 4.0, 1.0, //
    0.2, -0.3, 1.5, 0.5, //
    -1.4, 0.8, 0.8, 1.0, //
    1000.0, 0.0, 1.0, 1.5,
];
const FROZEN: [f64; 6] = [4.0, 0.5, 3.0, -0.25, 0.75, 2.0];
const AT: [f64; 3] = [0.2, 0.6, -0.4];

/// `[G, Pearson, deviance, Σv]` of [`HELD`] at [`AT`] under the log link,
/// from the family's definitions: the Gamma's working weight 1, variance
/// `μ²` and unit deviance `2((y − μ)/μ − ln(y/μ))`, the Poisson's weight
/// and variance `μ`. The clipped row gives its weight alone.
fn information(family: GlmFamily, rows: &[f64], decay: f64) -> (Vec<f64>, f64, f64, f64) {
    let (mut g, mut pearson, mut deviance, mut w_sum) = (vec![0.0; 9], 0.0, 0.0, 0.0);
    for r in rows.as_chunks::<4>().0 {
        let (x, y, v) = ([1.0, r[0], r[1]], r[2], r[3] * decay);
        w_sum += v;
        if r[0] > 100.0 {
            continue;
        }
        let mu = (AT[0] + AT[1] * r[0] + AT[2] * r[1]).exp();
        let (weight, variance) = match family {
            GlmFamily::Gamma => (1.0, mu * mu),
            _ => (mu, mu),
        };
        pearson += v * (y - mu) * (y - mu) / variance;
        if family == GlmFamily::Gamma {
            deviance += v * 2.0 * ((y - mu) / mu - (y / mu).ln());
        }
        for i in 0..3 {
            for j in 0..3 {
                g[i * 3 + j] += v * weight * x[i] * x[j];
            }
        }
    }
    (g, pearson, deviance, w_sum)
}

fn packed(full: &[f64]) -> Vec<f64> {
    (0..3)
        .flat_map(|i| (0..=i).map(move |j| full[i * 3 + j]))
        .collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

/// The information of a buffer's rows at a fit is the frozen rows' `G_f`
/// plus `Σ v W x̃x̃'`, with Pearson's sum, the deviance's (kept for a family
/// whose dispersion the gate reads) and the weight `Σv` of the rows held, at
/// their decayed weights; a row the link clips gives only its weight.
#[test]
fn a_buffers_information_is_its_rows_beside_the_frozen_rows() {
    for family in [GlmFamily::Gamma, GlmFamily::Poisson] {
        for frozen in [None, Some(&FROZEN)] {
            let mut m = buffered(family, &HELD, 0.5, frozen);
            let (g, pearson, deviance, w_sum) = m.held_information(0, &AT);
            let (mut want_g, want_p, want_d, want_w) = information(family, &HELD, 0.5);
            if let Some(f) = frozen {
                for i in 0..3 {
                    for j in 0..3 {
                        want_g[i * 3 + j] += f[i.max(j) * (i.max(j) + 1) / 2 + i.min(j)];
                    }
                }
            }
            let want_g = packed(&want_g);
            assert_eq!(g.len(), 6);
            assert!(
                g.iter().zip(&want_g).all(|(a, b)| near(*a, *b)),
                "{g:?} against {want_g:?}"
            );
            assert!(near(pearson, want_p), "{pearson} {want_p}");
            assert!(near(deviance, want_d), "{deviance} {want_d}");
            assert!(near(w_sum, want_w), "{w_sum} {want_w}");
        }
    }
}

/// The replay of a recursion's `β_rec` against a try's fit `b`,
/// `L² = (β_rec − b)'(G + P)(β_rec − b) / φ` with `φ` 1 for the Poisson and
/// Pearson's `P/(Σv − edf)` for the Gamma, `edf = tr((G + P)⁻¹G)` and `P`
/// the ridge times each feature's spread about its mean; infinite where the
/// rows leave no degree of freedom for `φ`.
fn replay_by_hand(family: GlmFamily, rows: &[f64], decay: f64, b_rec: &[f64]) -> (f64, f64, f64) {
    let (g, pearson, _, w_sum) = information(family, rows, decay);
    let sv: f64 = rows.as_chunks::<4>().0.iter().map(|r| r[3]).sum();
    let mut a = g.clone();
    for f in 0..2 {
        let mean: f64 = rows
            .as_chunks::<4>()
            .0
            .iter()
            .map(|r| r[3] * r[f])
            .sum::<f64>()
            / sv;
        let spread: f64 = rows
            .as_chunks::<4>()
            .0
            .iter()
            .map(|r| r[3] * (r[f] - mean).powi(2))
            .sum::<f64>()
            / sv;
        a[(f + 1) * 4] += spread;
    }
    let edf: f64 = (0..3)
        .map(|i| oracle::solve(&a, &[g[i], g[3 + i], g[6 + i]])[i])
        .sum();
    let phi = match family {
        GlmFamily::Gamma => pearson / (w_sum - edf),
        _ => 1.0,
    };
    let d: Vec<f64> = b_rec.iter().zip(&AT).map(|(r, f)| r - f).collect();
    let q: f64 = (0..9).map(|i| d[i / 3] * a[i] * d[i % 3]).sum();
    let l = if phi > 0.0 {
        (q / phi).sqrt()
    } else {
        f64::INFINITY
    };
    (l, edf, w_sum)
}

/// Four of [`HELD`]'s rows, so few that the Gamma's dispersion has degrees
/// of freedom only at a weight above its `edf`.
const FEW: [f64; 16] = [
    0.3, -1.2, 2.0, 1.0, //
    -0.7, 0.4, 0.5, 1.0, //
    1.1, 0.9, 4.0, 1.0, //
    0.2, -0.3, 1.5, 1.0,
];

/// A try's replay, the information it installs and the sums it seeds the
/// dispersion with, on rows of no frozen part; and on [`FEW`], on both sides
/// of `Σv = edf`, where the dispersion loses its degrees of freedom.
#[test]
fn a_tries_replay_is_read_in_the_batch_fits_standard_errors() {
    let b_rec = [0.25, 0.5, -0.45];
    let mut sides = [0, 0];
    for family in [GlmFamily::Gamma, GlmFamily::Poisson] {
        for (rows, decay) in [
            (&HELD[..20], 1.0),
            (&HELD[..], 0.5),
            (&FEW[..], 1.0),
            (&FEW[..], 0.8),
            (&FEW[..], 0.5),
        ] {
            let mut m = buffered(family, rows, decay, None);
            m.beta[0] = b_rec.to_vec();
            let cfg = m.cfg.clone();
            let (replay, g, (pearson, deviance, w_sum, edf)) = m.replay_of(0, &cfg, &AT);
            let (want, want_edf, want_w) = replay_by_hand(family, rows, decay, &b_rec);
            let (want_g, want_p, want_d, _) = information(family, rows, decay);
            assert_eq!(g.len(), 6);
            assert!(g.iter().zip(&packed(&want_g)).all(|(a, b)| near(*a, *b)));
            assert!(near(pearson, want_p) && near(deviance, want_d));
            assert!(near(w_sum, want_w), "{w_sum} {want_w}");
            assert!((edf - want_edf).abs() < 1e-9, "{edf} {want_edf}");
            if want.is_finite() {
                assert!((replay - want).abs() < 1e-9 * want, "{replay} {want}");
            } else {
                assert!(replay.is_infinite(), "{replay}");
            }
            if family == GlmFamily::Gamma {
                sides[usize::from(want.is_finite())] += 1;
                // Within one row's weight of the line, where a sum in place
                // of the product `u edf` would read the other side.
                if want.is_finite() && want_w < want_edf + 1.0 {
                    sides[0] += 100;
                }
            }
        }
    }
    assert!(sides[0] > 100 && sides[1] >= 2, "{sides:?}");
}

/// A try while the buffer slides commits where its replay is at most a
/// quarter of a standard error or the plateau holds, reads no replay at the
/// first try, installs its fit and `G` either way, and on a commit frees the
/// rows.
#[test]
fn a_sliding_try_commits_on_its_replay_or_the_plateau() {
    let close = [0.21, 0.6, -0.4];
    let far = [1.4, 0.6, -0.4];
    for (b_rec, had_check, plateau, commits) in [
        (close, true, false, true),
        (far, true, false, false),
        (close, false, false, false),
        (far, true, true, true),
        (close, false, true, true),
    ] {
        let mut m = buffered(GlmFamily::Poisson, &HELD, 1.0, Some(&FROZEN));
        m.beta[0] = b_rec.to_vec();
        let cfg = m.cfg.clone();
        let (commit, replay) = m.sliding_check(0, &cfg, AT.to_vec(), 4, had_check, plateau);
        assert_eq!(commit, commits, "{b_rec:?} {had_check} {plateau}: {replay}");
        if had_check {
            assert_eq!(replay <= 0.25, b_rec == close, "{replay}");
            assert!(replay > 0.0 && replay.is_finite(), "{replay}");
        } else {
            assert!(replay.is_infinite(), "{replay}");
        }
        assert_eq!(m.beta[0], AT);
        assert_eq!(m.refit[0].done, commits);
        assert_eq!(m.refit[0].rows.is_empty(), commits);
        if commits {
            assert_eq!(m.refit[0].passes, 4);
        }
    }
}

/// The buffer at the room is latched once, and the first target to reach it
/// is the one the bank is told of.
#[test]
fn the_first_target_at_the_room_is_the_one_reported() {
    let cfg = GlmCfg {
        n_targets: 2,
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    m.reached_room(1);
    m.reached_room(0);
    assert!(m.refit[1].at_room && m.refit[0].at_room);
    assert_eq!(m.room_notice, Some(1));
    m.room_notice = None;
    m.reached_room(1);
    assert_eq!(m.room_notice, None, "said once");
}

/// A slide moves the oldest block of rows into the frozen sums, their
/// information `Σ v W x̃x̃'` and working score `Σ v (W x̃'b + s) x̃` at the
/// try's fit (`s` the row's score in `η`: `y − μ` for the Poisson), and
/// keeps the rest; a second slide adds to them.
#[test]
fn a_slide_moves_the_oldest_rows_into_the_frozen_sums() {
    let rows: Vec<f64> = (0..6).flat_map(|_| HELD).collect();
    let cfg = GlmCfg {
        max_state_bytes: Some(1200),
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let block = crate::refit_rule::slide_block(cfg.adaptive_cap_rows()) as usize;
    assert!(block >= 2 && 2 * block < rows.len() / 4, "{block}");
    let mut m = Glm::new(cfg.clone()).unwrap();
    m.work.x = vec![1.0; 3];
    m.refit[0].rows = rows.clone();
    m.refit[0].decay = 0.5;
    let (mut g, mut h) = (vec![0.0; 9], vec![0.0; 3]);
    for slid in 1..=2 {
        m.slide(0, &cfg, &AT);
        for r in rows[(slid - 1) * block * 4..slid * block * 4]
            .as_chunks::<4>()
            .0
        {
            let (x, v) = ([1.0, r[0], r[1]], r[3] * 0.5);
            if r[0] > 100.0 {
                continue;
            }
            let lin = AT[0] + AT[1] * r[0] + AT[2] * r[1];
            let mu = lin.exp();
            for i in 0..3 {
                h[i] += v * (mu * lin + (r[2] - mu)) * x[i];
                for j in 0..3 {
                    g[i * 3 + j] += v * mu * x[i] * x[j];
                }
            }
        }
        let r = &m.refit[0];
        assert_eq!(r.frozen as usize, slid * block);
        assert_eq!(r.rows, rows[slid * block * 4..]);
        let got: Vec<f64> = r
            .frozen_gram
            .iter()
            .chain(&r.frozen_score)
            .copied()
            .collect();
        let want: Vec<f64> = packed(&g).into_iter().chain(h.iter().copied()).collect();
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter().zip(&want).all(|(a, b)| near(*a, *b)),
            "{got:?} against {want:?}"
        );
    }
}
