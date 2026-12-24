//! Tests for mutants of `glm/risk.rs`, `glm/refit.rs` and `glm/adaptive.rs`
//! that the module's other tests did not tell from the code.

use super::prox_tests::lcg;
use super::risk_tests::{Rule, spec, stream};
use super::tests::cfg_of;
use super::*;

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
