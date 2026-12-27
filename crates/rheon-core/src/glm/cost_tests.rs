//! What a row costs, held where an output cannot show it: a cache that is
//! not used gives the same numbers, only slower.

use super::prox_tests::{lcg, normal};
use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

fn factors() -> usize {
    FACTORS_HELD.with(std::cell::Cell::get)
}

/// Under the standard-error gate (`standardize = true`, an intercept, a
/// link defined at 0), the learn of a row factors `G + P` once, and the gate
/// and the error inflation of the rows after it read that factor, `O(k²)`: no
/// row factors it a second time, `O(k³)`.
#[test]
fn a_learned_rows_factor_serves_the_reads_after_it() {
    for (family, decay) in [
        (GlmFamily::Poisson, Decay::Lam(1.0)),
        (GlmFamily::Gamma, Decay::Halflife(50.0)),
    ] {
        let mut m = Glm::new(GlmCfg {
            decay,
            standardize: Some(true),
            ..cfg_of(family, 2, 0)
        })
        .unwrap();
        let data = stream_of(family, 3, 400, 29);
        let mut out = Vec::new();
        let (mut before, mut read) = (0, 0);
        for (i, (x, y)) in data.iter().enumerate() {
            if i == 100 {
                assert!(!m.waits(0), "{family:?}: still waiting");
                before = factors();
            }
            m.step(x, &[Some(*y)], 1.0, 1.0);
            assert!(m.row_error_inflation_into(x, 1.0, &mut out));
            assert!(m.error_inflation_into(&mut out));
            assert!(m.error_inflation_gate_into(x, 1.0, &mut out, 2.0));
            read += usize::from(i >= 100 && out[0].is_finite());
        }
        assert_eq!(factors(), before, "{family:?}: a row factored again");
        assert!(read > 250, "{family:?}: the gate read {read} rows");
        // With no mutable factor held (e.g. after `restore()`), the first
        // immutable read factors `G + P` once into `OnceCache` and subsequent
        // immutable reads reuse it without re-factoring.
        m.work.l_valid[0] = false;
        let n = factors();
        assert!(m.row_error_inflation_into(&data[0].0, 1.0, &mut out));
        assert!(m.row_error_inflation_into(&data[0].0, 1.0, &mut out));
        assert_eq!(factors(), n + 1, "{family:?}: cached read factor reused");
    }
}

/// Restored `Glm` models populate `OnceCache` once per target on the first
/// immutable read (`predict` / `error_inflation`), evaluate `reading_at_ref`
/// once per target even under `emit_se_eta = true`, stay bit-identical to
/// in-memory `predict`, and invalidate cleanly on `step`.
#[test]
fn load_predict_caches_factor_dedups_emit_se_eta_and_clears_on_step() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let se_bits = |e: &Option<crate::Extra>| match e {
        Some(crate::Extra::Glm { se_eta }) => bits(se_eta),
        other => panic!("expected Extra::Glm, got {other:?}"),
    };
    for (family, decay) in [
        (GlmFamily::Poisson, Decay::Lam(1.0)),
        (GlmFamily::Gamma, Decay::Halflife(50.0)),
    ] {
        let mut m = Glm::new(GlmCfg {
            n_targets: 2,
            decay,
            standardize: Some(true),
            emit_se_eta: true,
            ..cfg_of(family, 2, 0)
        })
        .unwrap();
        let data = stream_of(family, 3, 250, 31);
        for (x, y) in &data[..200] {
            m.step(x, &[Some(*y), Some(*y * 0.8 + 0.5)], 1.0, 1.0);
        }
        assert!(!m.waits(0) && !m.waits(1), "{family:?}: still waiting");
        let probe = &data[201].0;
        let in_mem = m.predict(probe, 1.0);
        assert!(in_mem.pred.iter().all(|v| v.is_finite()), "{family:?}");
        let mut in_mem_ei = Vec::new();
        let mut in_mem_row_ei = Vec::new();
        assert!(m.error_inflation_into(&mut in_mem_ei));
        assert!(m.row_error_inflation_into(probe, 1.0, &mut in_mem_row_ei));

        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut restored = Glm::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(restored.work.l_valid.is_empty());
        assert!(!restored.work.read_factors.is_populated());

        let n0 = factors();
        let first = restored.predict(probe, 1.0);
        // Exactly 2 factorizations (one per target), not 4 (no double reading_at_ref).
        assert_eq!(factors(), n0 + 2, "{family:?}: first predict");
        assert!(restored.work.read_factors.is_populated());
        assert_eq!(bits(&first.pred), bits(&in_mem.pred), "{family:?}");
        assert_eq!(first.withheld, in_mem.withheld, "{family:?}");
        assert_eq!(se_bits(&first.extra), se_bits(&in_mem.extra), "{family:?}");

        for _ in 0..4 {
            let again = restored.predict(probe, 1.0);
            assert_eq!(factors(), n0 + 2, "{family:?}: cached predict reused");
            assert_eq!(bits(&again.pred), bits(&in_mem.pred), "{family:?}");
            assert_eq!(se_bits(&again.extra), se_bits(&in_mem.extra), "{family:?}");
        }
        let mut ei = Vec::new();
        let mut row_ei = Vec::new();
        assert!(restored.error_inflation_into(&mut ei));
        assert!(restored.row_error_inflation_into(probe, 1.0, &mut row_ei));
        assert_eq!(
            factors(),
            n0 + 2,
            "{family:?}: error_inflation reuses cache"
        );
        assert_eq!(bits(&ei), bits(&in_mem_ei), "{family:?}");
        assert_eq!(bits(&row_ei), bits(&in_mem_row_ei), "{family:?}");

        // A mutating step clears `read_factors`; subsequent reads reflect new state.
        let (xn, yn) = &data[205];
        m.step(xn, &[Some(*yn), Some(*yn * 0.8 + 0.5)], 1.0, 1.0);
        restored.step(xn, &[Some(*yn), Some(*yn * 0.8 + 0.5)], 1.0, 1.0);
        assert!(
            !restored.work.read_factors.is_populated(),
            "{family:?}: step clears read_factors"
        );
        restored.work.l_valid.fill(false);
        let n1 = factors();
        let after = restored.predict(probe, 1.0);
        let want = m.predict(probe, 1.0);
        assert_eq!(factors(), n1 + 2, "{family:?}: recomputes after step");
        assert_eq!(bits(&after.pred), bits(&want.pred), "{family:?}");
        assert_eq!(se_bits(&after.extra), se_bits(&want.extra), "{family:?}");
    }
}

/// `max_se = inf` lifts the limit on the standard error, not the need for
/// one: a fit whose `G + P` has no factor is withheld as without the
/// setting, and `emit_se_eta` adds a column and moves nothing else. Two
/// copies of a feature under a ridge below the rounding give such fits.
#[test]
fn an_infinite_max_se_still_withholds_a_fit_without_a_factor() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    for (family, var_power) in [
        (GlmFamily::Poisson, 0.0),
        (GlmFamily::Gamma, 0.0),
        (GlmFamily::Tweedie, 1.5),
    ] {
        // The Tweedie's targets are the Gamma's, which it takes.
        let at = match family {
            GlmFamily::Tweedie => GlmFamily::Gamma,
            f => f,
        };
        for (ridge, singular) in [(1e-16, true), (1e-3, false)] {
            let cfg = GlmCfg {
                var_power,
                decay: Decay::Halflife(50.0),
                standardize: Some(true),
                ridge,
                max_se: f64::INFINITY,
                emit_se_eta: false,
                ..cfg_of(family, 3, 0)
            };
            let mut m = Glm::new(cfg.clone()).unwrap();
            let mut with_se = Glm::new(GlmCfg {
                emit_se_eta: true,
                ..cfg
            })
            .unwrap();
            let mut withheld = 0;
            for (i, (x, y)) in stream_of(at, 3, 120, 47).iter().enumerate() {
                let x = [x[0], x[1], x[0]];
                let what = format!("{family:?} ridge={ridge} row {i}");
                let (p, q) = (m.predict(&x, 1.0), with_se.predict(&x, 1.0));
                assert_eq!(bits(&p.pred), bits(&q.pred), "{what}");
                assert_eq!(p.withheld, q.withheld, "{what}");
                let (a, b) = (
                    m.step(&x, &[Some(*y)], 1.0, 1.0),
                    with_se.step(&x, &[Some(*y)], 1.0, 1.0),
                );
                assert_eq!(bits(&a.pred), bits(&b.pred), "{what}");
                assert_eq!(a.withheld, b.withheld, "{what}");
                // NaN: a target past its start whose matrix has no factor.
                if m.reading_at_ref(0, &x, 0.0).is_some_and(f64::is_nan) {
                    assert_eq!(
                        m.predict(&x, 1.0).withheld,
                        crate::Reason::NotIdentified,
                        "{what}"
                    );
                    withheld += 1;
                }
            }
            assert_eq!(withheld > 0, singular, "{family:?} ridge={ridge}");
        }
    }
}

/// A read between rows is of the state as the last row left it: a model and
/// its saved copy predict the same after every row. The probability's gate
/// reads a factor before a row that no gate read has taken (the row before
/// taught nothing, this one is under `min_weight`), and where that row then
/// refits, the factor it read is of a fit that is gone.
#[test]
fn a_read_after_a_refit_is_of_the_refitted_state() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let mut refits = 0;
    for null_at in 12..30_usize {
        for min_weight in [3.0, 12.5, 15.5, 18.5, 200.0] {
            let mut m = Glm::new(GlmCfg {
                n_targets: 1,
                decay: Decay::Halflife(50.0),
                refit_rows: 20,
                standardize: Some(true),
                link: GlmLink::Logit,
                se_gate: GlmSeGate::Probability,
                emit_se_eta: true,
                min_weight,
                ..cfg_of(GlmFamily::Binomial, 1, 0)
            })
            .unwrap();
            let mut s = 5_u64;
            let data: Vec<(Vec<f64>, f64)> = (0..40)
                .map(|_| {
                    let x = normal(&mut s);
                    let p = 1.0 / (1.0 + (-1.2 * x).exp());
                    (vec![x], f64::from(lcg(&mut s) < p))
                })
                .collect();
            for (i, (x, y)) in data.iter().enumerate() {
                let before = m.beta[0].clone();
                m.step(x, &[(i != null_at).then_some(*y)], 1.0, 1.0);
                refits += usize::from(i == null_at + 1 && before != m.beta[0]);
                let copy = Glm::restore(&m.state()).unwrap();
                for (q, _) in &data[..6] {
                    let (a, b) = (m.predict(q, 1.0), copy.predict(q, 1.0));
                    let what = format!("null at {null_at}, min_weight {min_weight}, row {i}");
                    assert_eq!(bits(&a.pred), bits(&b.pred), "{what}");
                    assert_eq!(a.withheld, b.withheld, "{what}");
                    let (mut u, mut v) = (Vec::new(), Vec::new());
                    m.row_error_inflation_into(q, 1.0, &mut u);
                    copy.row_error_inflation_into(q, 1.0, &mut v);
                    assert_eq!(bits(&u), bits(&v), "{what}");
                }
            }
        }
    }
    assert!(refits > 0);
}

/// A saved dispersion where the family's is 1, or where no gate reads one,
/// is refused.
#[test]
fn a_saved_dispersion_that_no_gate_reads_is_refused() {
    // Families without estimated dispersion (e.g. Poisson) and un-gated Gamma
    // states must still reject non-empty saved dispersion buffers.
    for mut bad_cfg in [
        GlmCfg {
            standardize: Some(true),
            max_se: f64::INFINITY,
            ..cfg_of(GlmFamily::Poisson, 2, 0)
        },
        GlmCfg {
            standardize: Some(false),
            max_se: f64::INFINITY,
            ..cfg_of(GlmFamily::Gamma, 2, 0)
        },
    ] {
        bad_cfg.emit_se_eta = false;
        let m = Glm::new(bad_cfg.clone()).unwrap();
        let mut st = m.state();
        if let crate::ModelState::Glm(ref mut g) = st.model {
            g.dispersion = vec![0.0; DISPERSION_SUMS];
        }
        assert!(
            Glm::restore(&st).is_err(),
            "{:?} standardize={:?}: unexpected dispersion must be refused",
            bad_cfg.family,
            bad_cfg.standardize
        );
    }
}
