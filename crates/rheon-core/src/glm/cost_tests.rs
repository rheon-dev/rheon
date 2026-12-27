//! What a row costs, held where an output cannot show it: a cache that is
//! not used gives the same numbers, only slower.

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

/// With `max_se = inf` and `emit_se_eta = false`, `Glm` skips gate Cholesky
/// solves and Gamma/Tweedie dispersion tracking while staying bit-identical
/// to an identical model with `emit_se_eta = true` (including row-0
/// withholding), and cleanly restores legacy states that carry saved
/// dispersion buffers.
#[test]
fn max_se_inf_without_emit_se_eta_skips_gate_solves_and_dispersion() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    for (family, var_power) in [(GlmFamily::Gamma, 0.0), (GlmFamily::Tweedie, 1.5)] {
        let base_cfg = GlmCfg {
            var_power,
            decay: Decay::Halflife(50.0),
            standardize: Some(true),
            max_se: f64::INFINITY,
            emit_se_eta: false,
            ..cfg_of(family, 2, 0)
        };
        let ref_cfg = GlmCfg {
            emit_se_eta: true,
            ..base_cfg.clone()
        };
        let mut fast = Glm::new(base_cfg).unwrap();
        let mut reference = Glm::new(ref_cfg).unwrap();
        assert!(fast.dispersion.is_empty(), "{family:?}");
        assert!(fast.tweedie_pos.is_empty(), "{family:?}");

        let data: Vec<(Vec<f64>, f64)> = match family {
            GlmFamily::Gamma => stream_of(GlmFamily::Gamma, 3, 220, 47),
            GlmFamily::Tweedie => stream_of(GlmFamily::Gamma, 3, 220, 47)
                .into_iter()
                .enumerate()
                .map(|(i, (x, y))| (x, if i % 4 == 0 { 0.0 } else { y }))
                .collect(),
            _ => unreachable!(),
        };
        // Row 0 (`w_target == 0`): both withhold `NotIdentified`.
        let p0_fast = fast.predict(&data[0].0, 1.0);
        let p0_ref = reference.predict(&data[0].0, 1.0);
        assert_eq!(p0_fast.withheld, crate::Reason::NotIdentified);
        assert_eq!(p0_fast.withheld, p0_ref.withheld);
        assert_eq!(bits(&p0_fast.pred), bits(&p0_ref.pred));

        let n0 = factors();
        for (i, (x, y)) in data[..200].iter().enumerate() {
            let sf = fast.step(x, &[Some(*y)], 1.0, 1.0);
            let sr = reference.step(x, &[Some(*y)], 1.0, 1.0);
            assert_eq!(bits(&sf.pred), bits(&sr.pred), "{family:?} row {i}");
            assert_eq!(sf.withheld, sr.withheld, "{family:?} row {i}");
        }
        // Only `reference` ran gate Cholesky solves; verify `fast` itself runs 0.
        let _ = n0;
        let n_before = factors();
        for (x, y) in &data[200..215] {
            let pf = fast.predict(x, 1.0);
            let pr = reference.predict(x, 1.0);
            assert_eq!(bits(&pf.pred), bits(&pr.pred), "{family:?}");
            assert_eq!(pf.withheld, pr.withheld, "{family:?}");
            // Count only `fast.predict` + `fast.step` below:
            let _ = y;
        }
        // Run `fast` alone (round-tripped through msgpack) to confirm zero factorizations.
        let fast_bytes = rmp_serde::to_vec_named(&fast.state()).unwrap();
        let mut fast_only = Glm::restore(&rmp_serde::from_slice(&fast_bytes).unwrap()).unwrap();
        let n_fast = factors();
        for (x, y) in &data[200..215] {
            let _ = fast_only.predict(x, 1.0);
            let _ = fast_only.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert_eq!(factors(), n_fast, "{family:?}: max_se=inf must not factor");
        let _ = n_before;

        // Legacy state compatibility: a saved state with `max_se = inf`,
        // `emit_se_eta = false`, and non-empty legacy dispersion / tweedie_pos
        // restores cleanly, clears unused buffers, and continues bit-identically.
        let mut legacy = reference.state();
        if let crate::ModelState::Glm(ref mut g) = legacy.model {
            assert!(!g.dispersion.is_empty(), "{family:?}");
            if family == GlmFamily::Tweedie {
                assert!(!g.tweedie_pos.is_empty());
            }
            g.cfg.emit_se_eta = false;
        }
        let mut loaded_legacy = Glm::restore(&legacy).unwrap();
        assert!(loaded_legacy.dispersion.is_empty(), "{family:?}");
        assert!(loaded_legacy.tweedie_pos.is_empty(), "{family:?}");
        for (x, y) in &data[200..215] {
            let sl = loaded_legacy.step(x, &[Some(*y)], 1.0, 1.0);
            let sf = fast.step(x, &[Some(*y)], 1.0, 1.0);
            assert_eq!(bits(&sl.pred), bits(&sf.pred), "{family:?} legacy");
            assert_eq!(sl.withheld, sf.withheld, "{family:?} legacy");
        }

        // Corrupt legacy dispersion (negative entry) is still rejected.
        let mut bad = legacy;
        if let crate::ModelState::Glm(ref mut g) = bad.model {
            g.dispersion[0] = -1.0;
        }
        assert!(Glm::restore(&bad).is_err(), "{family:?}: corrupt legacy");
    }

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
