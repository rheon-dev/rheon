//! What a row tells its target's level, the residuals kept for the read of
//! it, and what a state loaded again keeps of the rows' squared weights.

use super::*;
use crate::OnlineModel;

fn cfg(refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(60.0),
        loss: RobustLoss::Quantile { tau: 0.8 },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// `n` rows of `y = 1 + 2x₀ − x₁` plus a skewed noise at unequal weights, and
/// what was fed.
fn learned(refit_rows: u32, n: usize) -> (Robust, Vec<([f64; 2], f64)>) {
    let mut m = Robust::new(cfg(refit_rows)).unwrap();
    let mut s = 11u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut fed = Vec::new();
    for _ in 0..n {
        let x = [2.0 * u() - 1.0, 3.0 * u()];
        let y = 1.0 + 2.0 * x[0] - x[1] - u().ln();
        m.step(&x, &[Some(y)], 1.0, 0.25 + 2.0 * u());
        fed.push((x, y));
    }
    (m, fed)
}

/// A row whose residual is the level it was served at is no evidence against
/// that level: with one row in five past the quantile at the mirrored rank, as
/// many as the rows held say, they stay, each of its weight. With none there
/// the rows held are not those the new ones are drawn as, wherever the level
/// is, and are let go. So are they with rows all 5 over it.
#[test]
fn rows_on_the_level_served_keep_the_rows_and_rows_over_it_let_them_go() {
    let (m, _) = learned(0, 300);
    let at = |resid: f64, far: bool| {
        let mut m = m.clone();
        let before = m.level[0].held();
        for i in 0..200 {
            let r = if far && i % 5 == 4 {
                -10.0 - f64::from(i)
            } else {
                resid
            };
            m.level_learns(0, (r, 1.0), 1.0, None, Some(&Serving::Level(5.0)));
        }
        (m.level[0].held() - before, before)
    };
    let (kept, _) = at(5.0, true);
    assert!((kept - 200.0).abs() < 1e-9, "{kept}");
    for resid in [5.0, 10.0] {
        let (left, before) = at(resid, false);
        assert!(left < 200.0 - 0.5 * before, "{resid}: {left} of {before}");
    }
}

/// The residuals kept for the next read are those of the rows the refit holds,
/// at the fit that stands: `y − b₀ − b₁x₀ − b₂x₁`.
#[test]
fn the_residuals_of_the_rows_held_are_kept() {
    let (mut m, fed) = learned(100_000, 120);
    m.scratch.residuals.clear();
    m.hold_residuals();
    let b = m.beta.as_ref().expect("a fit")[0].clone();
    let rows = m.refit[0].rows(2);
    let held = m.scratch.residuals[0].of(&rows, &b).expect("kept");
    assert_eq!(held.len(), fed.len());
    for (r, (x, y)) in held.iter().zip(&fed) {
        let want = y - b[0] - b[1] * x[0] - b[2] * x[1];
        assert!((r - want).abs() < 1e-12, "{r} against {want}");
    }
}

/// A state saved and loaded keeps the squared weights it saved, to the bit:
/// they are not worked out again from the sums an older state has.
#[test]
fn a_loaded_state_keeps_its_squared_weights() {
    let (m, _) = learned(0, 300);
    let loaded = Robust::restore(&m.state()).unwrap();
    assert_eq!(loaded.vsq[0].to_bits(), m.vsq[0].to_bits());
}

/// A state saved before the squared weights were counted has neither sum, and
/// loads with neither: its rows are read by their count.
#[test]
fn a_state_without_squared_weights_loads_and_counts_its_rows() {
    let (m, _) = learned(0, 100);
    let mut st = m.state();
    let crate::ModelState::Robust(r) = &mut st.model else {
        unreachable!()
    };
    r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, r.cfg.n_targets);
    r.iqr.clear();
    r.level.clear();
    r.wsq.clear();
    r.vsq.clear();
    r.wband.clear();
    st.schema_version = 72;
    let old = Robust::restore(&st).unwrap();
    assert!(old.wsq.is_empty() && old.vsq.is_empty());
    let (counted, kish) = old.counts(0, 1.0);
    assert_eq!((counted, kish), (old.nobs[0], old.nobs[0]));
}

/// A solve that moves the fit moves the level's rows by what it moved at the
/// features' centre, `Δb₀ + Δb₁x̄₀ + Δb₂x̄₁`: held beside the sketch while
/// within the residuals' median absolute deviation, `0.6745 s`, and folded
/// into it past that.
#[test]
fn a_move_of_the_fit_moves_the_level_by_its_move_at_the_centre() {
    let (m, _) = learned(0, 300);
    let s = m.residual_scale(0).expect("a scale");
    let mad = s * 0.674_489_750_196_081_7;
    let mean = [0, 1].map(|i| m.level[0].centre().mean(i));
    assert!(mean[1] > 1.0);
    for by in [0.5 * s, s, -s, 3.0 * s] {
        let mut m = m.clone();
        // The move is `by`, a third of it from each coefficient.
        let from = m.beta.as_ref().expect("a fit")[0].clone();
        let step = [by / 3.0, by / 3.0 / mean[0], by / 3.0 / mean[1]];
        let back: Vec<f64> = from.iter().zip(step).map(|(b, d)| b - d).collect();
        let moved =
            (from[0] - back[0]) + (from[1] - back[1]) * mean[0] + (from[2] - back[2]) * mean[1];
        assert!((moved - by).abs() < 1e-9 * s);
        m.scratch.beta = vec![back];
        let mut want = m.level[0].clone();
        want.follow(moved, Some(mad));
        m.level_follows(0);
        assert!(m.level[0] == want, "{by}");
    }
}

/// A target whose level is read from the rows its refit holds keeps them, and
/// a move of the fit is nothing to its store.
#[test]
fn a_move_of_the_fit_leaves_a_store_that_is_not_read() {
    let (mut m, _) = learned(100_000, 120);
    let before = m.level[0].clone();
    let from = m.beta.as_ref().expect("a fit")[0].clone();
    m.scratch.beta = vec![from.iter().map(|b| b - 5.0).collect()];
    m.level_follows(0);
    assert!(m.level[0] == before);
}

/// The lower weighted median of `(value, weight)` pairs.
fn median(mut v: Vec<(f64, f64)>) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * v.iter().map(|p| p.1).sum::<f64>();
    let mut up_to = 0.0;
    for (value, w) in v {
        up_to += w;
        if up_to >= half {
            return value;
        }
    }
    unreachable!()
}

/// A state of 2.2.0, saved before the signed residuals and the stores, its
/// refit still to come: the sizes `|e|` it holds take the signs of the rows'
/// residuals at the fit that stands, so the scale is about their centre, and
/// the features' means start from its band's, where it has no others.
#[test]
fn an_older_state_signs_its_sizes_at_the_standing_fit_and_keeps_the_bands_centre() {
    let half_life: f64 = 60.0;
    let lam = 0.5f64.powf(1.0 / half_life);
    for intercept in [true, false] {
        let mut c = cfg(100_000);
        c.fit_intercept = intercept;
        let mut m = Robust::new(c).unwrap();
        let mut s = 29u64;
        let mut u = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        // Each row's features, target, weight and the size of its one-pass
        // residual, `None` where no fit stood to score it.
        let mut fed: Vec<([f64; 2], f64, f64, Option<f64>)> = Vec::new();
        for _ in 0..200 {
            let x = [2.0 * u() - 1.0, 3.0 * u()];
            let y = 1.0 + 2.0 * x[0] - x[1] - u().ln();
            let w = 0.25 + 2.0 * u();
            let size = m.beta.as_ref().map(|b| {
                let b = &b[0];
                let fit = if intercept {
                    b[0] + b[1] * x[0] + b[2] * x[1]
                } else {
                    b[0] * x[0] + b[1] * x[1]
                };
                (y - fit).abs()
            });
            m.step(&x, &[Some(y)], 1.0, w);
            fed.push((x, y, w, size.filter(|e| e.is_finite())));
        }
        let mut st = m.state();
        let crate::ModelState::Robust(r) = &mut st.model else {
            unreachable!()
        };
        r.refit.iter_mut().for_each(|b| b.as_sizes(2));
        r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, 1);
        r.iqr.clear();
        r.level.clear();
        r.vsq.clear();
        r.wband.clear();
        st.schema_version = 75;
        let old = Robust::restore(&st).unwrap();

        let off = usize::from(intercept);
        for i in 0..2 {
            assert_eq!(
                old.level[0].centre().mean(i).to_bits(),
                m.cov[0].mean(i + off).to_bits(),
                "{intercept}: {i}"
            );
        }

        let b = &old.beta.as_ref().expect("a fit")[0];
        let signed: Vec<(f64, f64)> = fed
            .iter()
            .enumerate()
            .filter_map(|(i, (x, y, w, size))| {
                let fit = if intercept {
                    b[0] + b[1] * x[0] + b[2] * x[1]
                } else {
                    b[0] * x[0] + b[1] * x[1]
                };
                let aged = w * lam.powi((fed.len() - 1 - i) as i32);
                size.map(|e| (e.copysign(y - fit), aged))
            })
            .collect();
        let centre = median(signed.clone());
        let mad = median(signed.iter().map(|p| ((p.0 - centre).abs(), p.1)).collect());
        let want = mad / 0.674_489_750_196_081_7;
        let got = old.residual_scale(0).expect("a scale");
        assert!(
            (got - want).abs() <= 0.03 * want,
            "{intercept}: {got} against {want}"
        );
    }
}

/// Only a quantile fit whose scale is its residuals' MAD reads a level: an
/// older state of `huber`, or of a quantile fit on the RMS, loads with no
/// store.
#[test]
fn an_older_state_of_a_fit_that_reads_no_level_gets_no_store() {
    for (loss, huber_scale) in [
        (RobustLoss::Huber { delta: 1.5 }, HuberScale::Mad),
        (RobustLoss::Quantile { tau: 0.8 }, HuberScale::Rms),
    ] {
        let mut c = cfg(0);
        (c.loss, c.huber_scale) = (loss, huber_scale);
        let mut m = Robust::new(c).unwrap();
        for i in 0..40 {
            let x = [f64::from(i % 7) - 3.0, f64::from(i % 5)];
            m.step(&x, &[Some(x[0] - x[1] + f64::from(i % 3))], 1.0, 1.0);
        }
        let mut st = m.state();
        let crate::ModelState::Robust(r) = &mut st.model else {
            unreachable!()
        };
        r.iqr.clear();
        r.level.clear();
        r.vsq.clear();
        r.wband.clear();
        st.schema_version = 75;
        let old = Robust::restore(&st).unwrap();
        assert!(old.level.is_empty(), "{loss:?} {huber_scale:?}");
    }
}

/// A store's centre holds one `f64` a feature, which the state's size counts.
#[test]
fn a_centre_holds_a_mean_for_each_feature() {
    let (m, _) = learned(0, 3);
    assert_eq!(m.level[0].centre().held_bytes(), 2 * 8);
}

/// Restored quantile models cache `Robust::level(j)` across immutable `predict`
/// and `coefficients` reads in both the open-refit (`held_level`) and closed
/// (`LevelStore::level`) phases, match in-memory reads to the bit, and clear
/// cleanly on `step` and `refit_give_up`.
#[test]
fn quantile_load_predict_caches_level_and_clears_on_step_and_give_up() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let computes = || super::LEVEL_COMPUTES.with(std::cell::Cell::get);
    let probe = [0.6, -0.4];

    for (label, refit_rows, n_train, expect_reads_rows) in [
        ("held_rows", 100_000, 120, true),
        ("level_store", 0, 260, false),
    ] {
        let (m, _) = learned(refit_rows, n_train);
        assert_eq!(m.level_reads_rows(0), expect_reads_rows, "{label}");
        let in_mem = m.predict(&probe, 1.0);
        assert!(in_mem.pred[0].is_finite(), "{label}");
        let in_mem_coef = m.coefficients().unwrap()[0].clone();

        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut restored = Robust::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(!restored.level_cache.is_populated(), "{label}");

        let n0 = computes();
        let first = restored.predict(&probe, 1.0);
        assert_eq!(
            computes(),
            n0 + 1,
            "{label}: first predict computes level once"
        );
        assert!(restored.level_cache.is_populated(), "{label}");
        assert_eq!(bits(&first.pred), bits(&in_mem.pred), "{label}");

        for _ in 0..4 {
            let again = restored.predict(&probe, 1.0);
            assert_eq!(
                computes(),
                n0 + 1,
                "{label}: subsequent predict reuses cache"
            );
            assert_eq!(bits(&again.pred), bits(&in_mem.pred), "{label}");
        }
        let coef = restored.coefficients().unwrap()[0].clone();
        assert_eq!(
            computes(),
            n0 + 1,
            "{label}: coefficients reuses cached level"
        );
        assert_eq!(bits(&coef), bits(&in_mem_coef), "{label}");

        // `step` invalidates `level_cache`.
        let mut m_stepped = m.clone();
        m_stepped.step(&[1.1, -0.8], &[Some(3.5)], 1.0, 1.0);
        restored.step(&[1.1, -0.8], &[Some(3.5)], 1.0, 1.0);
        assert!(
            !restored.level_cache.is_populated(),
            "{label}: cleared on step"
        );
        let n1 = computes();
        let after = restored.predict(&probe, 1.0);
        assert_eq!(computes(), n1 + 1, "{label}: recomputes after step");
        let want_after = m_stepped.predict(&probe, 1.0);
        assert_eq!(bits(&after.pred), bits(&want_after.pred), "{label}");

        // `refit_give_up` invalidates `level_cache` when switching from held rows to store.
        if expect_reads_rows {
            let mut m_given = m_stepped.clone();
            assert!(restored.level_cache.is_populated(), "{label}");
            m_given.refit_give_up();
            restored.refit_give_up();
            assert!(
                !restored.level_cache.is_populated(),
                "{label}: cleared on refit_give_up"
            );
            let n2 = computes();
            let given = restored.predict(&probe, 1.0);
            assert_eq!(
                computes(),
                n2 + 1,
                "{label}: recomputes after refit_give_up"
            );
            let want_given = m_given.predict(&probe, 1.0);
            assert_eq!(bits(&given.pred), bits(&want_given.pred), "{label}");
        }
    }
}
