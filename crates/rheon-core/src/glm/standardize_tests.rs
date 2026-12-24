//! `glm`'s `standardize` (docs/PLAN.md task 607): the penalty's diagonal
//! under each of its three forms, read after every row against the
//! features' weighted moments written longhand, decay and weights
//! included; a feature constant for a stretch, on both sides of the row it
//! first varies; and a state of each form continuing to the bit.

use super::tests::{cfg_of, stream_of};
use super::*;

fn cfg(standardize: Option<bool>) -> GlmCfg {
    GlmCfg {
        decay: Decay::Lam(0.99),
        ridge: 1.5,
        standardize,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    }
}

/// The rows: the study's two features, the second at 4 plus its draw, and
/// constant at 4 over the first `flat` rows; weights from 0.5 to 1.5.
fn rows(flat: usize) -> Vec<(Vec<f64>, f64, f64)> {
    stream_of(GlmFamily::Poisson, 3, 200, 31)
        .into_iter()
        .enumerate()
        .map(|(t, (x, y))| {
            let x1 = if t < flat { 4.0 } else { 4.0 + x[1] };
            (vec![x[0], x1], y, 0.5 + (t % 3) as f64 * 0.5)
        })
        .collect()
}

/// After every row, each slope's penalty is `R m` (`R` pseudo-rows of the
/// rows' mean weight `m = Σ λ^age w / Σ λ^age`, PLAN 788) times its
/// feature's spread about its weighted mean (`True`), its weighted mean
/// square (`None`) or 1 (`False`), the moments decayed by `lam` a row,
/// written longhand: within 1e-12. Under `True`, a feature constant so far has a
/// spread of exactly 0 and takes `R` itself, to the row before it varies;
/// from the row it varies on, its spread.
#[test]
fn the_penalty_reads_the_moments_its_form_names() {
    let flat = 40;
    for standardize in [Some(true), None, Some(false)] {
        let mut m = Glm::new(cfg(standardize)).unwrap();
        let (mut w, mut s1, mut s2) = (0.0, [0.0; 2], [0.0; 2]);
        let (mut q, mut d) = (0.0, 0.0);
        for (t, (x, y, wt)) in rows(flat).iter().enumerate() {
            let m_square = m.x_square.clone();
            m.step(x, &[Some(*y)], 1.0, *wt);
            // A history of less than the row and of less than one row of
            // the mean weight, once it has shown a moment to keep, enters
            // the moments at the row's weight.
            let mut kept = 0.99 * w;
            if kept < *wt && kept < d / q && m_square.iter().any(|&s| s > 0.0) {
                kept = *wt;
            }
            let share = if w > 0.0 { kept / w } else { 0.0 };
            w = kept + wt;
            q = 0.99 * q + f64::from(*wt > 0.0);
            d = 0.99 * d + wt;
            let r = 1.5 * d / q;
            for i in 0..2 {
                s1[i] = share * s1[i] + wt * x[i];
                s2[i] = share * s2[i] + wt * x[i] * x[i];
            }
            let mut pen = Vec::new();
            penalties_into(&m.cfg, m.ridge_now(0), &m.x_square[..2], &mut pen);
            for i in 0..2 {
                let (mean, square) = (s1[i] / w, s2[i] / w);
                let want = match standardize {
                    Some(false) => r,
                    None => r * square,
                    Some(true) if i == 1 && t < flat => {
                        assert_eq!(m.x_square[1], 0.0, "row {t}: a constant's spread");
                        r
                    }
                    // A single row, or every row alike so far, has no
                    // spread: the unit penalty, the longhand's spread 0 to
                    // its rounding.
                    Some(true) if m.x_square[i] == 0.0 => {
                        let spread = square - mean * mean;
                        assert!(spread.abs() <= 1e-12 * square, "row {t}: {spread}");
                        r
                    }
                    Some(true) => r * (square - mean * mean),
                };
                let got = pen[i + 1];
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1e-3),
                    "{standardize:?}, row {t}, feature {i}: {got} against {want}"
                );
            }
        }
    }
}

/// Each form saved and loaded mid-stream continues to the bit, and only
/// `True` beside an intercept keeps the features' means.
#[test]
fn each_form_continues_to_the_bit() {
    let data = rows(20);
    for standardize in [Some(true), None, Some(false)] {
        let mut a = Glm::new(cfg(standardize)).unwrap();
        assert_eq!(a.x_mean.is_empty(), standardize != Some(true));
        for (x, y, w) in &data[..90] {
            a.step(x, &[Some(*y)], 1.0, *w);
        }
        let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
        let mut b = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
        for (x, y, w) in &data[90..] {
            let (p, q) = (
                a.step(x, &[Some(*y)], 1.0, *w),
                b.step(x, &[Some(*y)], 1.0, *w),
            );
            assert_eq!(p.pred[0].to_bits(), q.pred[0].to_bits(), "{standardize:?}");
        }
        let mut bad = a.clone();
        if standardize == Some(true) {
            bad.x_mean.pop();
        } else {
            bad.x_mean.push(0.0);
        }
        assert!(Glm::restore(&bad.state()).is_err(), "{standardize:?}");
    }
}

/// Under `standardize = true` beside an intercept, `rescale` re-solves
/// `(λG + P') β' = (λG + P) β` with the intercept unheld whenever `G₀₀` keeps
/// normal precision: a tiny early two-row spread unwinds cleanly once a wider
/// row arrives, keeping the one-pass recursion shift-invariant across `10⁴`
/// spreads and falling back to holding the intercept by `R` once `G₀₀` decays
/// below `RESCALE_MIN_G00`.
#[test]
fn unheld_rescale_unwinds_early_small_spread_and_is_shift_invariant() {
    let base_cfg = GlmCfg {
        decay: Decay::Halflife(50.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let mut m = Glm::new(base_cfg.clone()).unwrap();
    // Two rows with tiny spread in `x1` (`Δ = 0.027`, variance `1.8e-4`), then
    // a wide row (`x1 = -0.30`) and calm rows: without an unheld intercept in
    // `rescale`, row 2's jump anchored `β₀` near `+13` and poisoned `G` for
    // dozens of rows (`pred > 7,000`).
    let early: &[([f64; 2], f64)] = &[
        ([-0.68, 0.8461], 0.0),
        ([-0.92, 0.8191], 2.0),
        ([1.22, -0.2984], 4.0),
        ([-1.14, 1.3806], 6.0),
        ([1.41, -0.5859], 0.0),
        ([-0.89, 1.8551], 2.0),
        ([0.15, 0.40], 2.0),
        ([0.30, -0.20], 3.0),
        ([-0.40, 0.60], 1.0),
        ([0.80, -0.10], 4.0),
    ];
    for (t, (x, y)) in early.iter().enumerate() {
        let s = m.step(x, &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        if t == 5 {
            // Row 5 jumps to a new `x1` high (`1.8551`) with `s² ≈ 2.15 > 1`
            // against exact penalized IRLS, so the SE gate withholds it as
            // `NotIdentified` while still learning it.
            assert!(
                s.pred[0].is_nan() && s.withheld == crate::Reason::NotIdentified,
                "row 5 should be withheld (s² > 1): {s:?}"
            );
        } else if t >= 6 {
            assert!(
                s.pred[0].is_finite() && s.pred[0] < 50.0,
                "row {t}: early small spread poisoned fit: pred={}",
                s.pred[0]
            );
        }
    }

    // Shift invariance of the one-pass recursion under `standardize = true`:
    // shifting a feature by `10⁴` spreads leaves predictions invariant.
    let data = stream_of(GlmFamily::Poisson, 3, 400, 19);
    let mut a = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 2.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 100)
    })
    .unwrap();
    let mut b = a.clone();
    for (t, (x, y)) in data.iter().enumerate() {
        let d = if t == 0 { 0.0 } else { 1.0 };
        let pa = a.step(&x[..2], &[Some(*y)], d, 1.0);
        let pb = b.step(&[x[0] + 1e4, x[1]], &[Some(*y)], d, 1.0);
        if t >= 120 {
            let rel = (pa.pred[0] - pb.pred[0]).abs() / pa.pred[0].abs().max(1.0);
            assert!(
                rel < 1e-7,
                "row {t}: shift drift {rel} ({} vs {})",
                pa.pred[0],
                pb.pred[0]
            );
        }
    }

    // Subnormal `G₀₀` fallback: after extreme decay takes `G₀₀` below
    // `RESCALE_MIN_G00`, a teaching row that moves the spread still solves
    // cleanly by holding the intercept with `R`.
    let mut decayed = Glm::new(GlmCfg {
        decay: Decay::Halflife(1.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
    .unlevelled();
    decayed.step(&[0.1, 0.2], &[Some(2.0)], 0.0, 1.0);
    decayed.step(&[0.2, 0.21], &[Some(3.0)], 1.0, 1.0);
    // 1,000 half-lives decays `G₀₀` to ~1e-301 < `RESCALE_MIN_G00` (~1e-292).
    let s = decayed.step(&[5.0, -3.0], &[Some(4.0)], 1000.0, 1.0);
    assert_eq!(decayed.solve_failures, 0);
    assert!(decayed.beta[0].iter().all(|v| v.is_finite()));
    assert!(s.pred[0].is_nan() || s.pred[0].is_finite());
}

/// The prediction variance-inflation gate (`W̄ · x̃' A G A x̃ ≤ 4`):
/// - withholds an early query row far outside the observed feature spread as
///   `Reason::NotIdentified`, matching `predict_reported` and a saved/restored
///   copy to the bit, while still learning the row so the next query recovers;
/// - does NOT falsely withhold a constant-then-varying feature (the penalty
///   holds the unseen slope at 0, so `v = q − Σ P a²` stays near `1/n`);
/// - preserves `Reason::OutsideLinkRange` when a well-identified fit exceeds
///   `ETA_CLIP`;
/// - gates each target independently when one target is identified and another
///   is extrapolated.
#[test]
fn variance_inflation_gate_withholds_extrapolation_and_preserves_valid_rows() {
    // 1. Extrapolated early query: withheld as `NotIdentified`, matches
    // `predict_reported` and saved/restored copy, then learned.
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    for (t, (x, y)) in [
        ([0.20, 0.609], 1.0),
        ([-0.30, 0.562], 4.0),
        ([0.10, 0.610], 2.0),
    ]
    .iter()
    .enumerate()
    {
        m.step(x, &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let far_x = [0.15, -1.909];
    let saved = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut restored = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
    let pred_live = m.predict_reported(&far_x, &[Some(2.0)], 1.0);
    let pred_restored = restored.predict_reported(&far_x, &[Some(2.0)], 1.0);
    assert!(pred_live.pred[0].is_nan());
    assert_eq!(pred_live.withheld, crate::Reason::NotIdentified);
    assert_eq!(pred_restored.withheld, crate::Reason::NotIdentified);
    assert!(pred_restored.pred[0].is_nan());

    let step_live = m.step(&far_x, &[Some(2.0)], 1.0, 1.0);
    let step_restored = restored.step(&far_x, &[Some(2.0)], 1.0, 1.0);
    assert!(step_live.pred[0].is_nan());
    assert_eq!(step_live.withheld, crate::Reason::NotIdentified);
    assert!(step_restored.pred[0].is_nan());
    assert_eq!(step_restored.withheld, crate::Reason::NotIdentified);

    // Having learned the far row, querying the same location is now identified.
    let after_live = m.step(&far_x, &[Some(2.0)], 1.0, 1.0);
    let after_restored = restored.step(&far_x, &[Some(2.0)], 1.0, 1.0);
    assert!(after_live.pred[0].is_finite());
    assert_eq!(after_live.withheld, crate::Reason::None);
    assert_eq!(
        after_live.pred[0].to_bits(),
        after_restored.pred[0].to_bits()
    );

    // 2. Constant-then-varying feature (`A` form, PLAN 693): after 25 rows with
    // `x1 == 3.0`, querying at the seen value `x1 = 3.0` is served, while the
    // first jump to `x1 = 100.0` carries prior variance `97² / R ≈ 9,409 > 1`
    // and is withheld as `NotIdentified`; the row is still learned so a repeat
    // query at `x1 = 100.0` is served.
    let mut flat = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
    .unlevelled();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 25, 11).iter().enumerate() {
        flat.step(
            &[x[0], 3.0],
            &[Some(*y)],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let at_seen = flat.predict_reported(&[0.0, 3.0], &[None], 1.0);
    assert!(
        at_seen.pred[0].is_finite() && at_seen.withheld == crate::Reason::None,
        "seen constant value falsely withheld: {at_seen:?}"
    );
    let jump = flat.step(&[0.0, 100.0], &[Some(2.0)], 1.0, 1.0);
    assert!(
        jump.pred[0].is_nan() && jump.withheld == crate::Reason::NotIdentified,
        "first jump of flat feature (s² ≈ 9409) should be withheld: {jump:?}"
    );
    let after_jump = flat.predict_reported(&[0.0, 100.0], &[None], 1.0);
    assert!(
        after_jump.pred[0].is_finite() && after_jump.withheld == crate::Reason::None,
        "after learning the jump, repeat query should be served: {after_jump:?}"
    );

    // 3. Well-identified fit past `ETA_CLIP` preserves `OutsideLinkRange`.
    let mut big = Glm::new(GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Gamma, 2, 20)
    })
    .unwrap();
    for (t, (x, _)) in stream_of(GlmFamily::Gamma, 3, 25, 13).iter().enumerate() {
        big.step(&x[..2], &[Some(1e14)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let clipped = big.step(&[0.0, 0.0], &[Some(1e14)], 1.0, 1.0);
    assert!(clipped.pred[0].is_nan());
    assert_eq!(clipped.withheld, crate::Reason::OutsideLinkRange);

    // 4. Multi-target independence: target 0 sees wide spread (identified),
    // target 1 sees only two tight rows (withheld on far query).
    let mut multi = Glm::new(GlmCfg {
        n_targets: 2,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 15, 7).iter().enumerate() {
        multi.step(
            &x[..2],
            &[Some(*y), None],
            if t == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    multi.step(&[0.1, 0.609], &[Some(2.0), Some(1.0)], 1.0, 1.0);
    multi.step(&[-0.1, 0.591], &[Some(2.0), Some(4.0)], 1.0, 1.0);
    let mt = multi.step(&[0.0, -2.5], &[Some(2.0), Some(2.0)], 1.0, 1.0);
    assert!(mt.pred[0].is_finite(), "target 0 should stay finite");
    assert!(mt.pred[1].is_nan(), "target 1 should be withheld");
    assert_eq!(mt.withheld, crate::Reason::NotIdentified);
}

/// On a solve schedule under decay and `standardize = true`, the variance-
/// inflation gate uses the co-decayed ratio `G₀₀ / w_target` against the held
/// factor: heavy decay across zero-weight rows does not falsely withhold an
/// in-distribution query, while an extrapolated query is still withheld, and
/// `cadence_solve` keeps shift invariance.
#[test]
fn cadence_under_decay_gates_and_rescales_cleanly() {
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(10.0),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        solve_every: Some(100.0),
        max_rows_between_solves: Some(100),
        ..cfg_of(GlmFamily::Poisson, 2, 16)
    })
    .unwrap();
    let data = stream_of(GlmFamily::Poisson, 3, 40, 23);
    for (t, (x, y)) in data.iter().enumerate() {
        m.step(&x[..2], &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    // 80 zero-weight rows decay `G₀₀` and `w_target` together by `2^-8`:
    // an in-distribution point must remain identified (not inflated by `2^8`).
    for _ in 0..80 {
        let s = m.step(&[0.1, -0.1], &[None], 1.0, 0.0);
        assert!(
            s.pred[0].is_finite(),
            "falsely withheld under cadence decay: {s:?}"
        );
        assert_eq!(s.withheld, crate::Reason::None);
    }
    let far = m.predict_reported(&[100.0, 100.0], &[None], 1.0);
    let far_step = m.step(&[100.0, 100.0], &[None], 1.0, 0.0);
    assert!(far.pred[0].is_nan() && far_step.pred[0].is_nan());
    assert_eq!(far.withheld, crate::Reason::NotIdentified);
    assert_eq!(far_step.withheld, crate::Reason::NotIdentified);

    // Shift invariance of `cadence_solve` under `standardize = true`.
    let make = || {
        Glm::new(GlmCfg {
            decay: Decay::Halflife(f64::INFINITY),
            ridge: 2.0,
            min_weight: 0.0,
            standardize: Some(true),
            solve_every: Some(15.0),
            max_rows_between_solves: Some(15),
            ..cfg_of(GlmFamily::Poisson, 2, 20)
        })
        .unwrap()
    };
    let (mut a, mut b) = (make(), make());
    for (t, (x, y)) in stream_of(GlmFamily::Poisson, 3, 120, 29).iter().enumerate() {
        let d = if t == 0 { 0.0 } else { 1.0 };
        let pa = a.step(&x[..2], &[Some(*y)], d, 1.0);
        let pb = b.step(&[x[0] + 1e3, x[1]], &[Some(*y)], d, 1.0);
        if t >= 40 {
            let rel = (pa.pred[0] - pb.pred[0]).abs() / pa.pred[0].abs().max(1.0);
            assert!(rel < 1e-8, "cadence row {t}: shift drift {rel}");
        }
    }
}
