//! `sgd`'s variant step once the fit is held in the caller's units (review
//! 584, M6-12): the `l1` step of scikit-learn and Tsuruoka et al., written
//! from their definitions in the row's standardized coordinates and mapped
//! by the row's own `m_i` and `s_i`, as the module docs map every step. The
//! scikit-learn comparisons run without `standardize`, so the mapped path
//! had only a smoke case.
//!
//! Each row's map -- `z`, `m_i`, `s_i` -- and the penalty state before it
//! (`u`, `q`) are read from the model; the step is computed here and the
//! model's coefficients after the row are held to it.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Under a constant rate with `l1` and `l2`, with and without an intercept,
/// the rate capped where its gain passes 1 (M6-1): each slope's
/// standardized `β_i = s_i b_i` shrunk by `max(0, 1 − lr·l2)` and stepped by
/// `−lr·clamp(d z_i w)` (the clip in units of the target's spread), then
/// cut by the target's cumulative penalty `u` (`lr·l1` added a step) less
/// its cut so far `q_i`; the intercept steps by `−lr·clamp(d w)` once the
/// level is settled; then
/// `b_i = β_i' / s_i` and `b_0 += Δβ_0 − Σ m_i Δb_i`.
#[test]
fn the_held_l1_step_is_the_definitions() {
    for fit_intercept in [true, false] {
        let (lr0, l1, l2, clip) = (0.3, 0.02, 0.05, 2.0);
        let off = usize::from(fit_intercept);
        let mut m = Sgd::new(SgdCfg {
            n_features: 2,
            n_targets: 1,
            fit_intercept,
            decay: Decay::Halflife(40.0),
            loss: SgdLoss::Squared,
            learning_rate: lr0,
            schedule: LearningRate::Constant,
            l2,
            min_weight: 0.0,
            clip_gradient: clip,
            constraint: None,
            standardize: true,
            strict_binary: false,
            huber_scale: crate::HuberScale::Rms,
            huber_scale_decay: None,
            refit_rows: 0,
            min_weight_holds_learning: false,
            target_spread: true,
            mad_anchor: false,
            refit_clock: None,
            max_state_bytes: None,
            average: false,
            invariant: false,
            l1,
            start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
            eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
        })
        .unwrap();
        let mut s = 31u64;
        let (mut checked, mut capped, mut cut) = (0usize, 0usize, 0usize);
        for i in 0..400 {
            let x = [3.0 + 2.0 * lcg(&mut s), -1.0 + 0.5 * lcg(&mut s)];
            let y = 1.0 + 0.02 * x[0] - 1.5 * x[1] + 0.2 * lcg(&mut s);
            let w = if i % 9 == 4 { 2.0 } else { 1.0 };
            if !m.warmup.switched() || m.level.first().is_some_and(|l| !l.done) {
                m.step(&x, &[Some(y)], 1.0, w);
                continue;
            }
            // The row's map, read as the step reads it.
            let sc = m.scaler.as_ref().unwrap();
            let lam = m.cfg.decay.factor(1.0);
            let (admit, floor) = m.warmup.read(sc.n_eff(), w);
            let (mut z, mut mean, mut scale) = (vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]);
            standardize_row(
                sc, off, &x, lam, admit, floor, &mut z, &mut mean, &mut scale,
            );
            let enet = m.extras.as_ref().unwrap().enet.as_ref().unwrap();
            let (u0, q0) = (enet.u[0][0], enet.q[0].clone());
            let b = m.beta[0].clone();
            let p = b[0] * f64::from(u8::from(fit_intercept))
                + (0..2).map(|f| b[off + f] * x[f]).sum::<f64>();
            let d = p - y;
            // The clip in units of the target's spread as the row arrives.
            let unit = m.unit(0);
            let clip = if unit > 0.0 {
                clip * unit
            } else {
                f64::INFINITY
            };
            // The row's weight read over the weights' own size, the row in
            // (PLAN 788).
            let w_rel = w / crate::own_size::after(m.own_size(0), lam * m.w_target[0], w);
            let zz = off as f64 + z[0] * z[0] + z[1] * z[1];
            let along = w_rel * zz + l2;
            let lr = if lr0 * along > 1.0 {
                capped += 1;
                1.0 / along
            } else {
                lr0
            };
            let u = u0 + lr * l1;
            let mut want = b.clone();
            let mut shift = 0.0;
            for f in 0..2 {
                let beta = scale[f] * b[off + f];
                let cand =
                    beta * (1.0 - lr * l2).max(0.0) - lr * ((d * z[f]).clamp(-clip, clip) * w_rel);
                let new = if cand > 0.0 {
                    (cand - (u + q0[f])).max(0.0)
                } else if cand < 0.0 {
                    (cand + (u - q0[f])).min(0.0)
                } else {
                    0.0
                };
                cut += usize::from(new == 0.0 && cand != 0.0);
                want[off + f] = new / scale[f];
                shift += mean[f] * (want[off + f] - b[off + f]);
            }
            if fit_intercept {
                want[0] = b[0] - lr * (d.clamp(-clip, clip) * w_rel) - shift;
            }
            m.step(&x, &[Some(y)], 1.0, w);
            for (k, (g, e)) in m.beta[0].iter().zip(&want).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-12 * e.abs().max(1.0),
                    "intercept {fit_intercept}, row {i}, slot {k}: {g} against {e}"
                );
            }
            checked += 1;
        }
        assert!(
            checked > 300,
            "intercept {fit_intercept}: {checked} rows held"
        );
        assert!(capped > 0, "intercept {fit_intercept}: the cap never bound");
        // Through the origin the first slope carries the level, so only
        // with an intercept is its truth, 0.02, inside the penalty.
        assert!(
            cut > 0 || !fit_intercept,
            "intercept {fit_intercept}: l1 never cut a slope to 0"
        );
    }
}
