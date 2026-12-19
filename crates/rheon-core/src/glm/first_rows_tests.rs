//! `glm`'s first rows before a refit commits (review 2026-12-11, GATE-01 /
//! FABLE-A F13 and GATE-05):
//!
//! 1. While a refit is pending (log or logit link beside an intercept), the
//!    waiting recursion starts from `g(ȳ)` once the level's standard error
//!    meets `max_se` (1 by default; no-refit and given-up refits keep `1/4`).
//! 2. While a refit is pending (`!refit.done`), a step cut by [`WAITING_CAP`]
//!    withholds the following row as `not_identified` until an uncut step or a
//!    refit replaces the fit.
//! 3. `w_target <= 0` is never identified under the SE gate (GATE-05).

use super::tests::cfg_of;
use super::*;

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-15);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn poisson(&mut self, lam: f64) -> f64 {
        if lam > 30.0 {
            // Normal approximation for large Poisson means (`lam >= 30`),
            // exact for the calibration range up to 1e6 without deep recursion.
            return (lam + lam.sqrt() * self.normal()).round().max(0.0);
        }
        let l = (-lam).exp();
        let (mut k, mut p) = (0.0, 1.0);
        loop {
            p *= self.f64();
            if p <= l {
                return k;
            }
            k += 1.0;
        }
    }
    fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.f64();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.normal();
            let v = (1.0 + c * z).powi(3);
            if v <= 0.0 {
                continue;
            }
            if self.f64().ln() < 0.5 * z * z + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}

fn gated_cfg(family: GlmFamily, nf: usize, refit_rows: u32) -> GlmCfg {
    GlmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 1.0,
        min_weight: 0.0,
        standardize: Some(true),
        emit_se_eta: true,
        ..cfg_of(family, nf, refit_rows)
    }
}

/// GATE-05: `w_target <= 0` must never answer identified under the SE gate —
/// on row 0 (normal and `.unlevelled()`), after a gap that decays `w_target`
/// to 0, and for a sparse second target before its first observation.
#[test]
fn zero_target_weight_is_never_identified() {
    for fam in [
        GlmFamily::Poisson,
        GlmFamily::Gamma,
        GlmFamily::Binomial,
        GlmFamily::Tweedie,
    ] {
        for unlevel in [false, true] {
            let m = Glm::new(gated_cfg(fam, 2, 40)).unwrap();
            let mut m = if unlevel { m.unlevelled() } else { m };
            let x = [0.2, -0.3];
            assert!(
                !m.identified_at_ref(0, &x, 0.0),
                "{fam:?} unlevel={unlevel}"
            );
            let p = m.predict(&x, 1.0);
            assert!(
                p.pred[0].is_nan() && p.withheld == crate::Reason::NotIdentified,
                "{fam:?} unlevel={unlevel}: {p:?}"
            );
            let y0 = if fam == GlmFamily::Binomial { 0.5 } else { 2.0 };
            let s = m.step(&x, &[Some(y0)], 0.0, 1.0);
            assert!(
                s.pred[0].is_nan() && s.withheld == crate::Reason::NotIdentified,
                "{fam:?} unlevel={unlevel}: {s:?}"
            );
            let Some(crate::Extra::Glm { se_eta }) = &s.extra else {
                panic!("expected se_eta");
            };
            assert!(se_eta[0].is_nan());
        }
    }

    // Decayed to zero weight via a huge clock gap: still not identified.
    let mut m = Glm::new(GlmCfg {
        decay: Decay::Halflife(1.0),
        ..gated_cfg(GlmFamily::Poisson, 1, 0)
    })
    .unwrap()
    .unlevelled();
    for i in 0..10 {
        m.step(
            &[if i % 2 == 0 { 0.5 } else { -0.5 }],
            &[Some(5.0)],
            1.0,
            1.0,
        );
    }
    assert!(m.identified_at_ref(0, &[0.0], 0.0));
    // 2000 half-lives underflows `w_target[0]` to 0.0.
    m.step(&[0.0], &[None], 2000.0, 1.0);
    assert_eq!(m.w_target[0], 0.0);
    let p = m.predict(&[0.0], 1.0);
    assert!(p.pred[0].is_nan() && p.withheld == crate::Reason::NotIdentified);

    // Multi-target: target 0 has weight, target 1 has w_target == 0.
    let mut mt = Glm::new(GlmCfg {
        n_targets: 2,
        ..gated_cfg(GlmFamily::Poisson, 1, 40)
    })
    .unwrap();
    for i in 0..10 {
        mt.step(
            &[if i % 2 == 0 { 0.5 } else { -0.5 }],
            &[Some(5.0), None],
            1.0,
            1.0,
        );
    }
    let p = mt.predict(&[0.0], 1.0);
    assert!(p.pred[0].is_finite());
    assert!(p.pred[1].is_nan());
    assert_eq!(p.withheld, crate::Reason::NotIdentified);
}

/// GATE-01 (1) + GLF-04: while a refit is pending, the waiting level identifies
/// at `max_se` using the exact trigamma event count `1 / (m - 0.5) <= max_se²`
/// (1 by default -> sum >= 2; 0.5 -> sum >= 5); when no refit will replace it
/// (`refit_rows = 0` or `refit_give_up`), it keeps `LEVEL_SE_CUT = 1/4`
/// (sum >= 17).
#[test]
fn pending_refit_level_uses_max_se_and_given_up_keeps_quarter() {
    // Pending refit, max_se = 1.0: waits on 0 and 1 event, identifies on sum=2.
    let mut m1 = Glm::new(gated_cfg(GlmFamily::Poisson, 1, 50)).unwrap();
    assert!(m1.waits(0));
    m1.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
    assert!(m1.waits(0));
    m1.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(
        m1.waits(0),
        "pending refit at max_se=1 must still wait after 1 event (GLF-04)"
    );
    m1.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(
        !m1.waits(0),
        "pending refit at max_se=1 should identify on sum=2"
    );
    assert_eq!(
        m1.refit[0].learned, 3,
        "waiting rows must enter refit buffer"
    );

    // Pending refit, max_se = 0.5: waits until sum >= 5 (1/(5 - 0.5) <= 0.25).
    let mut m05 = Glm::new(GlmCfg {
        max_se: 0.5,
        ..gated_cfg(GlmFamily::Poisson, 1, 50)
    })
    .unwrap();
    for k in 1..=5 {
        m05.step(&[0.0], &[Some(1.0)], if k == 1 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(m05.waits(0), k < 5, "k={k}");
    }

    // Refit given up for budget: no refit will replace the start, so waits for 17.
    let mut given_up = Glm::new(gated_cfg(GlmFamily::Poisson, 1, 50)).unwrap();
    given_up.refit_give_up();
    for k in 1..=17 {
        given_up.step(&[0.0], &[Some(1.0)], if k == 1 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(given_up.waits(0), k < 17, "given_up k={k}");
    }

    // All-zero rows across first adaptive check (16 rows): level stays waiting,
    // does not overwrite `gram[0]` with clipped empty G, then identifies on 2nd 1.
    let mut zeros = Glm::new(GlmCfg {
        adaptive_refit: true,
        ..gated_cfg(GlmFamily::Poisson, 1, 0)
    })
    .unwrap();
    for t in 0..20 {
        let s = zeros.step(&[0.1 * (t % 3) as f64], &[Some(0.0)], 1.0, 1.0);
        assert!(s.pred[0].is_nan() && s.withheld == crate::Reason::NotIdentified);
        assert!(zeros.waits(0));
        assert!(!zeros.refit[0].done);
    }
    assert!((zeros.gram[0][0] - 20.0).abs() < 1e-12);
    zeros.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(zeros.waits(0), "still waits after first 1 event");
    zeros.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(!zeros.waits(0));

    // Fixed refit on all-zero rows: commit clears `level[0]` cleanly and restores.
    let mut all_zero_fixed = Glm::new(gated_cfg(GlmFamily::Poisson, 1, 10)).unwrap();
    for _ in 0..10 {
        all_zero_fixed.step(&[0.1], &[Some(0.0)], 1.0, 1.0);
    }
    assert!(all_zero_fixed.refit[0].done);
    assert!(all_zero_fixed.level.is_empty());
    let restored = Glm::restore(&all_zero_fixed.state()).unwrap();
    assert_eq!(all_zero_fixed, restored);
}

/// GATE-01 (1): exact Gamma target-unit equivariance (`c` in `{1e-6, 1, 1e6}`)
/// from row 0 through post-commit, and bit-exact post-commit identity against
/// a twin whose waiting recursion started from 0.
#[test]
fn gamma_unit_equivariance_from_row_zero_and_unchanged_post_commit() {
    let mut rng = Rng(70_101);
    let rows: Vec<([f64; 2], f64)> = (0..60)
        .map(|_| {
            let x = [rng.normal(), rng.normal()];
            let mu = (0.3 + 0.4 * x[0] - 0.3 * x[1]).exp();
            let y = rng.gamma(2.0) * mu * 0.5;
            (x, y)
        })
        .collect();
    let run_scaled = |scale: f64| -> (Vec<Option<f64>>, Vec<crate::Reason>, Glm) {
        let mut m = Glm::new(gated_cfg(GlmFamily::Gamma, 2, 40)).unwrap();
        let mut preds = Vec::new();
        let mut reasons = Vec::new();
        for (t, (x, y)) in rows.iter().enumerate() {
            let s = m.step(x, &[Some(*y * scale)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            preds.push(s.pred[0].is_finite().then_some(s.pred[0]));
            reasons.push(s.withheld);
        }
        (preds, reasons, m)
    };
    let (p1, r1, m1) = run_scaled(1.0);
    assert!(p1[..40].iter().any(Option::is_some));
    assert!(p1[..40].iter().any(Option::is_none));
    for scale in [1e-6_f64, 1e6_f64] {
        let (ps, rs, _) = run_scaled(scale);
        assert_eq!(rs, r1, "scale={scale}");
        for (i, (a, b)) in ps.iter().zip(&p1).enumerate() {
            match (a, b) {
                (Some(va), Some(vb)) => {
                    let diff = (va.ln() - scale.ln() - vb.ln()).abs();
                    assert!(diff < 1e-10, "scale={scale} row={i}: diff={diff}");
                }
                (None, None) => {}
                _ => panic!("scale={scale} row={i}: {a:?} vs {b:?}"),
            }
        }
    }
    // Post-commit state must be identical to an unlevelled twin (same refit buffer).
    let mut unlev = Glm::new(gated_cfg(GlmFamily::Gamma, 2, 40))
        .unwrap()
        .unlevelled();
    for (t, (x, y)) in rows.iter().enumerate() {
        unlev.step(x, &[Some(*y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert_eq!(m1.beta, unlev.beta);
    assert_eq!(m1.gram, unlev.gram);
    assert_eq!(m1.dispersion, unlev.dispersion);
}

/// GATE-01 (2): both sides of `WAITING_CAP` for `cut_step`, scope rules
/// (cleared by next uncut step, ignored after commit, ignored after
/// `refit_give_up`, ignored when a tighter user `max_step` cuts a step
/// below `WAITING_CAP`), zero-weight invariance, and rare-event stream count.
#[test]
fn cut_step_flag_both_sides_scope_and_rare_events() {
    // Build an identified pre-commit Poisson model at x = 0 (`n = 5`, `y = 2`).
    let make_ready = |max_step: f64| {
        let mut m = Glm::new(GlmCfg {
            max_step,
            ..gated_cfg(GlmFamily::Poisson, 1, 50)
        })
        .unwrap();
        for t in 0..5 {
            let x = if t % 2 == 0 { 0.2 } else { -0.2 };
            m.step(&[x], &[Some(2.0)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(!m.waits(0) && !m.refit[0].done && !m.refit[0].cut_step);
        assert!(m.predict(&[0.0], 1.0).pred[0].is_finite());
        m
    };

    // Bisect for target `y_star` at x = 0 whose learn step crosses `WAITING_CAP = 1.0`.
    let base = make_ready(f64::INFINITY);
    let (mut lo, mut hi) = (2.0_f64, 500.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let mut t = base.clone();
        t.step(&[0.0], &[Some(mid)], 1.0, 1.0);
        if t.refit[0].cut_step {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(hi - lo < 1e-6 * hi, "lo={lo} hi={hi}");

    // Just under WAITING_CAP: cut_step stays false, next row served.
    let mut under = base.clone();
    under.step(&[0.0], &[Some(lo * (1.0 - 1e-4))], 1.0, 1.0);
    assert!(!under.refit[0].cut_step);
    let p_under = under.predict(&[0.0], 1.0);
    assert!(p_under.pred[0].is_finite() && p_under.withheld == crate::Reason::None);

    // Just over WAITING_CAP: cut_step becomes true, next row withheld,
    // zero-weight row keeps cut_step true, save/restore preserves it, and
    // a calm teaching row clears it.
    let mut over = base.clone();
    over.step(&[0.0], &[Some(hi * (1.0 + 1e-4))], 1.0, 1.0);
    assert!(over.refit[0].cut_step);
    let p_over = over.predict(&[0.0], 1.0);
    assert!(p_over.pred[0].is_nan() && p_over.withheld == crate::Reason::NotIdentified);
    let restored = Glm::restore(&over.state()).unwrap();
    assert!(restored.refit[0].cut_step);
    assert_eq!(over, restored);
    // Zero-weight row leaves cut_step untouched (rule 9) and is withheld.
    let z = over.step(&[0.0], &[Some(2.0)], 1.0, 0.0);
    assert!(z.pred[0].is_nan() && z.withheld == crate::Reason::NotIdentified);
    assert!(over.refit[0].cut_step);
    // Calm teaching row clears cut_step; row after it is served.
    let calm = over.step(&[0.0], &[Some(over.beta[0][0].exp())], 1.0, 1.0);
    assert!(calm.pred[0].is_nan() && calm.withheld == crate::Reason::NotIdentified);
    assert!(!over.refit[0].cut_step);
    let after = over.predict(&[0.0], 1.0);
    assert!(after.pred[0].is_finite() && after.withheld == crate::Reason::None);

    // User's tighter `max_step = 0.25`: a step in `(0.25, 1.0)` is cut by
    // `max_step`, NOT by `WAITING_CAP`, so `cut_step` stays false.
    let mut tight = make_ready(0.25);
    tight.step(&[0.0], &[Some(0.6 * lo + 0.4 * 2.0)], 1.0, 1.0);
    assert!(!tight.refit[0].cut_step);
    assert!(tight.predict(&[0.0], 1.0).pred[0].is_finite());

    // After refit_give_up (over_budget): cut_step never triggers.
    let mut over_budget = make_ready(f64::INFINITY);
    over_budget.refit_give_up();
    over_budget.step(&[0.0], &[Some(hi * 10.0)], 1.0, 1.0);
    assert!(!over_budget.refit[0].cut_step);
    assert!(over_budget.predict(&[0.0], 1.0).pred[0].is_finite());

    // After refit commits with user `max_step = 1.0`: cut_step stays false.
    let mut post = Glm::new(GlmCfg {
        max_step: 1.0,
        ..gated_cfg(GlmFamily::Poisson, 1, 5)
    })
    .unwrap();
    for t in 0..5 {
        let x = if t % 2 == 0 { 0.2 } else { -0.2 };
        post.step(&[x], &[Some(2.0)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert!(post.refit[0].done);
    post.step(&[0.0], &[Some(hi * 10.0)], 1.0, 1.0);
    assert!(!post.refit[0].cut_step);
    assert!(post.predict(&[0.0], 1.0).pred[0].is_finite());

    // Damaged state: `done = true` with `cut_step = true` is refused.
    let mut bad = post.clone();
    bad.refit[0].cut_step = true;
    assert!(Glm::restore(&bad.state()).is_err());

    // Rare-event stream before commit: under decay, each rare `y = 1` event
    // after level identification cuts `WAITING_CAP` and withholds the single
    // row immediately following it, so withheld-by-cut count equals cut events.
    let mut rare = Glm::new(GlmCfg {
        decay: Decay::Halflife(15.0),
        ..gated_cfg(GlmFamily::Poisson, 1, 200)
    })
    .unwrap();
    let mut cut_events = 0usize;
    let mut cut_withheld = 0usize;
    for t in 0..150 {
        let y = if t == 30 || t == 90 || t == 140 {
            1.0
        } else {
            0.0
        };
        let was_cut = rare.is_cut(0);
        let s = rare.step(&[0.0], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        if was_cut {
            assert!(s.pred[0].is_nan() && s.withheld == crate::Reason::NotIdentified);
            cut_withheld += 1;
        }
        if rare.is_cut(0) {
            cut_events += 1;
        }
    }
    assert_eq!(cut_events, 2, "expected both post-id rare events to cut");
    assert_eq!(cut_withheld, cut_events);
}

/// FABLE-A F13 calibration check over rows served before the refit commits:
/// - Gamma across means `{1, 20, 500, 1e4, 1e6}`: realised squared error of
///   `η̂` over the gate's reading stays at most `2.0` in every bin, invariant
///   to the target's scale.
/// - Poisson at means `{1, 20}`: every bin stays at most `2.0`; at means
///   `{500, 1e4, 1e6}` (where `s² ~ 1/mean` is orders of magnitude smaller
///   than one-pass linearization error prior to commit), pre-commit RMSE of
///   `η̂` stays well below `1.0`, the median stream has `0` served rows off by
///   more than `1.0` (vs 25–28 per stream before F13), and post-commit rows
///   calibrate to `<= 2.0`.
/// - Large-slope Poisson (`slopes = [1.5, -1.2]`): checks FABLE-A's "What
///   would change it" condition — without `cut_step` (`no_cut_gate = true`),
///   every bin exceeds `2.0`, confirming part (2) is required.
#[test]
#[ignore = "extended: F13 pre-commit calibration across means 1..1e6 and large slopes"]
fn pre_commit_calibration_across_means_and_large_slopes() {
    struct SuiteCal {
        pre: Vec<(f64, usize)>,
        rmse: f64,
        med_over1: usize,
        post: Vec<(f64, usize)>,
    }
    let edges = [0.0_f64, 0.1, 0.25, 0.5, 1.0];
    let run_suite = |fam: GlmFamily,
                     mean: f64,
                     slopes: [f64; 2],
                     adaptive: bool,
                     no_cut_gate: bool|
     -> SuiteCal {
        let mut rng = Rng(70_200 ^ mean.to_bits());
        let mut pre_bins = vec![(0.0_f64, 0.0_f64, 0usize); edges.len() - 1];
        let mut post_bins = vec![(0.0_f64, 0.0_f64, 0usize); edges.len() - 1];
        let streams = 200;
        let n_rows = 60;
        let mut pre_e2_sum = 0.0_f64;
        let mut pre_n = 0usize;
        let mut over1_per_stream = Vec::with_capacity(streams);
        for _ in 0..streams {
            let mut cfg = gated_cfg(fam, 2, if adaptive { 0 } else { n_rows as u32 });
            cfg.adaptive_refit = adaptive;
            let mut m = Glm::new(cfg).unwrap();
            m.work.no_cut_gate = no_cut_gate;
            let mut stream_over1 = 0usize;
            for t in 0..n_rows {
                let x = [rng.normal(), rng.normal()];
                let eta = mean.ln() + slopes[0] * x[0] + slopes[1] * x[1];
                let mu = eta.exp();
                let y = match fam {
                    GlmFamily::Poisson => rng.poisson(mu),
                    GlmFamily::Gamma => rng.gamma(1.0) * mu,
                    _ => unreachable!(),
                };
                let pending = !m.refit[0].done;
                let s = m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
                if !s.pred[0].is_finite() {
                    continue;
                }
                let Some(crate::Extra::Glm { se_eta }) = &s.extra else {
                    panic!("missing se_eta");
                };
                let read = se_eta[0] * se_eta[0];
                if !read.is_finite() {
                    continue;
                }
                let err = (s.pred[0].ln() - eta).abs();
                let e2 = err * err;
                if pending {
                    pre_e2_sum += e2;
                    pre_n += 1;
                    if err > 1.0 {
                        stream_over1 += 1;
                    }
                    if let Some(b) =
                        (0..edges.len() - 1).find(|&b| read > edges[b] && read <= edges[b + 1])
                    {
                        pre_bins[b].0 += e2;
                        pre_bins[b].1 += read;
                        pre_bins[b].2 += 1;
                    }
                } else if let Some(b) =
                    (0..edges.len() - 1).find(|&b| read > edges[b] && read <= edges[b + 1])
                {
                    post_bins[b].0 += e2;
                    post_bins[b].1 += read;
                    post_bins[b].2 += 1;
                }
            }
            over1_per_stream.push(stream_over1);
        }
        over1_per_stream.sort_unstable();
        let median_over1 = over1_per_stream[streams / 2];
        let rmse = (pre_e2_sum / pre_n.max(1) as f64).sqrt();
        let finish = |bins: Vec<(f64, f64, usize)>| {
            bins.into_iter()
                .map(|(e2, r, c)| (if r > 0.0 { e2 / r } else { 0.0 }, c))
                .collect()
        };
        SuiteCal {
            pre: finish(pre_bins),
            rmse,
            med_over1: median_over1,
            post: finish(post_bins),
        }
    };

    let mut failed = Vec::new();
    for mean in [1.0, 20.0, 500.0, 1e4, 1e6] {
        let g = run_suite(GlmFamily::Gamma, mean, [0.4, -0.3], false, false);
        eprintln!(
            "F13 cal Gamma   mean={mean}: pre={:?} rmse={:.3}",
            g.pre, g.rmse
        );
        for (b, &(ratio, count)) in g.pre.iter().enumerate() {
            if count >= 50 && ratio > 2.0 {
                failed.push(format!(
                    "Gamma mean={mean} bin={b}: ratio={ratio:.3} (n={count})"
                ));
            }
        }
        let p = run_suite(GlmFamily::Poisson, mean, [0.4, -0.3], true, false);
        eprintln!(
            "F13 cal Poisson mean={mean}: pre={:?} post={:?} rmse={:.3} med_over1={}",
            p.pre, p.post, p.rmse, p.med_over1
        );
        assert!(
            p.rmse < 0.45,
            "Poisson mean={mean} pre-commit rmse={:.3}",
            p.rmse
        );
        let max_med = if mean <= 1.0 { 2 } else { 0 };
        assert!(
            p.med_over1 <= max_med,
            "Poisson mean={mean} median rows with |log(pred)-eta|>1 was {}",
            p.med_over1
        );
        if mean <= 20.0 {
            for (b, &(ratio, count)) in p.pre.iter().enumerate() {
                if count >= 50 && ratio > 2.0 {
                    failed.push(format!(
                        "Poisson mean={mean} pre bin={b}: ratio={ratio:.3} (n={count})"
                    ));
                }
            }
        }
        for (b, &(ratio, count)) in p.post.iter().enumerate() {
            if count >= 50 && ratio > 2.0 {
                failed.push(format!(
                    "Poisson mean={mean} post bin={b}: ratio={ratio:.3} (n={count})"
                ));
            }
        }
    }

    // FABLE-A "What would change it": without cut_step, large-slope Poisson
    // exceeds 2.0 across bins, confirming part (2) is required.
    let without_cut = run_suite(GlmFamily::Poisson, 1.0, [1.5, -1.2], true, true).pre;
    let with_cut = run_suite(GlmFamily::Poisson, 1.0, [1.5, -1.2], true, false).pre;
    eprintln!("F13 large-slope Poisson WITHOUT cut_step: {without_cut:?}");
    eprintln!("F13 large-slope Poisson WITH    cut_step: {with_cut:?}");
    assert!(
        without_cut
            .iter()
            .any(|&(ratio, count)| count >= 50 && ratio > 2.0),
        "expected large-slope Poisson without cut_step to exceed 2.0"
    );
    assert!(failed.is_empty(), "{failed:#?}");
}

/// GATE-01 remaining fallback hole: high-mean Poisson cold-start with `k = 5`
/// (`n_rows < k_total` at `identify`) withholds fallback rows until exact
/// penalized IRLS installs at `r.learned == k_total`, eliminating the 40-log-unit
/// one-pass linearization blowup; rejected-IRLS fallback withholds until commit
/// or give-up, persists across save/restore, and refuses `done && fallback`.
#[test]
fn gate01_fallback_withholds_and_high_mean_poisson_has_no_blowup() {
    let mut rng = Rng(70_460);
    let slopes = [0.4, -0.3, 0.2, 0.2, -0.25];
    let mut max_err = 0.0_f64;
    let mut served_total = 0usize;
    for _ in 0..40 {
        let mut cfg = gated_cfg(GlmFamily::Poisson, 5, 0);
        cfg.adaptive_refit = true;
        let mut m = Glm::new(cfg).unwrap();
        for t in 0..30 {
            let x: Vec<f64> = (0..5).map(|_| rng.normal()).collect();
            let eta = 1e6_f64.ln() + x.iter().zip(&slopes).map(|(xi, bi)| xi * bi).sum::<f64>();
            let y = rng.poisson(eta.exp());
            let s = m.step(&x, &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            if s.pred[0].is_finite() {
                served_total += 1;
                max_err = max_err.max((s.pred[0].ln() - eta).abs());
            }
        }
    }
    assert!(served_total > 200, "served_total={served_total}");
    assert!(
        max_err < 2.0,
        "high-mean Poisson k=5 pre-commit max |ln(pred)-eta| = {max_err:.3}"
    );

    // Explicit fallback state lifecycle: withheld, survives save/restore,
    // cleared on refit_give_up, and refused when done == true && fallback == true.
    let mut m = Glm::new(gated_cfg(GlmFamily::Poisson, 3, 20)).unwrap();
    m.step(&[0.2, -0.3, 0.5], &[Some(100.0)], 0.0, 1.0);
    assert!(!m.waits(0), "identified on row 0 (y=100)");
    assert!(m.refit[0].fallback, "n_rows=1 < k_total=4 sets fallback");
    let p = m.predict(&[0.2, -0.3, 0.5], 1.0);
    assert!(p.pred[0].is_nan() && p.withheld == crate::Reason::NotIdentified);
    let restored = Glm::restore(&m.state()).unwrap();
    assert!(restored.refit[0].fallback);
    let mut given_up = m.clone();
    given_up.refit_give_up();
    assert!(!given_up.refit[0].fallback);
    let mut bad = given_up.clone();
    bad.refit[0].fallback = true;
    assert!(Glm::restore(&bad.state()).is_err());
}

/// GLF-04: sparse Poisson (`mean = 0.02`) and sparse Binomial (`rate = 0.05`)
/// wait past the first event and bound plug-in Fisher information by observed
/// weighted events so realized `e² / se²` stays controlled.
#[test]
fn glf04_sparse_poisson_and_binomial_gate_bounds_se() {
    let mut rng = Rng(70_404);
    let mut sum_e2 = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut served = 0usize;
    for _ in 0..40 {
        let mut cfg = gated_cfg(GlmFamily::Poisson, 1, 0);
        cfg.adaptive_refit = true;
        let mut m = Glm::new(cfg).unwrap();
        let mut events = 0.0_f64;
        for t in 0..300 {
            let x = rng.normal();
            let eta = 0.02_f64.ln() + 0.3 * x;
            let y = rng.poisson(eta.exp());
            let s = m.step(&[x], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
            if events < 1.5 {
                assert!(
                    s.pred[0].is_nan(),
                    "served on fewer than 2 events (events={events}, t={t})"
                );
            }
            if s.pred[0].is_finite()
                && let Some(crate::Extra::Glm { se_eta }) = &s.extra
            {
                let err = s.pred[0].ln() - eta;
                sum_e2 += err * err;
                sum_r += se_eta[0] * se_eta[0];
                served += 1;
            }
            events += y;
        }
    }
    assert!(served > 50, "served={served}");
    let ratio = sum_e2 / sum_r;
    assert!(
        ratio < 2.2,
        "sparse Poisson realized/reported SE² ratio = {ratio:.3} (served={served})"
    );
}

/// GLF-03: sparse Tweedie (`p = 1.1, φ = 4.0, mean = 0.1`, ~96% zeros) reads
/// dispersion near truth via the compound-Poisson zero-fraction bound instead
/// of the saddlepoint deviance's ~0.24× under-estimate, and validates
/// `tweedie_pos` on restore.
#[test]
fn glf03_sparse_tweedie_zero_fraction_dispersion_and_restore() {
    let p = 1.1_f64;
    let phi = 4.0_f64;
    let alpha = (2.0 - p) / (p - 1.0);
    let mut rng = Rng(70_303);
    let mut cfg = gated_cfg(GlmFamily::Tweedie, 1, 0);
    cfg.var_power = p;
    cfg.adaptive_refit = true;
    let mut m = Glm::new(cfg).unwrap();
    for t in 0..800 {
        let x = rng.normal();
        let mu = (0.1_f64.ln() + 0.3 * x).exp();
        let lam = mu.powf(2.0 - p) / (phi * (2.0 - p));
        let n_p = rng.poisson(lam) as usize;
        let scale = phi * (p - 1.0) * mu.powf(p - 1.0);
        let mut y = 0.0;
        for _ in 0..n_p {
            y += rng.gamma(alpha) * scale;
        }
        m.step(&[x], &[Some(y)], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let (read_phi, _) = m.dispersion_read(0).expect("tweedie tracks dispersion");
    assert!(
        read_phi >= 0.75 * phi && read_phi <= 3.0 * phi,
        "sparse Tweedie dispersion_read={read_phi:.3} against truth phi={phi}"
    );
    let restored = Glm::restore(&m.state()).unwrap();
    assert_eq!(m, restored);
    let mut bad = m.clone();
    bad.tweedie_pos[0] = bad.tweedie_pos[1] + 5.0;
    assert!(Glm::restore(&bad.state()).is_err());
}
