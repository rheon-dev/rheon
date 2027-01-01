//! The pooled lean, the finished read, the defaults a learner that says
//! nothing about itself gets, and the room a refit learner is given from a
//! share of bytes.

use super::refit_member::{RefitBase, may_grow, refit_room, sums_bytes};
use super::*;
use crate::{Decay, Glm, GlmCfg, GlmFamily, HuberScale, LearningRate, Sgd, SgdCfg, SgdLoss, Step};

/// The lean is `A / B` clamped to `[0, 1]`, and 0 while `B` is 0, though a
/// tiny difference between the pools leaves `A` above 0 and `B` at 0.
#[test]
fn the_lean_is_zero_while_the_pools_have_not_differed() {
    let mut l = PoolLean::default();
    l.learn(&[0.0, 1.0, 1e-200, 1.0], 0, 1.0);
    assert!(l.cov > 0.0 && l.var == 0.0, "{} {}", l.cov, l.var);
    assert_eq!(l.lean(), 0.0);
}

/// The sums are sound where both are finite and `B` is not negative, and a
/// row that would carry either past the largest number adds nothing.
#[test]
fn the_leans_sums_stay_finite_and_sound() {
    let sum = |cov, var| PoolLean { cov, var };
    assert!(sum(-1.0, 0.0).sound());
    assert!(!sum(f64::INFINITY, 1.0).sound());
    assert!(!sum(0.0, f64::INFINITY).sound());
    assert!(!sum(0.0, -1.0).sound());
    // This row moves `A` by `0.2 w` and `B` by `0.02 w`, both finite at the
    // largest weight: only the sum that already holds the largest number
    // passes it, `A` in the first and `B` in the second.
    for start in [sum(f64::MAX, 0.0), sum(0.0, f64::MAX)] {
        let mut l = start;
        l.learn(&[0.0, 1.0, 0.1, 0.9], 0, f64::MAX);
        assert_eq!((l.cov, l.var), (start.cov, start.var));
    }
}

/// The class of a pooled read is the first of the largest.
#[test]
fn a_tied_pool_is_the_first_of_its_classes() {
    let mut out = Step {
        pred: vec![f64::NAN, 0.5, 0.5],
        ..Step::default()
    };
    assert!(!finish_pool(None, false, &mut out, &mut Vec::new()));
    assert_eq!(out.pred, [0.0, 0.5, 0.5]);
}

/// A learner that gives two forecasts of the classes, the second set by
/// the test.
#[derive(Clone)]
struct Two([f64; 4]);

impl EnsembleMember for Two {
    fn member_n_features(&self) -> usize {
        1
    }
    fn member_n_targets(&self) -> usize {
        1
    }
    fn member_n_outputs(&self) -> usize {
        3
    }
    fn member_predict_into(&self, _: &[f64], _: f64, out: &mut Step) {
        out.pred = vec![0.0, 0.5, 0.5];
    }
    fn member_predict_pair_into(
        &self,
        x: &[f64],
        d: f64,
        out: &mut Step,
        pair: &mut [f64],
    ) -> bool {
        self.member_predict_into(x, d, out);
        pair.copy_from_slice(&self.0);
        true
    }
    fn member_step_into(&mut self, _: &[f64], _: &[Option<f64>], _: f64, _: f64, _: &mut Step) {}
    fn member_set_state_cap(&mut self, _: Option<u64>) -> Result<(), String> {
        Ok(())
    }
    fn member_state_bytes(&self) -> u64 {
        0
    }
}

/// A pair counts only where each of its numbers is a probability.
#[test]
fn a_pair_that_is_no_distribution_is_not_pooled() {
    for (pair, pooled) in [
        ([0.5, 0.5, 0.25, 0.75], true),
        ([0.5, 0.5, -0.25, 1.25], false),
        ([0.5, 0.5, f64::NAN, 0.5], false),
        ([0.5, 0.5, f64::INFINITY, 0.5], false),
    ] {
        let mut all = true;
        let got = read_member(
            &Two(pair),
            &[0.0],
            1.0,
            2,
            &mut Step::default(),
            &mut [0.0; 2],
            &mut [0.0; 4],
            &mut all,
        );
        assert_eq!((got, all), (Some(0), pooled), "{pair:?}");
    }
}

fn sgd(loss: SgdLoss) -> Sgd {
    let huber_scale = match loss {
        SgdLoss::Huber { .. } => HuberScale::Mad,
        _ => HuberScale::Rms,
    };
    Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        loss,
        learning_rate: 0.05,
        schedule: LearningRate::AdaGrad,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: true,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap()
}

/// A learner that says nothing about a refit, a cap or a warning waits for
/// no refit, is over no cap, has no warning and says no way to shrink it.
#[test]
fn a_learner_that_says_nothing_of_itself_gets_the_defaults() {
    let mut m = OnlineModelMember(sgd(SgdLoss::Squared));
    assert!(!m.member_refit_waits());
    assert_eq!(m.member_over_cap(), None);
    assert!(!m.member_take_warning());
    m.member_mark_warned();
    assert!(!m.member_warned());
    assert_eq!(m.member_lower(1 << 20), None);
}

/// `sgd` keeps sketches only under the Huber loss at a MAD scale, so only
/// then may it grow with no refit; a model says nothing of room beside its
/// buffers, or of bytes after them, unless it keeps them.
#[test]
fn a_member_with_no_refit_may_grow_only_by_its_sketches() {
    let huber = sgd(SgdLoss::Huber { delta: 1.345 });
    let squared = sgd(SgdLoss::Squared);
    assert!(may_grow(&huber));
    assert!(!may_grow(&squared));
    assert_eq!(huber.beside_room(), 0);
    let glm = Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family: GlmFamily::Poisson,
        link: GlmFamily::Poisson.default_link(),
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    })
    .unwrap();
    assert_eq!(glm.after_bytes(), 0);
    assert!(!may_grow(&glm));
}

/// The room a share leaves a refit's buffers: what is left past the sums, a
/// header of 256 bytes a target and the four numbers of 9 bytes each the
/// room's settings are written as, at 9 bytes for each 8 of room.
#[test]
fn the_room_is_the_share_less_the_sums_and_headers() {
    let m = sgd(SgdLoss::Huber { delta: 1.345 });
    let share = sums_bytes(&m) + 256 + 4 * 9 + 9 * 1000;
    assert_eq!(refit_room(&m, share), 8 * 1000);
}
