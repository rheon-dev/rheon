//! Task 221's diagnostics for one model instance: the accumulators that keep
//! a memory of their own, defaulting to a multiple of the instance's
//! half-life ([`Spec::memory_multiple`]: 4 for the calibration, 1 for the
//! others), `inf` the run-once form (docs/PLAN.md task 221).
//!
//! Each reads the row's out-of-sample prediction and residual as the other
//! residual diagnostics do -- before the row folds into it, so a field never
//! includes the row it describes -- and each folds the row only when the
//! row is learned: under `embargo` at its release, with the prediction the
//! row was scored with. And only once the instance is ready (task 232 (1);
//! review round 6, F-1): a row the gates withheld has no residual, and
//! beside a fit that forgets the stream must also be 95% settled on the
//! fit's memory, and a standardizing `sgd` or `pa` past its scaler's
//! warm-up. Folded from the first prediction, `rls`'s warm-up residuals on
//! a target at 5,000 -- the prior's bias, thousands of noise sds -- held
//! Jarque and Bera's statistic past its 5% value on 81% of rows 1,000-2,000
//! at a half-life of 50; from readiness, on 4.9%. The twin fits and the
//! feature health read no prediction, and fold every row. Their per-slot values ride in one output buffer,
//! [`crate::ChunkOut::checks`], [`value_names`]' count of them per slot.

use rheon_core::{
    ArchLm, Breaks, Calibration, ClockKernel, Coverage, Decay, FeatureHealth, FeatureHealthKs,
    Influence, Penalty, RobustSeType, Sandwich, Specification, Spiegelhalter, Stamp, Tails,
    TwinFit, WhiteTest,
};
use serde::{Deserialize, Serialize};

use crate::spec::diagnostics::half_life_of;
use crate::spec::{ModelKind, Spec};

/// The values one slot writes, in their order in the `checks` buffer, with
/// the field each becomes (`<name>_<slot>`).
pub fn value_names(spec: &Spec) -> Vec<&'static str> {
    let mut out = Vec::new();
    if spec.emit_calibration {
        if spec.quantile_level().is_some() {
            // A quantile fit's calibration is its coverage (task 232 (6)).
            out.extend(["calibration_coverage", "calibration_wald"]);
        } else {
            out.extend([
                "calibration_slope",
                "calibration_intercept",
                "calibration_wald",
            ]);
        }
    }
    if spec.emit_spiegelhalter {
        out.push("spiegelhalter");
    }
    if spec.emit_breaks {
        out.extend(["studentized", "cusum", "cusum_sq", "break_wald"]);
    }
    if spec.emit_specification {
        // Ramsey's RESET by its author's name: `reset` alone read as the
        // clock rules' `resets` and `drift_action = "reset"` (task 244).
        out.extend(["ljung_box", "breusch_pagan", "ramsey_reset"]);
    }
    if spec.emit_arch_lm {
        out.push("arch_lm");
    }
    if spec.emit_white {
        out.push("white");
    }
    if spec.emit_tails {
        out.extend(["skew", "kurtosis", "jarque_bera"]);
    }
    if spec.emit_influence {
        out.push("influence");
    }
    if spec.emit_cooks_distance {
        out.push("cooks_distance");
    }
    out
}

/// Allocation-free count of per-slot values written into `ChunkOut::checks`
/// (always equal to `value_names(spec).len()`).
#[inline]
pub fn value_count(spec: &Spec) -> usize {
    let mut n = 0;
    if spec.emit_calibration {
        n += if spec.quantile_level().is_some() {
            2
        } else {
            3
        };
    }
    if spec.emit_spiegelhalter {
        n += 1;
    }
    if spec.emit_breaks {
        n += 4;
    }
    if spec.emit_specification {
        n += 3;
    }
    if spec.emit_arch_lm {
        n += 1;
    }
    if spec.emit_white {
        n += 1;
    }
    if spec.emit_tails {
        n += 3;
    }
    if spec.emit_influence {
        n += 1;
    }
    if spec.emit_cooks_distance {
        n += 1;
    }
    n
}

/// What one instance's diagnostics are configured with, from the spec:
/// each one's decay -- its own memory, or the instance's -- and, for the
/// breaks' twin fits, the features each slot's coefficients cover.
#[derive(Debug, Clone)]
pub struct CheckCfg {
    /// The longest finite memory the model keeps, which a diagnostic's
    /// readiness reads (task 232 (1), task 234; [`Spec::ready_memory`]).
    ready: Decay,
    calibration: Decay,
    breaks: Decay,
    robust: Decay,
    specification: Decay,
    tails: Decay,
    influence: Decay,
    health: Decay,
    /// Whether `se_coef_hac` is written: Newey and West's lags, or a
    /// bandwidth on the clock ([`Spec::robust_se_hac`]).
    hac: bool,
    /// The diagnostics' own Newey-West lags under a horizon, `0` without
    /// one ([`Spec::nw_lags`]; task 232 (3)).
    nw: usize,
    /// What the windowed CUSUM's null absorbs, `(window, h_fit)`, where the
    /// fit takes part of every level it sums; `None` where the CUSUM keeps
    /// the plain sum. With the breaks' memory `h_breaks`, its null's share
    /// of the plain variance at each row follows from how far the sums have
    /// filled ([`rheon_core::cusum_null_at`]), and the CUSUM of squares'
    /// from its scale's ([`rheon_core::cusum_sq_null_at`]; task 232 (4),
    /// task 278 D-B5).
    cusum_absorber: Option<(f64, f64)>,
    h_breaks: f64,
    /// A quantile fit's level: its calibration is a coverage and its CUSUM
    /// sums indicators (task 232 (6)).
    quantile: Option<f64>,
    /// Per combo (slot `s` is combo `s % n_combos`), the features its fit
    /// reads, as positions in the spec's features: an `ewridge` feature
    /// set's, or every feature.
    combo_features: Vec<Vec<usize>>,
    /// Whether the fits carry an intercept: the spec's, and `holt`'s level,
    /// which has no feature to stand on.
    intercept: bool,
    /// The coefficients per slot, as `coef` lays them out: the features and
    /// the spec's intercept.
    width: usize,
    /// Whether `spiegelhalter`, `arch_lm` and `white` are in the checks
    /// buffer with no accumulator behind them, null on every row
    /// ([`Spec::independence_withheld`]).
    withheld: [bool; 3],
    /// Whether `cooks_distance_<slot>` is in the checks buffer (since
    /// `influence_w` is shared with `emit_dfbetas`).
    emit_cooks_distance: bool,
    /// The linear equality constraints on the slopes (`constraints`), each
    /// of which takes a free coefficient from the fit: Cook's distance
    /// divides by the free ones.
    n_constraints: usize,
    /// Whether a robust sandwich's bread weighs each row at its weight
    /// alone, so that with an intercept its first entry is the rows' weight
    /// sum: every fit's but `huber`'s, whose bread weighs a row by its
    /// score's slope ([`Sandwich::weight_sum`]).
    plain_bread: bool,
}

/// The penalty a slot's fit adds to the matrix it inverts, written into
/// `out` in `coef`'s layout at a weight sum `w`, `false` first where it adds
/// none ([`rheon_core::OnlineModel::bread_penalty_into`]), and whether the fit
/// is refined against it ([`Penalty::refined`]).
pub type BreadPenalty<'a> = dyn Fn(usize, f64, &mut Vec<f64>) -> (bool, bool) + 'a;

impl CheckCfg {
    pub fn of(spec: &Spec, model: Decay) -> Self {
        let combo_features = spec.combo_features();
        let mut cfg = Self {
            ready: spec.ready_memory(model),
            calibration: spec.diagnostic_decay_of(
                spec.calibration_half_life.as_ref(),
                model,
                spec.memory_multiple("calibration_half_life"),
            ),
            breaks: spec.diagnostic_decay_of(
                spec.breaks_half_life.as_ref(),
                model,
                spec.memory_multiple("breaks_half_life"),
            ),
            robust: spec.diagnostic_decay_of(
                spec.robust_se_half_life.as_ref(),
                model,
                spec.memory_multiple("robust_se_half_life"),
            ),
            specification: spec.diagnostic_decay_of(
                spec.specification_half_life.as_ref(),
                model,
                spec.memory_multiple("specification_half_life"),
            ),
            tails: spec.diagnostic_decay_of(
                spec.tails_half_life.as_ref(),
                model,
                spec.memory_multiple("tails_half_life"),
            ),
            influence: spec.diagnostic_decay_of(
                spec.influence_half_life.as_ref(),
                model,
                spec.memory_multiple("influence_half_life"),
            ),
            health: spec.diagnostic_decay_of(
                spec.feature_health_half_life.as_ref(),
                model,
                spec.memory_multiple("feature_health_half_life"),
            ),
            hac: spec.robust_se_hac(),
            nw: spec.nw_lags(),
            cusum_absorber: None,
            h_breaks: f64::INFINITY,
            quantile: spec.quantile_level(),
            combo_features,
            intercept: spec.fit_intercept || spec.k() == 0,
            width: spec.k() + usize::from(spec.fit_intercept),
            withheld: [spec.emit_spiegelhalter, spec.emit_arch_lm, spec.emit_white]
                .map(|on| on && spec.independence_withheld()),
            emit_cooks_distance: spec.emit_cooks_distance,
            plain_bread: !matches!(spec.model, ModelKind::Huber { .. }),
            n_constraints: match &spec.model {
                ModelKind::EwRidge {
                    constraints: Some(c),
                    ..
                }
                | ModelKind::Rls {
                    constraints: Some(c),
                    ..
                } => c.n_constraints(),
                _ => 0,
            },
        };
        // A least-squares fit with an intercept absorbs a level as an EW
        // mean at its own memory, and takes that part of every mean the
        // CUSUM would sum; the scale the CUSUM of squares is studentized by
        // does the same to the squares (task 232 (4)). Measured on clean
        // streams at a half-life of 200, the CUSUM's spread read 1.04-1.08
        // beside `ewridge`, `rls`, `lasso` and `kalman` at memories of 50,
        // 200 and 800. The others absorb at a pace of their own: `huber`'s
        // and `quantile`'s weights, the gradient fits' learning rates, and
        // `holt`'s trend. With the share their spreads read 1.07-1.74
        // (`huber`, `quantile`) and 0.57-1.13 (`sgd`, `pa`, `ftrl`); without
        // it `huber` reads 0.57-0.95 and the gradient fits 0.30-0.79,
        // conservative, so they keep the plain sum. So does `holt`, which
        // reads 0.51-0.94 from its readiness on its trend (task 234). The
        // level is absorbed at the intercept's memory, which for a `kalman`
        // with a `coef_half_life` per coefficient is the intercept's entry,
        // not the shortest (review round 7, A-1), and under `window_size`
        // over the window, as a rolling mean weighted by the decay inside
        // it, not as an exponential of the window's Kish size (A-3).
        let ((h_fit, window), h_breaks) = (spec.level_absorber(model), half_life_of(cfg.breaks));
        let least_squares = matches!(
            spec.model,
            ModelKind::EwRidge { .. }
                | ModelKind::Rls { .. }
                | ModelKind::Lasso { .. }
                | ModelKind::Kalman { .. }
        );
        // `quantile` absorbs its coverage the same way: its indicators' CUSUM
        // (task 232 (6)) read a spread of 0.75 at its memory and 0.49-0.56
        // at four times it, the shares' 0.71 and 0.45. What its band's
        // smoothing leaves unabsorbed is added as a row is read
        // ([`read_robust`]): over both 1.00-1.04 and 1.00-1.06 (PLAN 889),
        // 1.18-1.28 at four times without it. `sgd`'s quantile loss keeps
        // the gradient fits' plain sum: over the share it read 0.98-1.51.
        let quantile_fit = matches!(spec.model, ModelKind::Quantile { .. });
        if (least_squares || quantile_fit) && spec.fit_intercept {
            cfg.cusum_absorber = Some((window, h_fit));
        }
        cfg.h_breaks = h_breaks;
        cfg
    }

    /// Whether `se_coef_hac` is written: a lag to weigh, of rows or of
    /// the clock.
    pub fn hac(&self) -> bool {
        self.hac
    }

    /// The longest finite memory the model keeps: the stream is ready for
    /// the diagnostics once it has settled on it (task 232 (1), task 234).
    pub fn ready(&self) -> Decay {
        self.ready
    }
}

/// What the checks read of a robust fit as a row is scored, per target, into
/// `out`; `false`, and nothing read, where they read nothing.
///
/// - Of a `huber` fit, its cut, which its M-estimator's sandwich scores the
///   row at (review 584, M10-3); NaN where it has no scale yet.
/// - Of a `quantile` fit, how much its band's smoothing leaves of its
///   indicators' level ([`rheon_core::Robust::band_smoothing`]), which the
///   CUSUM's null share reads (PLAN 889).
pub fn read_robust(spec: &Spec, model: &crate::AnyModel, out: &mut Vec<f64>) -> bool {
    let crate::AnyModel::Robust(m) = model else {
        return false;
    };
    out.clear();
    let targets = 0..spec.m();
    match spec.model {
        ModelKind::Huber { .. } if spec.emit_robust_se => {
            out.extend(targets.map(|j| m.huber_cut(j).unwrap_or(f64::NAN)));
        }
        ModelKind::Quantile { .. } if spec.emit_breaks => {
            out.extend(targets.map(|j| m.band_smoothing(j)));
        }
        _ => return false,
    }
    true
}

/// One row as the diagnostics read it, per slot of the instance.
pub struct RowView<'a> {
    /// Each slot's prediction: under an embargo, at a release, the one the
    /// row was scored with.
    pub preds: &'a [f64],
    /// Each slot's residual, NaN where there is none.
    pub resid: &'a [f64],
    /// What [`read_robust`] read of a robust fit, per target.
    pub of_robust: Option<&'a [f64]>,
    /// Each slot's error inflation for the row's features, where the model
    /// reads one (`ewridge`, `rls`, `kalman`); `None` stands in 1.
    pub inflation: Option<&'a [f64]>,
    /// Each slot's unscaled Gram leverage `x' Gd⁻¹ x`, `Gd⁻¹ x` and
    /// `diag(Gd⁻¹)` in original caller units when `emit_cooks_distance` or
    /// `emit_dfbetas` is active.
    pub gram_h: Option<&'a [f64]>,
    pub gram_g_inv_x: Option<&'a [f64]>,
    pub gram_diag: Option<&'a [f64]>,
    /// The row's own weight (`0.0` on weightless rows) and scoring clock
    /// step.
    pub w: f64,
    /// How much older than the newest row learned this row is, `0` for a
    /// row that is not: a late label's row, which each accumulator weighs at
    /// its own memory's decay over that age ([`Self::weight_at`]), as the
    /// model weighs it at its own (review 2026-12-05, THY-07 (2)).
    pub age: f64,
    pub score_d: f64,
    /// The targets and the features.
    pub ys: &'a [Option<f64>],
    pub xs: &'a [f64],
    /// Slots per target: slot `s` belongs to target `s / nc`.
    pub nc: usize,
}

impl RowView<'_> {
    /// The row's weight in a memory decaying at `decay`: its own, discounted
    /// by its age.
    pub fn weight_at(&self, decay: Decay) -> f64 {
        if self.age > 0.0 {
            self.w * decay.factor(self.age)
        } else {
            self.w
        }
    }

    /// [`Self::weight_at`] in a memory and the one four times as long beside
    /// it, which `slow_factor` decays.
    fn weights_at(&self, decay: Decay) -> (f64, f64) {
        if self.age > 0.0 {
            let f = decay.factor(self.age);
            (self.w * f, self.w * rheon_core::slow_factor(f))
        } else {
            (self.w, self.w)
        }
    }

    /// Slot `slot`'s residual and error inflation, NaN where missing.
    fn resid_and_inflation(&self, slot: usize) -> (f64, f64) {
        let e = self.resid.get(slot).copied().unwrap_or(f64::NAN);
        let infl = self
            .inflation
            .and_then(|v| v.get(slot).copied())
            .unwrap_or(f64::NAN);
        (e, infl)
    }
}

/// The schema from which a robust sandwich's bread folds every row the fit
/// learns and keeps its coverage sums (task 622): a state saved before it
/// is seeded by [`Checks::seed_cover`].
pub const COVER_FROM_SCHEMA: u32 = 73;

/// The schema from which the breaks' long-run factor is kept as the ratio
/// of centred terms at four times the memory (PLAN 596, the long-run factor): a state saved
/// before it restarts the factor by [`Checks::restart_factor`].
pub const FACTOR_FROM_SCHEMA: u32 = 74;

/// One model instance's task-221 accumulators, empty where their switch is
/// off. Persisted with the stream ([`crate::stream::Persisted::checks`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Checks {
    /// Mincer–Zarnowitz per slot, under `emit_calibration`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration: Vec<Calibration>,
    /// A quantile fit's coverage per slot, under `emit_calibration`, in
    /// place of Mincer–Zarnowitz (task 232 (6)).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coverage: Vec<Coverage>,
    /// The studentized residuals' CUSUM sums per slot, under `emit_breaks`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breaks: Vec<Breaks>,
    /// The fast and slow fits per target, under `emit_breaks`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub twin: Vec<TwinFit>,
    /// The robust covariances' sums per slot, under `emit_robust_se`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sandwich: Vec<Sandwich>,
    /// Ljung and Box's, Breusch and Pagan's and RESET's sums per slot,
    /// under `emit_specification`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub specification: Vec<Specification>,
    /// The recursive residuals' tails per slot, under `emit_tails`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<Tails>,
    /// The recursive residuals' spread the influence reads, per slot,
    /// under `emit_influence`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub influence: Vec<Influence>,
    /// Each feature's fast and slow moments, under `emit_feature_health`:
    /// one per instance, not per slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health: Option<FeatureHealth>,
    /// Engle's ARCH LM accumulator per slot, under `emit_arch_lm`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arch_lm: Vec<ArchLm>,
    /// White's heteroskedasticity accumulator per slot, under `emit_white`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub white: Vec<WhiteTest>,
    /// Spiegelhalter's binary calibration z-test per slot, under
    /// `emit_spiegelhalter`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spiegelhalter: Vec<Spiegelhalter>,
    /// Weighted recursive residual spread per slot, under
    /// `emit_cooks_distance` or `emit_dfbetas`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub influence_w: Vec<Influence>,
    /// Each feature's rolling window for two-sample KS feature health, under
    /// `feature_ks_window_rows` / `feature_ks_recent_rows`: one per instance, not per slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_ks: Option<FeatureHealthKs>,
}

impl Checks {
    /// Fresh accumulators for `n_slots` slots, as `spec` switches them on.
    pub fn new(spec: &Spec, n_slots: usize) -> Self {
        let on = |flag: bool, n: usize| if flag { n } else { 0 };
        let quantile = spec.quantile_level();
        let independent = !spec.independence_withheld();
        // The window a declared horizon's readers take beside Bartlett's.
        let window = spec.hac_window();
        let cal_proto = match spec.calibration_clock_bandwidth() {
            Some((bw, bw_ns)) => {
                Calibration::with_clock_bandwidth(bw, bw_ns, spec.calibration_clock_per_slot_cap())
            }
            None => Calibration::with_lags(spec.nw_lags()),
        };
        let cal_proto = match window {
            Some(k) => cal_proto.with_window(k),
            None => cal_proto,
        };
        let cov_proto = match spec.calibration_clock_bandwidth() {
            Some((bw, bw_ns)) => Coverage::with_clock_bandwidth(
                quantile.unwrap_or(0.5),
                bw,
                bw_ns,
                spec.calibration_clock_per_slot_cap(),
            ),
            None => Coverage::new(quantile.unwrap_or(0.5), spec.nw_lags()),
        };
        let cov_proto = match window {
            Some(k) => cov_proto.with_window(k),
            None => cov_proto,
        };
        Self {
            calibration: vec![cal_proto; on(spec.emit_calibration && quantile.is_none(), n_slots)],
            coverage: vec![cov_proto; on(spec.emit_calibration && quantile.is_some(), n_slots)],
            breaks: vec![
                match spec.breaks_clock() {
                    Some((bw, bw_ns)) =>
                        Breaks::with_clock(bw, bw_ns, spec.calibration_clock_per_slot_cap()),
                    None => Breaks::with_lags(spec.nw_lags()),
                }
                .with_indicator(quantile.is_some())
                .with_window(window.map_or(rheon_core::HacKernel::Bartlett, |k| k.kernel));
                on(spec.emit_breaks, n_slots)
            ],
            twin: vec![TwinFit::new(spec.k()); on(spec.emit_breaks, spec.m())],
            sandwich: if spec.emit_robust_se {
                let lags = spec.robust_se_lags_or_default();
                let one = match spec.robust_se_types_parsed() {
                    Some(types) => Sandwich::with_types(spec.k(), spec.fit_intercept, lags, &types),
                    None => Sandwich::new(spec.k(), spec.fit_intercept, lags),
                };
                let one = match spec.robust_se_quantile() {
                    Some(tau) => one.with_quantile(tau),
                    None => one,
                };
                // Under a bandwidth on the clock, the lag part is bucket
                // sums, sized by the spec.
                let one = match spec.robust_se_bandwidth() {
                    Some((bw, bw_ns)) => one.with_clock(rheon_core::ClockLags::Buckets(
                        rheon_core::ClockBuckets::new(
                            bw,
                            bw_ns,
                            spec.k() + usize::from(spec.fit_intercept),
                            rheon_core::CLOCK_HAC_BUCKETS,
                        ),
                    )),
                    None => one,
                };
                let one = match spec.robust_se_window() {
                    Some(k) => one.with_kernel(k),
                    None => one,
                };
                // The rows' weight sum, which a penalty on the means is read
                // at, is kept where the bread's first entry is not it.
                let plain = !matches!(spec.model, ModelKind::Huber { .. });
                let one = one.with_cover();
                let one = if spec.fit_intercept && plain {
                    one
                } else {
                    one.with_weight_sum()
                };
                vec![one; n_slots]
            } else {
                Vec::new()
            },
            specification: vec![
                {
                    let one = Specification::new(
                        spec.k(),
                        spec.ljung_box_skip(),
                        spec.ljung_box_lags_kept(),
                        spec.nw_lags(),
                    );
                    let one = match spec.specification_clock() {
                        Some((bw, bw_ns)) => one.with_clock(
                            bw,
                            bw_ns,
                            spec.calibration_clock_per_slot_cap(),
                            rheon_core::CLOCK_HAC_BUCKETS,
                        ),
                        None => one,
                    };
                    match window {
                        Some(k) => one.with_window(k),
                        None => one,
                    }
                };
                on(spec.emit_specification, n_slots)
            ],
            tails: vec![Tails::new(); on(spec.emit_tails, n_slots)],
            influence: vec![Influence::new(); on(spec.emit_influence, n_slots)],
            health: spec
                .emit_feature_health
                .then(|| FeatureHealth::new(spec.k())),
            arch_lm: vec![
                ArchLm::new(spec.arch_lm_lags_or_default());
                on(spec.emit_arch_lm && independent, n_slots)
            ],
            white: vec![
                WhiteTest::new(spec.k(), spec.white_interaction_terms_or_default());
                on(spec.emit_white && independent, n_slots)
            ],
            spiegelhalter: vec![
                Spiegelhalter::new();
                on(spec.emit_spiegelhalter && independent, n_slots)
            ],
            influence_w: vec![
                Influence::new();
                on(spec.emit_cooks_distance || spec.emit_dfbetas, n_slots)
            ],
            health_ks: match (spec.feature_ks_rows(), spec.feature_ks_spans()) {
                (Some((w, r)), _) => Some(FeatureHealthKs::new(spec.k(), w, r)),
                (None, Some((w, r))) => Some(FeatureHealthKs::new_clock(
                    spec.k(),
                    w,
                    r,
                    spec.feature_ks_clock_cap(),
                )),
                (None, None) => None,
            },
        }
    }

    /// Whether any switch is on: a spec with none keeps no `Checks`.
    pub fn any(spec: &Spec) -> bool {
        spec.emit_calibration
            || spec.emit_spiegelhalter
            || spec.emit_breaks
            || spec.emit_robust_se
            || spec.emit_specification
            || spec.emit_arch_lm
            || spec.emit_white
            || spec.emit_tails
            || spec.emit_influence
            || spec.emit_cooks_distance
            || spec.emit_dfbetas
            || spec.emit_feature_health
            || spec.has_feature_ks()
    }

    /// Whether a restored set is shaped as `fresh`, this spec's: the same
    /// accumulators, each shaped to be read and folded.
    pub fn fits(&self, fresh: &Self, spec: &Spec) -> bool {
        let (k, lags, nw) = (spec.k(), spec.robust_se_lags_or_default(), spec.nw_lags());
        let cal_clock = spec.calibration_clock_bandwidth();
        let q = spec.quantile_level().unwrap_or(0.5);
        self.calibration.len() == fresh.calibration.len()
            && self.coverage.len() == fresh.coverage.len()
            && match cal_clock {
                Some((bw, bw_ns)) => self
                    .coverage
                    .iter()
                    .all(|c| c.has_shape_clock(q, bw, bw_ns)),
                None => self.coverage.iter().all(|c| c.has_shape(q, nw)),
            }
            && self.breaks.len() == fresh.breaks.len()
            && self.twin.len() == fresh.twin.len()
            && self.sandwich.len() == fresh.sandwich.len()
            && self.specification.len() == fresh.specification.len()
            && self.tails.len() == fresh.tails.len()
            && self.tails.iter().all(Tails::has_shape)
            && self.influence.len() == fresh.influence.len()
            && self.influence.iter().all(Influence::has_shape)
            && self.health.is_some() == fresh.health.is_some()
            && self.health.as_ref().is_none_or(|h| h.has_shape(k))
            && self.arch_lm.len() == fresh.arch_lm.len()
            && self
                .arch_lm
                .iter()
                .all(|a| a.has_shape(spec.arch_lm_lags_or_default()))
            && self.white.len() == fresh.white.len()
            && self
                .white
                .iter()
                .all(|w| w.has_shape(k, spec.white_interaction_terms_or_default()))
            && self.spiegelhalter.len() == fresh.spiegelhalter.len()
            && self.spiegelhalter.iter().all(Spiegelhalter::has_shape)
            && self.influence_w.len() == fresh.influence_w.len()
            && self.influence_w.iter().all(Influence::has_shape)
            && self.health_ks.is_some() == fresh.health_ks.is_some()
            && self.health_ks.as_ref().is_none_or(|h| {
                match (spec.feature_ks_rows(), spec.feature_ks_spans()) {
                    (Some((w, r)), _) => h.has_shape(k, w, r, spec.state_cap()),
                    (None, Some((w, r))) => h.has_shape_clock(k, w, r),
                    (None, None) => false,
                }
            })
            && self
                .specification
                .iter()
                .zip(&fresh.specification)
                .all(|(s, f)| match spec.specification_clock() {
                    Some(_) => s.has_shape_clock(f),
                    None => s.has_shape(k, spec.ljung_box_skip(), spec.ljung_box_lags_kept(), nw),
                })
            && match cal_clock {
                Some((bw, bw_ns)) => self
                    .calibration
                    .iter()
                    .all(|c| c.has_shape_clock(bw, bw_ns)),
                None => self.calibration.iter().all(|c| c.has_shape(nw)),
            }
            && match spec.breaks_clock() {
                Some((bw, bw_ns)) => self.breaks.iter().all(|b| b.has_shape_clock(bw, bw_ns)),
                None => self.breaks.iter().all(|b| b.has_shape(nw)),
            }
            && self.twin.iter().all(|t| t.has_shape(k))
            && self.windows_fit(fresh)
            && {
                let types = spec.robust_se_types_parsed();
                let tau = spec.robust_se_quantile();
                self.sandwich.iter().zip(&fresh.sandwich).all(|(s, f)| {
                    s.has_cover()
                        && s.has_shape_full(k, spec.fit_intercept, lags, types.as_deref(), tau)
                        && s.clock_fits(f)
                })
            }
    }

    /// Whether each reader of the horizon reads the window `fresh`'s does
    /// beside Bartlett's ([`rheon_core::HacKernel`]): a state saved under
    /// another window has sums of another meaning.
    fn windows_fit(&self, fresh: &Self) -> bool {
        fn same<T>(a: &[T], b: &[T], w: impl Fn(&T) -> Option<rheon_core::LagKernel>) -> bool {
            a.iter().zip(b).all(|(x, y)| w(x) == w(y))
        }
        same(&self.calibration, &fresh.calibration, Calibration::window)
            && same(&self.coverage, &fresh.coverage, Coverage::window)
            && same(&self.breaks, &fresh.breaks, Breaks::window)
            && same(
                &self.specification,
                &fresh.specification,
                Specification::window,
            )
    }

    /// The loader of a state saved before [`COVER_FROM_SCHEMA`] (rule 5's
    /// forty-seventh exception): each robust sandwich, whose bread and meat
    /// folded the same rows, from readiness, is given its coverage sums at
    /// 0, a scale of 1, so its standard errors at the load are the ones it
    /// was saved with. From the load its bread folds every learned row.
    pub fn seed_cover(&mut self) {
        self.sandwich.iter_mut().for_each(Sandwich::seed_cover);
    }

    /// The loader of a state saved before [`FACTOR_FROM_SCHEMA`] (rule 5's
    /// sixty-third exception): each breaks slot under a horizon kept lag
    /// products of its terms, not centred and at the breaks' own memory,
    /// which are not read under the new factor's meaning. Its factor's sums
    /// and ring restart at 0 and empty, the clock ring keeping its place;
    /// every other sum goes on.
    pub fn restart_factor(&mut self) {
        self.breaks.iter_mut().for_each(Breaks::restart_factor);
    }

    /// Give the readers of the horizon on the clock -- each breaks slot,
    /// each specification set and each robust sandwich -- this spec's
    /// forms on the clock, empty ([`Breaks::adopt_clock`],
    /// [`Specification::adopt_clock`], [`Sandwich::adopt_clock`]), where the
    /// set was saved before the horizon was read and its calibration keeps
    /// the clock it read then. The three tests the horizon withholds
    /// ([`Spec::independence_withheld`]) drop their sums. Every other
    /// accumulator and sum goes on.
    pub fn adopt_clock_forms(&mut self, spec: &Spec) {
        let n = self
            .breaks
            .len()
            .max(self.specification.len())
            .max(self.sandwich.len());
        let fresh = Self::new(spec, n);
        for (b, f) in self.breaks.iter_mut().zip(&fresh.breaks) {
            b.adopt_clock(f);
        }
        for (s, f) in self.specification.iter_mut().zip(&fresh.specification) {
            s.adopt_clock(f);
        }
        for (s, f) in self.sandwich.iter_mut().zip(&fresh.sandwich) {
            s.adopt_clock(f);
        }
        if spec.independence_withheld() {
            self.arch_lm = Vec::new();
            self.white = Vec::new();
            self.spiegelhalter = Vec::new();
        }
    }

    /// Whether the calibration (or a quantile fit's coverage) holds its
    /// clock-duration accumulator: a state of a clocked `embargo` saved by
    /// 2.1.0 or later. A release before read no horizon in it.
    pub fn holds_calibration_clock(&self) -> bool {
        self.calibration.iter().any(Calibration::holds_clock)
            || self.coverage.iter().any(Coverage::holds_clock)
    }

    /// Whether any of those accumulators holds its form on the clock: a
    /// breaks' clock ring, RESET's ring, or a sandwich's lags on the clock.
    /// A state saved before the diagnostics read a clocked `embargo` as the
    /// target's horizon holds none, at any schema.
    pub fn holds_clock_forms(&self) -> bool {
        self.breaks.iter().any(|b| b.clock().is_some())
            || self.specification.iter().any(|s| s.clock_ring().is_some())
            || self.sandwich.iter().any(|s| s.clock().is_some())
    }

    /// A capped gap or a session change. The tests whose null is whiteness
    /// in the order scored (Ljung and Box's, ARCH LM) start their lags
    /// over. The long-run variances go on: a pair across the gap still
    /// overlaps where the target's horizon spans it, and dropping a pair
    /// that overlaps reads the variance short, where keeping one that does
    /// not adds noise of mean 0. Only a reset empties them.
    pub fn clear_lags(&mut self) {
        self.specification.iter_mut().for_each(Specification::cut);
        self.arch_lm.iter_mut().for_each(ArchLm::clear_lags);
        self.calibration.iter_mut().for_each(Calibration::cut);
        self.coverage.iter_mut().for_each(Coverage::cut);
    }

    /// A session change: the cluster-robust member's open cluster closes
    /// (each session one cluster).
    pub fn close_cluster(&mut self) {
        self.sandwich.iter_mut().for_each(Sandwich::close_cluster);
    }

    /// Slot `slot`'s penalty at its sandwich's weight sum, written into `p`:
    /// `None` where the fit adds none, or the sandwich does not know its
    /// weight sum (a state saved before it kept one, whose bread is read as
    /// it was).
    fn penalty_of<'p>(
        cfg: &CheckCfg,
        s: &Sandwich,
        slot: usize,
        pen: &BreadPenalty<'_>,
        p: &'p mut Vec<f64>,
    ) -> Option<Penalty<'p>> {
        let w = s.weight_sum(cfg.plain_bread)?;
        let (any, refined) = pen(slot, w, p);
        (any && p.len() == cfg.width).then_some(Penalty { diag: p, refined })
    }

    /// Every slot's robust standard errors for a specific HC variant
    /// (`hc0` or `hc2`), flattened in `coef`'s layout: `None` until any slot has one.
    pub fn robust_se_type(
        &self,
        cfg: &CheckCfg,
        kind: RobustSeType,
        pen: &BreadPenalty<'_>,
    ) -> Option<Vec<f64>> {
        if self.sandwich.is_empty() {
            return None;
        }
        let nc = cfg.combo_features.len().max(1);
        let width = cfg.width;
        let mut any = false;
        let mut out = Vec::with_capacity(self.sandwich.len() * width);
        let mut p = Vec::new();
        for (slot, s) in self.sandwich.iter().enumerate() {
            let pen = Self::penalty_of(cfg, s, slot, pen, &mut p);
            match cfg
                .combo_features
                .get(slot % nc)
                .and_then(|idx| s.standard_errors_of_penalized(idx, kind, pen))
            {
                Some(v) => {
                    any = true;
                    out.extend(v);
                }
                None => out.extend(std::iter::repeat_n(f64::NAN, width)),
            }
        }
        any.then_some(out)
    }

    /// [`Self::robust_se`] without lags and, where `hac`, with them, each
    /// slot's two reads against one factor of its bread: to the bit the two
    /// calls' own.
    pub fn robust_se_both(
        &self,
        cfg: &CheckCfg,
        hac: bool,
        pen: &BreadPenalty<'_>,
    ) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
        if self.sandwich.is_empty() {
            return (None, None);
        }
        let nc = cfg.combo_features.len().max(1);
        let width = cfg.width;
        let (mut any_plain, mut any_hac) = (false, false);
        let mut plain = Vec::with_capacity(self.sandwich.len() * width);
        let mut lagged = Vec::with_capacity(if hac { self.sandwich.len() * width } else { 0 });
        let mut p = Vec::new();
        for (slot, s) in self.sandwich.iter().enumerate() {
            let pen = Self::penalty_of(cfg, s, slot, pen, &mut p);
            let (a, b) = cfg
                .combo_features
                .get(slot % nc)
                .map_or((None, None), |idx| s.standard_errors_both(idx, hac, pen));
            match a {
                Some(v) => {
                    any_plain = true;
                    plain.extend(v);
                }
                None => plain.extend(std::iter::repeat_n(f64::NAN, width)),
            }
            if hac {
                match b {
                    Some(v) => {
                        any_hac = true;
                        lagged.extend(v);
                    }
                    None => lagged.extend(std::iter::repeat_n(f64::NAN, width)),
                }
            }
        }
        (any_plain.then_some(plain), any_hac.then_some(lagged))
    }

    /// Every slot's robust standard errors, flattened in `coef`'s layout,
    /// HC0's or (`hac`) Newey and West's: `None` until any slot has one.
    pub fn robust_se(&self, cfg: &CheckCfg, hac: bool, pen: &BreadPenalty<'_>) -> Option<Vec<f64>> {
        if self.sandwich.is_empty() {
            return None;
        }
        let nc = cfg.combo_features.len().max(1);
        let width = cfg.width;
        let mut any = false;
        let mut out = Vec::with_capacity(self.sandwich.len() * width);
        let mut p = Vec::new();
        for (slot, s) in self.sandwich.iter().enumerate() {
            let pen = Self::penalty_of(cfg, s, slot, pen, &mut p);
            match cfg
                .combo_features
                .get(slot % nc)
                .and_then(|idx| s.standard_errors_penalized(idx, hac, pen))
            {
                Some(v) => {
                    any = true;
                    out.extend(v);
                }
                None => out.extend(std::iter::repeat_n(f64::NAN, width)),
            }
        }
        any.then_some(out)
    }

    /// Each slot's recursive residual into `v`, under `emit_breaks`:
    /// `resid / error_inflation`, 1 standing in for the inflation on a model
    /// without one, and NaN where there is no residual or the inflation is
    /// not finite (a model that has not solved). Under `emit_breaks` its
    /// studentized residual follows, slot `s` at `n + s` of the `n` slots,
    /// [`Breaks::studentized`]'s against the spread before the row (NaN
    /// for none): read once here, for the row's output and its learning.
    pub fn recursive(&self, row: &RowView<'_>, v: &mut Vec<f64>) {
        v.clear();
        if self.breaks.is_empty() && self.tails.is_empty() {
            return;
        }
        v.extend(row.resid.iter().enumerate().map(|(slot, &r)| {
            let infl = row
                .inflation
                .map_or(1.0, |v| v.get(slot).copied().unwrap_or(f64::NAN));
            if r.is_finite() && infl.is_finite() && infl > 0.0 {
                r / infl
            } else {
                f64::NAN
            }
        }));
        let n = v.len();
        for (slot, b) in self.breaks.iter().enumerate() {
            let z = v
                .get(slot)
                .and_then(|&r| b.studentized(r))
                .unwrap_or(f64::NAN);
            v.push(z);
        }
        debug_assert!(self.breaks.is_empty() || v.len() == 2 * n);
    }

    /// The studentized residual [`Self::recursive`] read for `slot` of `n`.
    fn studentized_of(rec: &[f64], n: usize, slot: usize) -> Option<f64> {
        rec.get(n + slot).copied().filter(|z| !z.is_nan())
    }

    /// Write the values each slot reads before the row -- the row's own
    /// studentized residual, from its recursive residual `rec`, beside the
    /// sums before it -- value `v` of slot `s` at `(v·n_slots + s)·n_rows +
    /// ri` of `out`, the instance's block.
    #[allow(clippy::too_many_arguments)]
    pub fn read(
        &self,
        cfg: &CheckCfg,
        row: &RowView<'_>,
        rec: &[f64],
        n_slots: usize,
        n_rows: usize,
        ri: usize,
        out: &mut [f64],
    ) {
        let mut put = |v: usize, slot: usize, x: Option<f64>| {
            out[(v * n_slots + slot) * n_rows + ri] = x.unwrap_or(f64::NAN);
        };
        let mut v = 0;
        let [no_spiegelhalter, no_arch_lm, no_white] = cfg.withheld;
        if !self.calibration.is_empty() {
            for (slot, c) in self.calibration.iter().enumerate() {
                put(v, slot, c.slope());
                put(v + 1, slot, c.intercept());
                put(v + 2, slot, c.wald());
            }
            v += 3;
        }
        if !self.coverage.is_empty() {
            for (slot, c) in self.coverage.iter().enumerate() {
                put(v, slot, c.coverage());
                put(v + 1, slot, c.wald());
            }
            v += 2;
        }
        if !self.spiegelhalter.is_empty() {
            for (slot, s) in self.spiegelhalter.iter().enumerate() {
                put(v, slot, s.z());
            }
            v += 1;
        } else if no_spiegelhalter {
            (0..n_slots).for_each(|slot| put(v, slot, None));
            v += 1;
        }
        if !self.breaks.is_empty() {
            let nc = cfg.combo_features.len().max(1);
            for (slot, b) in self.breaks.iter().enumerate() {
                put(v, slot, Self::studentized_of(rec, self.breaks.len(), slot));
                // Each null's share as far as the sums have filled: a young
                // sum is mostly its plain variance (task 278, D-B5).
                let x = b.elapsed();
                let share = cfg.cusum_absorber.map_or(1.0, |(window, h_fit)| {
                    rheon_core::cusum_null_at(window, h_fit, cfg.h_breaks, x)
                });
                let share = match row.of_robust.and_then(|v| v.get(slot / nc)) {
                    Some(&left) if cfg.quantile.is_some() => {
                        rheon_core::cusum_null_smoothed(share, left)
                    }
                    _ => share,
                };
                let sq_share = rheon_core::cusum_sq_null_at(cfg.h_breaks, x, b.scale_lead(x));
                put(v + 1, slot, b.cusum(share));
                put(v + 2, slot, b.cusum_sq(sq_share));
                // Under a horizon the noise's variance is the long-run one,
                // read from the slot's own studentized residuals -- on a
                // quantile fit too, whose CUSUM sums indicators (review
                // round 7, A-2).
                // Read through `F(k, ν)` at the factor's degrees of freedom
                // and mapped onto `chi2(k)`'s scale.
                let wald = self.twin.get(slot / nc).and_then(|t| {
                    let idx = cfg.combo_features.get(slot % nc)?;
                    if cfg.nw > 0 || b.clock().is_some() {
                        let (f, nu) = b.long_run_residuals()?;
                        let k = idx.len() + usize::from(cfg.intercept);
                        rheon_core::wald_on_chi2(t.wald(idx, cfg.intercept, f)?, k, nu)
                    } else {
                        t.wald(idx, cfg.intercept, 1.0)
                    }
                });
                put(v + 3, slot, wald);
            }
            v += 4;
        }
        if !self.specification.is_empty() {
            let nc = cfg.combo_features.len().max(1);
            // Box and Pierce's form under a memory that forgets, Ljung and
            // Box's run once (review round 6, B-3).
            let forget = match cfg.specification {
                Decay::Halflife(h) => h.is_finite(),
                Decay::Lam(l) => l < 1.0,
            };
            for (slot, s) in self.specification.iter().enumerate() {
                put(v, slot, s.ljung_box(forget));
                let idx = cfg.combo_features.get(slot % nc);
                put(v + 1, slot, idx.and_then(|idx| s.breusch_pagan(idx)));
                put(v + 2, slot, s.reset());
            }
            v += 3;
        }
        if !self.arch_lm.is_empty() {
            for (slot, a) in self.arch_lm.iter().enumerate() {
                put(v, slot, a.lm());
            }
            v += 1;
        } else if no_arch_lm {
            (0..n_slots).for_each(|slot| put(v, slot, None));
            v += 1;
        }
        if !self.white.is_empty() {
            let nc = cfg.combo_features.len().max(1);
            for (slot, wt) in self.white.iter().enumerate() {
                let idx = cfg.combo_features.get(slot % nc);
                put(v, slot, idx.and_then(|idx| wt.lm(idx)));
            }
            v += 1;
        } else if no_white {
            (0..n_slots).for_each(|slot| put(v, slot, None));
            v += 1;
        }
        if !self.tails.is_empty() {
            for (slot, t) in self.tails.iter().enumerate() {
                put(v, slot, t.skew());
                put(v + 1, slot, t.kurtosis());
                put(v + 2, slot, t.jarque_bera());
            }
            v += 3;
        }
        if !self.influence.is_empty() {
            for (slot, i) in self.influence.iter().enumerate() {
                let (e, infl) = row.resid_and_inflation(slot);
                put(v, slot, i.of(e, infl));
            }
            v += 1;
        }
        if cfg.emit_cooks_distance && !self.influence_w.is_empty() {
            let nc = cfg.combo_features.len().max(1);
            let w_row = row.weight_at(cfg.influence);
            let w_score = if w_row > 0.0 { w_row } else { 1.0 };
            let lam = cfg.influence.factor(row.score_d);
            for (slot, i) in self.influence_w.iter().enumerate() {
                let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
                let h_unit = row
                    .gram_h
                    .and_then(|g| g.get(slot).copied())
                    .unwrap_or(f64::NAN);
                // The fit's free coefficients: each equality constraint
                // fixes one.
                let k_slot = cfg
                    .combo_features
                    .get(slot % nc)
                    .map_or(cfg.width, |idx| idx.len() + usize::from(cfg.intercept))
                    .saturating_sub(cfg.n_constraints)
                    .max(1);
                put(v, slot, i.cooks_distance(e, h_unit, w_score, lam, k_slot));
            }
            v += 1;
        }
        let _ = v;
    }

    /// Every slot's per-coefficient DFBETAS for this row, flattened in `coef`'s
    /// layout: `None` until any slot has a finite entry.
    pub fn dfbetas(&self, cfg: &CheckCfg, row: &RowView<'_>, n_slots: usize) -> Option<Vec<f64>> {
        if self.influence_w.is_empty() {
            return None;
        }
        let (Some(gram_h), Some(g_inv_x), Some(diag)) =
            (row.gram_h, row.gram_g_inv_x, row.gram_diag)
        else {
            return None;
        };
        let width = cfg.width;
        let w_row = row.weight_at(cfg.influence);
        let w_score = if w_row > 0.0 { w_row } else { 1.0 };
        let mut out = vec![f64::NAN; n_slots * width];
        let mut any = false;
        for (slot, i) in self.influence_w.iter().enumerate().take(n_slots) {
            let base = slot * width;
            if base + width > g_inv_x.len() || base + width > diag.len() {
                continue;
            }
            let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
            let h_unit = gram_h.get(slot).copied().unwrap_or(f64::NAN);
            any |= i.dfbetas_into(
                e,
                h_unit,
                w_score,
                &g_inv_x[base..base + width],
                &diag[base..base + width],
                &mut out[base..base + width],
            );
        }
        any.then_some(out)
    }

    /// Write each feature's health before the row, under
    /// `emit_feature_health`: the spread ratio of feature `i` at `(i·n_rows
    /// + ri)` of `out`, its mean shift `k` blocks on.
    pub fn read_health(&self, k: usize, n_rows: usize, ri: usize, out: &mut [f64]) {
        let Some(h) = &self.health else { return };
        for i in 0..k {
            let (ratio, shift) = h.read(i).unzip();
            out[i * n_rows + ri] = ratio.unwrap_or(f64::NAN);
            out[(k + i) * n_rows + ri] = shift.unwrap_or(f64::NAN);
        }
    }

    /// Write each feature's two-sample KS statistic and p-value before the row,
    /// under `feature_ks_window_rows` / `feature_ks_recent_rows`: `ks_stat` at `(i·n_rows
    /// + ri)` of `out`, `ks_p` `k` blocks on. Under the clock form the row is
    /// read at its `stamp` (else the last moved on by `score_d`), and the two
    /// samples' sizes follow at blocks `2k` and `2k + 1`.
    pub fn read_health_ks(
        &mut self,
        k: usize,
        n_rows: usize,
        ri: usize,
        (score_d, stamp): (f64, Option<Stamp>),
        out: &mut [f64],
    ) {
        let Some(h) = self.health_ks.as_mut() else {
            return;
        };
        if let Some(b) = h.bounds_at(score_d, stamp) {
            for i in 0..k {
                let (stat, p) = h.read_at(i, b).unzip();
                out[i * n_rows + ri] = stat.unwrap_or(f64::NAN);
                out[(k + i) * n_rows + ri] = p.unwrap_or(f64::NAN);
            }
            let (n_ref, n_recent) = b.counts();
            out[2 * k * n_rows + ri] = n_ref as f64;
            out[(2 * k + 1) * n_rows + ri] = n_recent as f64;
            return;
        }
        for i in 0..k {
            let (stat, p) = h.read(i).unzip();
            out[i * n_rows + ri] = stat.unwrap_or(f64::NAN);
            out[(k + i) * n_rows + ri] = p.unwrap_or(f64::NAN);
        }
    }

    /// The clock-form feature KS rings' bytes, 0 without them.
    pub fn ks_bytes(&self) -> u64 {
        self.health_ks
            .as_ref()
            .map_or(0, FeatureHealthKs::state_bytes)
    }

    /// The clock-form feature KS rings past their cap: `(bytes, cap)`.
    pub fn ks_over_cap(&self) -> Option<(u64, u64)> {
        self.health_ks.as_ref()?.state_over_cap()
    }

    /// Whether `rows` learned rows could take the clock-form feature KS
    /// rings past their cap: a row adds at most one row of them.
    pub fn ks_could_pass(&self, rows: u64) -> bool {
        self.health_ks.as_ref().is_some_and(|h| {
            h.cap_bytes().is_some_and(|cap| {
                h.state_bytes().saturating_add(
                    rheon_core::feature_ks_clock_row_bytes(h.n_features()).saturating_mul(rows),
                ) > cap
            })
        })
    }

    /// Shadow-bounded version of [`Self::ks_could_pass`].
    pub fn ks_could_pass_bounded(
        &self,
        pending: u64,
        mut bound_rows: impl FnMut(rheon_core::ClockSpanBound) -> u64,
    ) -> bool {
        self.health_ks.as_ref().is_some_and(|h| {
            let (Some(cap), Some((span, span_ns))) = (h.cap_bytes(), h.clock_span()) else {
                return false;
            };
            let add = bound_rows(rheon_core::ClockSpanBound {
                span,
                span_ns,
                inclusive: false,
                clears_on_gap: false,
            })
            .saturating_add(pending);
            h.state_bytes().saturating_add(
                rheon_core::feature_ks_clock_row_bytes(h.n_features()).saturating_mul(add),
            ) > cap
        })
    }

    /// Maximum bytes the clock-form feature KS rings can add over a chunk
    /// bounded by `bound_rows`, plus `pending` embargo-held rows.
    pub fn ks_max_added_bytes(
        &self,
        pending: u64,
        mut bound_rows: impl FnMut(rheon_core::ClockSpanBound) -> u64,
    ) -> u64 {
        self.health_ks
            .as_ref()
            .and_then(|h| {
                let (span, span_ns) = h.clock_span()?;
                let add = bound_rows(rheon_core::ClockSpanBound {
                    span,
                    span_ns,
                    inclusive: false,
                    clears_on_gap: false,
                })
                .saturating_add(pending);
                Some(rheon_core::feature_ks_clock_row_bytes(h.n_features()).saturating_mul(add))
            })
            .unwrap_or(0)
    }

    /// Whether the clock-form feature KS rings hold the half-cap latch,
    /// `None` without them.
    pub fn ks_warned(&self) -> Option<bool> {
        self.health_ks.as_ref()?.warned()
    }

    /// Set the clock-form feature KS rings' half-cap latch.
    pub fn mark_ks_warned(&mut self) {
        if let Some(h) = self.health_ks.as_mut() {
            h.mark_warned();
        }
    }

    /// Hold the clock-form feature KS rings to the caller's cap, as a load
    /// does, and `(held, cap)` where they already hold more.
    pub fn set_ks_cap(&mut self, cap: u64) -> Option<(u64, u64)> {
        let h = self.health_ks.as_mut()?;
        h.set_cap(cap);
        let held = h.state_bytes();
        (h.is_clocked() && held > cap).then_some((held, cap))
    }

    /// The half-cap warning the clock-form feature KS rings raised on the
    /// last row, taken: `(bytes, cap)`.
    pub fn take_ks_warning(&mut self) -> Option<(u64, u64)> {
        self.health_ks.as_mut()?.take_state_warning()
    }

    /// The first calibration or coverage accumulator whose clock-HAC ring a
    /// row would have taken past its per-slot byte cap.
    pub fn calibration_over_cap(&self) -> Option<(u64, u64)> {
        self.calibration
            .iter()
            .find_map(Calibration::state_over_cap)
            .or_else(|| self.coverage.iter().find_map(Coverage::state_over_cap))
            .or_else(|| self.rings().find_map(ClockKernel::state_over_cap))
    }

    /// The exact clock rings this instance holds: the calibration's and the
    /// diagnostics'.
    pub fn clock_ring_count(&self) -> usize {
        self.ring_states().count()
    }

    /// What this instance's exact clock rings are called in a message.
    pub fn clock_rings_words(&self) -> &'static str {
        if self.rings().next().is_some() {
            "the diagnostics' clock rings"
        } else {
            "the calibration's clock rings"
        }
    }

    /// The diagnostics' exact clock rings beside the calibration's: the
    /// CUSUMs' and RESET's, under a horizon on the clock.
    fn rings(&self) -> impl Iterator<Item = &ClockKernel> {
        self.breaks.iter().filter_map(Breaks::clock).chain(
            self.specification
                .iter()
                .filter_map(Specification::clock_ring),
        )
    }

    fn rings_mut(&mut self) -> impl Iterator<Item = &mut ClockKernel> {
        self.breaks.iter_mut().filter_map(Breaks::clock_mut).chain(
            self.specification
                .iter_mut()
                .filter_map(Specification::clock_ring_mut),
        )
    }

    /// Every exact clock ring's `(held, row_bytes, cap, span, span_ns)`, the
    /// calibration's and the diagnostics'.
    fn ring_specs(&self) -> impl Iterator<Item = (u64, u64, u64, f64, Option<i128>)> {
        self.calibration
            .iter()
            .filter_map(|c| {
                let (held, cap) = c.clock_state()?;
                let (span, span_ns) = c.clock_span()?;
                Some((held, rheon_core::CLOCK_HAC_ENTRY_BYTES, cap, span, span_ns))
            })
            .chain(self.coverage.iter().filter_map(|c| {
                let (held, cap) = c.clock_state()?;
                let (span, span_ns) = c.clock_span()?;
                Some((
                    held,
                    rheon_core::CLOCK_COVERAGE_HAC_ENTRY_BYTES,
                    cap,
                    span,
                    span_ns,
                ))
            }))
            .chain(self.rings().map(|r| {
                let (span, span_ns) = r.span();
                (r.state_bytes(), r.row_bytes(), r.cap_bytes(), span, span_ns)
            }))
    }

    /// Every exact clock ring's `(held, row_bytes, cap)`, the calibration's
    /// and the diagnostics'.
    fn ring_entries(&self) -> impl Iterator<Item = (u64, u64, u64)> {
        self.ring_specs()
            .map(|(held, entry, cap, _, _)| (held, entry, cap))
    }

    /// Every ring's `(held, cap)`, the calibration's and the diagnostics'.
    fn ring_states(&self) -> impl Iterator<Item = (u64, u64)> {
        self.ring_entries().map(|(held, _, cap)| (held, cap))
    }

    /// Hold every clock ring to the caller's per-slot cap, as a load does
    /// (a cap is a setting of the run; review 584, P5-1), and the first
    /// ring that already holds more: `(held, cap)`.
    pub fn set_clock_caps(&mut self, per_slot: u64) -> Option<(u64, u64)> {
        self.calibration
            .iter_mut()
            .for_each(|c| c.set_clock_cap(per_slot));
        self.coverage
            .iter_mut()
            .for_each(|c| c.set_clock_cap(per_slot));
        self.rings_mut().for_each(|r| r.set_cap(per_slot));
        self.ring_states().find(|&(held, cap)| held > cap)
    }

    /// Whether `rows` learned rows could take a clock ring past its cap: a
    /// row adds at most one entry to each (review 584, P5-1).
    pub fn clock_could_pass(&self, rows: u64) -> bool {
        self.ring_entries()
            .any(|(held, entry, cap)| held.saturating_add(entry.saturating_mul(rows)) > cap)
    }

    /// The most one learned row adds across every exact clock ring held by
    /// this instance: the calibration's, the coverage's and the diagnostics'.
    pub fn clock_row_bytes(&self) -> u64 {
        self.ring_entries()
            .map(|(_, entry, _)| entry)
            .fold(0, u64::saturating_add)
    }

    /// Shadow-bounded version of [`Self::clock_could_pass`].
    pub fn clock_could_pass_bounded(
        &self,
        pending: u64,
        mut bound_rows: impl FnMut(rheon_core::ClockSpanBound) -> u64,
    ) -> bool {
        self.ring_specs().any(|(held, entry, cap, span, span_ns)| {
            let add = bound_rows(rheon_core::ClockSpanBound {
                span,
                span_ns,
                inclusive: false,
                clears_on_gap: true,
            })
            .saturating_add(pending);
            held.saturating_add(entry.saturating_mul(add)) > cap
        })
    }

    /// Maximum bytes all exact clock rings on this instance can add over a
    /// chunk bounded by `bound_rows`, plus `pending` embargo-held rows.
    pub fn clock_max_added_bytes(
        &self,
        pending: u64,
        mut bound_rows: impl FnMut(rheon_core::ClockSpanBound) -> u64,
    ) -> u64 {
        self.ring_specs()
            .map(|(_, entry, _, span, span_ns)| {
                let add = bound_rows(rheon_core::ClockSpanBound {
                    span,
                    span_ns,
                    inclusive: false,
                    clears_on_gap: true,
                })
                .saturating_add(pending);
                entry.saturating_mul(add)
            })
            .fold(0, u64::saturating_add)
    }

    /// Whether a clock ring holds the half-cap latch, `None` without one.
    pub fn clock_warned(&self) -> Option<bool> {
        self.calibration
            .iter()
            .filter_map(Calibration::clock_warned)
            .chain(self.coverage.iter().filter_map(Coverage::clock_warned))
            .chain(self.rings().map(ClockKernel::warned))
            .reduce(|a, b| a || b)
    }

    /// Set every clock ring's half-cap latch, with no warning of its own.
    pub fn mark_clock_warned(&mut self) {
        self.calibration
            .iter_mut()
            .for_each(Calibration::mark_clock_warned);
        self.coverage
            .iter_mut()
            .for_each(Coverage::mark_clock_warned);
        self.rings_mut().for_each(ClockKernel::mark_warned);
    }

    /// The clock rings' bytes, summed over the slots.
    pub fn clock_bytes(&self) -> u64 {
        self.ring_states()
            .map(|(held, _)| held)
            .fold(0, u64::saturating_add)
    }

    /// Fold one learned row: `row` and its recursive residuals `rec`, the
    /// row's clock step and stamp; each accumulator takes the row's weight
    /// at its own memory ([`RowView::weight_at`]). A slot with no prediction or no
    /// target, and a row of weight 0, only age (CLAUDE.md hard rule 9). Until
    /// the instance is `ready` (task 232 (1)) a row's residuals only age the
    /// accumulators that read them; the twin fits and the feature health,
    /// which read the target and the features alone, fold it.
    ///
    /// Returns the first half-cap state warning raised by a clocked-embargo
    /// calibration HAC accumulator on this row, if any.
    #[allow(clippy::too_many_arguments)]
    pub fn learn(
        &mut self,
        cfg: &CheckCfg,
        d_clock: f64,
        (decayed, elapsed): (Option<Stamp>, Option<Stamp>),
        row: &RowView<'_>,
        rec: &[f64],
        ready: bool,
    ) -> Option<(u64, u64)> {
        let nc = row.nc.max(1);
        // The long-run variances weigh their pairs on the elapsed clock,
        // where a look-ahead target's residuals overlap; their memory stays
        // on the decayed clock, `d_clock`'s.
        let stamp = elapsed.or(decayed);
        // The weight the residuals fold at, at a memory: none before the
        // instance is ready, which only ages them.
        let wd = |decay: Decay| if ready { row.weight_at(decay) } else { 0.0 };
        let mut cal_warn: Option<(u64, u64)> = None;
        let mut had_clock_warn = false;
        if !self.calibration.is_empty() {
            let lam = cfg.calibration.factor(d_clock);
            let wd = wd(cfg.calibration);
            for (slot, c) in self.calibration.iter_mut().enumerate() {
                had_clock_warn |= c.clock_warned() == Some(true);
                let y = row.ys.get(slot / nc).copied().flatten().unwrap_or(f64::NAN);
                c.to_elapsed((decayed, elapsed));
                c.update_at(row.preds[slot], y, lam, wd, d_clock, stamp);
                if let Some(warn) = c.take_state_warning()
                    && cal_warn.is_none()
                {
                    cal_warn = Some(warn);
                }
            }
        }
        if !self.coverage.is_empty() {
            let lam = cfg.calibration.factor(d_clock);
            let wd = wd(cfg.calibration);
            for (slot, c) in self.coverage.iter_mut().enumerate() {
                had_clock_warn |= c.clock_warned() == Some(true);
                let y = row.ys.get(slot / nc).copied().flatten().unwrap_or(f64::NAN);
                c.to_elapsed((decayed, elapsed));
                c.update_at(row.preds[slot], y, lam, wd, d_clock, stamp);
                if let Some(warn) = c.take_state_warning()
                    && cal_warn.is_none()
                {
                    cal_warn = Some(warn);
                }
            }
        }
        if !self.spiegelhalter.is_empty() {
            let lam = cfg.calibration.factor(d_clock);
            let wd = wd(cfg.calibration);
            for (slot, s) in self.spiegelhalter.iter_mut().enumerate() {
                let y = row.ys.get(slot / nc).copied().flatten().unwrap_or(f64::NAN);
                s.update(row.preds[slot], y, lam, wd);
            }
        }
        // The diagnostics' clocks move with a row of weight above 0 alone
        // (hard rule 9).
        if row.w > 0.0 {
            for b in &mut self.breaks {
                b.hand_clock(d_clock, stamp);
            }
            for s in &mut self.specification {
                s.hand_clock(d_clock, stamp);
            }
            for s in &mut self.sandwich {
                s.hand_clock(d_clock, stamp);
            }
        }
        if !self.breaks.is_empty() {
            let lam = cfg.breaks.factor(d_clock);
            // `cusum_sq`'s null reads a memory four times the breaks'.
            let wd_two = if ready {
                row.weights_at(cfg.breaks)
            } else {
                (0.0, 0.0)
            };
            let n_breaks = self.breaks.len();
            for (slot, b) in self.breaks.iter_mut().enumerate() {
                had_clock_warn |= b.clock().is_some_and(ClockKernel::warned);
                // A quantile fit's CUSUM sums its standardized indicator.
                let c = cfg.quantile.and_then(|q| {
                    let y = row.ys.get(slot / nc).copied().flatten()?;
                    let p = row.preds[slot];
                    (p.is_finite() && y.is_finite())
                        .then(|| (f64::from(u8::from(y < p)) - q) / (q * (1.0 - q)).sqrt())
                });
                let z = Self::studentized_of(rec, n_breaks, slot);
                b.update_studentized(
                    rec.get(slot).copied().unwrap_or(f64::NAN),
                    z,
                    lam,
                    wd_two,
                    c,
                );
            }
            // The twin fits read the target and the features alone, and
            // fold every row, ready or not.
            let w_two = row.weights_at(cfg.breaks);
            for (t, fit) in self.twin.iter_mut().enumerate() {
                let y = row.ys.get(t).copied().flatten().unwrap_or(f64::NAN);
                fit.update_aged(row.xs, y, lam, w_two);
            }
        }
        if let Some(h) = self.health.as_mut() {
            h.update_aged(
                row.xs,
                cfg.health.factor(d_clock),
                row.weights_at(cfg.health),
            );
        }
        // A window of rows by count, which no decay discounts: the row's own
        // weight.
        if let Some(h) = self.health_ks.as_mut() {
            h.update_at(row.xs, row.w, d_clock, stamp);
        }
        if !self.influence.is_empty() {
            let lam = cfg.influence.factor(d_clock);
            let wd = wd(cfg.influence);
            for (slot, i) in self.influence.iter_mut().enumerate() {
                let (e, infl) = row.resid_and_inflation(slot);
                i.update(e, infl, lam, wd);
            }
        }
        if !self.influence_w.is_empty() {
            let lam = cfg.influence.factor(d_clock);
            let wd = wd(cfg.influence);
            for (slot, i) in self.influence_w.iter_mut().enumerate() {
                let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
                let h_unit = row
                    .gram_h
                    .and_then(|g| g.get(slot).copied())
                    .unwrap_or_else(|| {
                        let infl = row
                            .inflation
                            .and_then(|v| v.get(slot).copied())
                            .unwrap_or(f64::NAN);
                        if infl.is_finite() && infl >= 1.0 {
                            (infl * infl - 1.0).max(0.0)
                        } else {
                            f64::NAN
                        }
                    });
                i.update_weighted(e, h_unit, lam, wd);
            }
        }
        if !self.tails.is_empty() {
            let lam = cfg.tails.factor(d_clock);
            let wd = wd(cfg.tails);
            for (slot, t) in self.tails.iter_mut().enumerate() {
                t.update(rec.get(slot).copied().unwrap_or(f64::NAN), lam, wd);
            }
        }
        if !self.specification.is_empty() {
            let lam = cfg.specification.factor(d_clock);
            let wd = wd(cfg.specification);
            for (slot, s) in self.specification.iter_mut().enumerate() {
                had_clock_warn |= s.clock_ring().is_some_and(ClockKernel::warned);
                let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
                s.update(row.xs, row.preds[slot], e, lam, wd);
            }
        }
        if !self.arch_lm.is_empty() {
            let lam = cfg.specification.factor(d_clock);
            let wd = wd(cfg.specification);
            for (slot, a) in self.arch_lm.iter_mut().enumerate() {
                let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
                a.update(e, lam, wd);
            }
        }
        if !self.white.is_empty() {
            let lam = cfg.specification.factor(d_clock);
            let wd = wd(cfg.specification);
            for (slot, wt) in self.white.iter_mut().enumerate() {
                let e = row.resid.get(slot).copied().unwrap_or(f64::NAN);
                wt.update(row.xs, e, lam, wd);
            }
        }
        if !self.sandwich.is_empty() {
            let lam = cfg.robust.factor(d_clock);
            // The bread folds every row the fit learns, the meat a row with
            // a residual from readiness, and each meat is read over the
            // share of the squared weight it folded (PLAN 622; `Cover` in
            // `rheon_core::sandwich`). Folded from readiness, both, the bread
            // was a fit's of the rows since, and the standard errors read
            // 14 times the coefficients' variance a few rows after it.
            // Each row at the sandwich's own memory's decay over its age
            // ([`RowView::weight_at`]; review 2026-12-05, THY-07 (2)).
            let w = row.weight_at(cfg.robust);
            let ready = ready && w > 0.0;
            // `hc2`'s meat divides each residual by the row's own error
            // inflation (review 584, M10-5).
            for (slot, s) in self.sandwich.iter_mut().enumerate() {
                let (e, infl) = row.resid_and_inflation(slot);
                // A row whose target is missing is not learned by that
                // target's fit, so its bread does not take it either.
                let learned = row
                    .ys
                    .get(slot / nc)
                    .copied()
                    .flatten()
                    .is_some_and(f64::is_finite);
                if !learned {
                    s.age(lam);
                    continue;
                }
                // A `huber` fit's score is `ψ(e) = clamp(e, ±c)` and its
                // bread's weight `ψ'(e) = 1{|e| ≤ c}` (review 584, M10-3).
                // A row scored before its target had a scale has no cut, so
                // no ψ: it ages the sums and folds nothing, where folding
                // its raw residual let one draw of a heavy tail (|e| of 57
                // among 20,000 rows of t(2) noise) carry a slope's error 48%
                // above the M-estimator's.
                match row.of_robust.filter(|_| !s.is_quantile()) {
                    // The bread's weight `ψ'` is read from the row's
                    // residual, so a row with none, or none yet scored with
                    // a cut, folds nothing.
                    Some(cuts) => match cuts.get(slot / row.nc.max(1)).copied() {
                        Some(c) if !c.is_nan() && e.is_finite() => {
                            let dpsi = if e.abs() <= c { 1.0 } else { 0.0 };
                            s.update_scored_ready(
                                row.xs,
                                e.clamp(-c, c),
                                dpsi,
                                lam,
                                w,
                                infl,
                                ready,
                            );
                        }
                        _ => s.age(lam),
                    },
                    // A quantile fit's score is `ψ = τ − 1{e ≤ 0}`, over the
                    // density of its errors at the quantile (review 584,
                    // M10-3); its bread `Σ ω z z'` reads no residual.
                    None if s.is_quantile() => {
                        let y = row.preds.get(slot).copied().unwrap_or(f64::NAN) + e;
                        s.update_quantile_ready(row.xs, e, y, lam, w, ready);
                    }
                    None => s.update_scored_ready(row.xs, e, 1.0, lam, w, infl, ready),
                }
            }
        }
        for r in self.rings_mut() {
            if let Some(warn) = r.take_state_warning()
                && cal_warn.is_none()
            {
                cal_warn = Some(warn);
            }
        }
        if had_clock_warn { None } else { cal_warn }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kalman(fit_intercept: bool, halves: &str) -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "targets": ["y"], "features": ["a", "b"],
                "fit_intercept": {fit_intercept},
                "model": {{"type": "kalman", "coef_half_life": {halves}}}}}"#
        ))
        .unwrap()
    }

    /// A `kalman` whose `coef_half_life` list gives each coefficient its
    /// own absorbs a level at the intercept's entry, the list's first.
    /// Without an intercept the first entry is a slope's, and no absorber
    /// is taken: the CUSUM keeps the plain sum, whatever the list says, so
    /// the slope's half-life never reads as the intercept's (task 356).
    #[test]
    fn a_kalman_without_an_intercept_takes_no_level_absorber() {
        let h = Decay::Halflife(20.0);
        let with = CheckCfg::of(&kalman(true, "[30.0, 10.0, 10.0]"), h);
        assert_eq!(with.cusum_absorber, Some((f64::INFINITY, 30.0)));
        for halves in ["[5.0, 10.0]", "[\"inf\", 10.0]", "7.0"] {
            let without = CheckCfg::of(&kalman(false, halves), h);
            assert_eq!(without.cusum_absorber, None, "{halves}");
        }
    }
    fn row<'a>(w: f64, age: f64) -> RowView<'a> {
        RowView {
            preds: &[],
            resid: &[],
            of_robust: None,
            inflation: None,
            gram_h: None,
            gram_g_inv_x: None,
            gram_diag: None,
            w,
            age,
            score_d: 1.0,
            ys: &[],
            xs: &[],
            nc: 1,
        }
    }

    /// A row's weight in a memory is its own, discounted by its age at that
    /// memory's decay where it is older than the newest learned (a late
    /// label's row), and in the pair with the slow memory, whose decay
    /// `slow_factor` takes from the fast one's: a row that is not older, or
    /// whose age is negative, weighs what it is.
    #[test]
    fn a_late_rows_weight_is_discounted_by_its_age_at_each_memory() {
        for decay in [Decay::Halflife(20.0), Decay::Halflife(3.0), Decay::Lam(0.9)] {
            for age in [-5.0, -0.5, 0.0, 0.25, 1.0, 7.0, 90.0] {
                let r = row(2.5, age);
                let f = if age > 0.0 {
                    match decay {
                        Decay::Halflife(h) => 0.5f64.powf(age / h),
                        Decay::Lam(l) => l.powf(age),
                    }
                } else {
                    1.0
                };
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b.abs();
                assert!(close(r.weight_at(decay), 2.5 * f), "{decay:?} {age}");
                let (fast, slow) = r.weights_at(decay);
                assert!(close(fast, 2.5 * f), "{decay:?} {age}");
                let want = 2.5 * if age > 0.0 { f.sqrt().sqrt() } else { 1.0 };
                assert!(close(slow, want), "{decay:?} {age}: {slow} {want}");
            }
        }
    }

    /// The robust covariance's sums fold a row by the target and combination
    /// its slot belongs to: slot `s` is target `s / nc`. Two targets under
    /// two combinations each, the second target missing: its slots only age,
    /// the first's fold, and both combinations of a target fold the same;
    /// under a `huber` fit's cut per target the same, a target with no cut
    /// yet ages, and a residual that is not a number ages.
    #[test]
    fn the_sandwich_folds_a_slot_by_its_target_and_not_its_neighbour() {
        let spec: Spec = serde_json::from_str(
            r#"{"name": "m", "targets": ["y1", "y2"], "features": ["a", "b"],
                "fit_intercept": false, "emit_robust_se": true,
                "model": {"type": "kalman", "coef_half_life": 10.0}}"#,
        )
        .unwrap();
        let cfg = CheckCfg::of(&spec, Decay::Halflife(20.0));
        let nc = 2;
        let n_slots = 4;
        let rec = [0.0; 4];
        let preds = [1.0; 4];
        let learn = |ys: &[Option<f64>], cut: Option<&[f64]>, resid: &[f64]| {
            let mut checks = Checks::new(&spec, n_slots);
            assert_eq!(checks.sandwich.len(), n_slots);
            let fresh = checks.sandwich[0].clone();
            for i in 0..40 {
                let xs = [1.0 + f64::from(i % 5), 2.0 - f64::from(i % 3)];
                let view = RowView {
                    preds: &preds,
                    resid,
                    of_robust: cut,
                    inflation: None,
                    gram_h: None,
                    gram_g_inv_x: None,
                    gram_diag: None,
                    w: 1.0,
                    age: 0.0,
                    score_d: 1.0,
                    ys,
                    xs: &xs,
                    nc,
                };
                checks.learn(&cfg, 1.0, (None, None), &view, &rec, true);
            }
            (checks.sandwich, fresh)
        };
        let resid = [0.5, 0.5, -0.25, -0.25];
        // The second target is missing: its slots age, the first's fold.
        let (s, fresh) = learn(&[Some(1.0), None], None, &resid);
        assert_eq!(s[0], s[1]);
        assert_eq!(s[2], s[3]);
        assert_ne!(s[0], s[2]);
        assert_eq!(s[2], fresh);
        // Both present, the first with a cut and the second without one yet.
        let (s, fresh) = learn(&[Some(1.0), Some(2.0)], Some(&[1.0, f64::NAN]), &resid);
        assert_eq!(s[0], s[1]);
        assert_eq!(s[2], s[3]);
        assert_ne!(s[0], s[2]);
        assert_eq!(s[2], fresh);
        // A cut each, and a residual that is not a number for the second.
        let nan = [0.5, 0.5, f64::NAN, f64::NAN];
        let (s, _) = learn(&[Some(1.0), Some(2.0)], Some(&[1.0, 1.0]), &nan);
        assert_eq!(s[0], s[1]);
        assert_eq!(s[2], s[3]);
        assert_ne!(s[0], s[2]);
        // The same cut and residuals under no `huber`: the second target
        // folds its bread.
        let (s, _) = learn(&[Some(1.0), Some(2.0)], None, &resid);
        assert_eq!(s[0], s[1]);
        assert_ne!(s[0], s[2]);
    }
}

#[cfg(test)]
#[path = "checks_robust_tests.rs"]
mod robust_tests;
