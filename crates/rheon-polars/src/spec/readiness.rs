//! What each model reads of the readiness statistics
//! (docs/WARMUP-AND-CONVERGENCE.md; docs/PLAN.md task 116): which models the
//! noise gate, its per-row field, the data shares and the coefficients'
//! standard errors exist for, and why the others have none. The settings
//! that read them are `Spec`'s fields; their refusals are `Spec::validate`'s.

use super::{FloatOrList, ModelKind, Spec, num_label};

/// Slope constraint built from a spec's `coef_min`, `coef_max` and `coef_sum`:
/// a scalar bound broadcasts to every feature, a list is taken as given so
/// wrong lengths reach `Constraint::validate`, and trivial all-unbounded inputs
/// collapse to `None`.
pub(crate) fn slope_constraint(
    k: usize,
    coef_min: &Option<FloatOrList>,
    coef_max: &Option<FloatOrList>,
    coef_sum: Option<f64>,
) -> Option<rheon_core::Constraint> {
    if coef_min.is_none() && coef_max.is_none() && coef_sum.is_none() {
        return None;
    }
    let bounds = |b: &Option<FloatOrList>, none: f64| match b {
        None => vec![none; k],
        Some(FloatOrList::Float(v)) => vec![v.0; k],
        Some(list) => list.to_vec(),
    };
    let c = rheon_core::Constraint {
        lo: bounds(coef_min, f64::NEG_INFINITY),
        hi: bounds(coef_max, f64::INFINITY),
        sum: coef_sum,
    };
    if c.lo.len() != k || c.hi.len() != k {
        return Some(c);
    }
    (!c.is_trivial()).then_some(c)
}

/// Whether `coef_min` and `coef_max` hold a finite bound: the only part of
/// `ewridge`'s slope constraint that makes the fit a quadratic program. A
/// sum with no finite bound is one linear equality (review 584, P3-10).
fn has_finite_bound(coef_min: &Option<FloatOrList>, coef_max: &Option<FloatOrList>) -> bool {
    let finite = |b: &Option<FloatOrList>| {
        b.as_ref()
            .is_some_and(|b| b.to_vec().iter().any(|v| v.is_finite()))
    };
    finite(coef_min) || finite(coef_max)
}

/// `ewridge`'s bounded slope constraint: [`slope_constraint`] where a
/// finite bound is present, and `None` for a sum alone, which
/// [`ewridge_equalities`] reads as an equality instead.
pub(crate) fn ewridge_bounds(
    k: usize,
    coef_min: &Option<FloatOrList>,
    coef_max: &Option<FloatOrList>,
    coef_sum: Option<f64>,
) -> Option<rheon_core::Constraint> {
    if has_finite_bound(coef_min, coef_max) {
        slope_constraint(k, coef_min, coef_max, coef_sum)
    } else {
        None
    }
}

/// `ewridge`'s linear equalities: `constraints` as given, with a
/// `coef_sum = s` that has no finite bound beside it as one more row, `1ᵀβ =
/// s`. One constraint has one meaning on either spelling: its fit `β_c = Pβ_u
/// + c` is linear in the targets, so the same readers (the standard errors,
/// the influence, the noise gate at `edf − q`) and the same default
/// `min_weight` hold on both (review 584, P3-10).
pub(crate) fn ewridge_equalities(
    k: usize,
    constraints: &Option<rheon_core::LinearConstraints>,
    coef_min: &Option<FloatOrList>,
    coef_max: &Option<FloatOrList>,
    coef_sum: Option<f64>,
) -> Option<rheon_core::LinearConstraints> {
    let sum = coef_sum.filter(|_| !has_finite_bound(coef_min, coef_max));
    match (constraints, sum) {
        (c, None) => c.clone(),
        (None, Some(s)) => Some(rheon_core::LinearConstraints {
            matrix: vec![vec![1.0; k]],
            rhs: vec![s],
        }),
        (Some(c), Some(s)) => {
            let mut c = c.clone();
            c.matrix.push(vec![1.0; k]);
            c.rhs.push(s);
            Some(c)
        }
    }
}

impl Spec {
    /// Whether this spec is an `ewridge` with an active slope bound
    /// (`coef_min`, `coef_max`, with or without `coef_sum`): a quadratic
    /// program, whose active set changes with the data. A `coef_sum` alone is
    /// a linear equality ([`ewridge_equalities`]) and not a bound.
    pub fn ewridge_has_bounds(&self) -> bool {
        match &self.model {
            ModelKind::EwRidge {
                coef_min,
                coef_max,
                coef_sum,
                ..
            } => ewridge_bounds(self.k(), coef_min, coef_max, *coef_sum).is_some(),
            _ => false,
        }
    }

    /// Whether this spec's model reads the noise gate's statistic
    /// ([`rheon_core::OnlineModel::error_inflation_into`]): the fits
    /// linear in the past targets whose estimation variance is known --
    /// `ewridge`, `rls` and linear-Gaussian `kalman` -- plus `glm` (from its
    /// Fisher information), `lasso` (from its active count), `ar`,
    /// `vector_ar`, `hawkes` and `tobit` (docs/PLAN.md task 116). The others are left
    /// to `min_weight`, and `max_error_inflation` is refused for them, with
    /// the reason [`Self::no_noise_statistic`] gives.
    pub fn has_error_inflation(&self) -> bool {
        match self.model {
            // A bounded fit reads the unbounded fit's, which bounds its own
            // (review 584, M10-7).
            ModelKind::EwRidge { .. } => true,
            // `ar` and `vector_ar` fit by `ewridge` and read its statistic,
            // at the chosen order under `select`.
            ModelKind::Rls { .. }
            | ModelKind::Lasso { .. }
            | ModelKind::Glm { .. }
            | ModelKind::Ar { .. }
            | ModelKind::VectorAr(_)
            // `hawkes`: its parameters a node over the count of the node's
            // events (`rheon_core::Hawkes::events_kish`).
            | ModelKind::Hawkes { .. }
            // `tobit`: its sums' information at the fit, and the exact
            // rows' count, which alone carry `σ`.
            | ModelKind::Tobit(_) => true,
            ModelKind::Kalman { .. } => self.kalman_is_gaussian_identity(),
            _ => false,
        }
    }

    /// Whether this spec's model reads the statistic for one row's
    /// features ([`rheon_core::OnlineModel::row_error_inflation_into`]),
    /// the field `emit_error_inflation` writes: `ewridge`, `rls`, and `glm`
    /// from the factor their fit keeps, `tobit` from its sums' information
    /// (its gate's row form, the latent mean's estimation variance over
    /// `σ²`), and linear-Gaussian `kalman` from its `P`. Not `lasso`, which
    /// keeps no factor.
    pub fn has_row_error_inflation(&self) -> bool {
        match self.model {
            ModelKind::EwRidge { .. } => !self.ewridge_has_bounds(),
            ModelKind::Rls { .. } | ModelKind::Glm { .. } | ModelKind::Tobit(_) => true,
            ModelKind::Kalman { .. } => self.kalman_is_gaussian_identity(),
            _ => false,
        }
    }

    /// Whether this spec's model reads a linear least-squares leverage on its
    /// target (`emit_influence`, `emit_cooks_distance`, `emit_dfbetas`):
    /// unbounded `ewridge`, `rls`, and linear-Gaussian `kalman`. Not `glm`,
    /// whose leverage is on its working response rather than its target.
    pub fn has_linear_leverage(&self) -> bool {
        match self.model {
            ModelKind::EwRidge { .. } => !self.ewridge_has_bounds(),
            ModelKind::Rls { .. } => true,
            ModelKind::Kalman { .. } => self.kalman_is_gaussian_identity(),
            _ => false,
        }
    }

    /// Why this spec's model does not track how uncertain each prediction
    /// is, for the refusal of `max_error_inflation` (docs/PLAN.md task 116).
    pub(super) fn no_noise_statistic(&self) -> &'static str {
        match self.model {
            ModelKind::EwRidge { .. } => {
                "a bounded ewridge fit is not linear in its targets, so a \
                 least-squares fit's uncertainty does not hold for it"
            }
            ModelKind::Sgd { .. }
            | ModelKind::Pa { .. }
            | ModelKind::Ftrl { .. }
            | ModelKind::Fm(_) => {
                "a gradient fit keeps no second moments of the features to read that \
                 uncertainty from"
            }
            ModelKind::Huber { .. } | ModelKind::Quantile { .. } => {
                "a robust fit is not linear in its targets, so a least-squares fit's \
                 uncertainty does not hold for it"
            }
            ModelKind::Kalman { .. } => {
                "its prediction is a mean whose spread is its family's variance, not a \
                 least-squares fit's"
            }
            ModelKind::Expectile { .. } => {
                "an expectile fit weighs each row by the side its residual falls on, so a \
                 least-squares fit's uncertainty does not hold for it"
            }
            ModelKind::Krls(_) => {
                "a kernel fit operates in a reproducing kernel Hilbert space over a dynamic \
                 dictionary, so a linear least-squares uncertainty does not hold for it"
            }
            ModelKind::KnnRegressor(_) | ModelKind::KnnClassifier(_) => {
                "its estimate is read from the nearest rows of its window, not from a fitted \
                 linear model, so a least-squares uncertainty does not hold for it"
            }
            ModelKind::EwCov { .. }
            | ModelKind::Pca { .. }
            | ModelKind::Marginal { .. }
            | ModelKind::Deco { .. }
            | ModelKind::Rcov { .. }
            | ModelKind::CorrChange { .. } => {
                "its statistics are weighted means and covariances of the columns, not \
                 predictions of a target"
            }
            ModelKind::EwmMoments { .. } => {
                "its statistics are weighted moments of the columns, not predictions of a \
                 target"
            }
            ModelKind::Dependence(_) => {
                "its statistics are nonlinear dependence measures between features and targets, \
                 not predictions of a target"
            }
            ModelKind::HoeffdingTreeClassifier(_)
            | ModelKind::HoeffdingTreeRegressor(_)
            | ModelKind::HatClassifier(_)
            | ModelKind::HatRegressor(_)
            | ModelKind::SgtClassifier(_)
            | ModelKind::SgtRegressor(_) => {
                "a decision tree partitions the feature space into leaves rather than fitting a \
                 linear model with a Gram matrix"
            }
            ModelKind::ArfClassifier(_) | ModelKind::ArfRegressor(_) => {
                "a forest of decision trees pools its trees' leaves rather than fitting a linear \
                 model with a Gram matrix"
            }
            ModelKind::OnlineBaggingClassifier(_)
            | ModelKind::OnlineBaggingRegressor(_)
            | ModelKind::OnlineBoostingClassifier(_) => {
                "an ensemble pools its members' predictions rather than fitting a linear \
                 model with a Gram matrix"
            }
            ModelKind::Multinomial(_) => {
                "a softmax fit predicts the classes' probabilities, which are not a linear \
                 model's prediction of a target"
            }
            ModelKind::AmRules(_) => {
                "a rule set partitions the feature space by conjunctions of thresholds rather \
                 than fitting a linear model with a Gram matrix"
            }
            ModelKind::Ordinal(_) => {
                "a cumulative-link fit predicts the classes' probabilities, which are not a \
                 linear model's prediction of a target"
            }
            ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_) => {
                "a forest of Mondrian trees averages its nodes' means over their prunings rather \
                 than fitting a linear model with a Gram matrix"
            }
            _ => "it keeps no measure of a prediction's uncertainty",
        }
    }

    /// Why this spec's model cannot read one row's leverage, for the
    /// refusals of `emit_influence` and `emit_error_inflation`.
    pub(super) fn no_leverage(&self) -> &'static str {
        match self.model {
            ModelKind::EwRidge { .. } => {
                "a bounded ewridge fit is not linear in its targets, so a \
                 least-squares leverage does not hold for it"
            }
            ModelKind::Lasso { .. } => {
                "it keeps no inverse of its Gram to read one row's leverage from"
            }
            ModelKind::Tobit(_) => {
                "its information is of its scaled parameters (the slopes over sigma, and one \
                 over sigma), with each censored row's term expanded at the fit, so no \
                 least-squares leverage of a row on its target holds; emit_error_inflation \
                 reads the estimation variance of a row's latent mean"
            }
            ModelKind::Huber { .. } | ModelKind::Quantile { .. } => {
                "a robust fit is not linear in its targets, so a least-squares leverage does \
                 not hold for it"
            }
            ModelKind::Glm { .. } => {
                "a generalized linear fit's leverage is on its working response, not on its \
                 target"
            }
            ModelKind::Kalman { .. } => {
                "a nonlinear Kalman filter's leverage is on its linear predictor, not on its \
                 target"
            }
            ModelKind::Expectile { .. } => {
                "an expectile fit's leverage is on its rows weighed by their sides, which \
                 change with the fit"
            }
            ModelKind::Krls(_) => {
                "a kernel fit keeps no linear feature Gram to read one row's leverage from"
            }
            ModelKind::KnnRegressor(_) | ModelKind::KnnClassifier(_) => {
                "a nearest-neighbor estimate keeps no feature Gram to read one row's \
                 leverage from"
            }
            ModelKind::Sgd { .. }
            | ModelKind::Pa { .. }
            | ModelKind::Ftrl { .. }
            | ModelKind::Fm(_) => {
                "a gradient fit keeps no second moments of the features to read one row's \
                 leverage from"
            }
            ModelKind::Sarima { .. } => {
                "its regressors' coefficients are estimated with its lag polynomials by \
                 recursive prediction error, which has no least-squares leverage of one row"
            }
            ModelKind::Ar { .. } | ModelKind::VectorAr(_) => {
                "a row's design is its own lags from the model's ring as well as its features, \
                 and one row's leverage over that design is not read; max_error_inflation \
                 gates its predictions on the fit's own statistic"
            }
            _ => "it fits no coefficients of features to read one row's leverage from",
        }
    }

    /// Whether this spec's model reports its coefficients' sampling
    /// variances ([`rheon_core::OnlineModel::coef_variance`]), the field
    /// `emit_se_coef` writes: `ewridge`, `rls`, `kalman` and `ar`, whose
    /// fits are `ewridge`'s (docs/PLAN.md
    /// task 116, F), and `vector_ar`, whose are statsmodels' `bse`.
    pub fn has_se_coef(&self) -> bool {
        match self.model {
            ModelKind::EwRidge { .. } => !self.ewridge_has_bounds(),
            ModelKind::Rls { .. } | ModelKind::Kalman { .. } | ModelKind::Ar { .. } => true,
            // statsmodels' `bse` is least squares': not under a ridge.
            ModelKind::VectorAr(ref v) => v.ridge.unwrap_or(0.0) == 0.0,
            _ => false,
        }
    }

    /// Whether this spec's model reports `support_coef`
    /// ([`rheon_core::OnlineModel::support_coef`]): the fits whose solve
    /// inverts a Gram with a mean-form ridge on its diagonal, `ewridge`,
    /// `huber` and `quantile` (docs/WARMUP-AND-CONVERGENCE.md §2.2). Not
    /// `lasso`, an L1 penalty having no shrinkage matrix -- every active
    /// coefficient would read 1 at the default -- nor `ew_cov`, which has no
    /// coefficients.
    pub fn has_support_coef(&self) -> bool {
        match self.model {
            ModelKind::EwRidge { .. } => !self.ewridge_has_bounds(),
            ModelKind::Huber { .. } | ModelKind::Quantile { .. } => true,
            _ => false,
        }
    }

    /// Residual checks whose null a fit fails by construction (DIAG-11):
    /// off-mean expectiles for calibration/breaks, and non-Gaussian GLM or
    /// nonlinear Kalman families for specification/tails.
    pub(super) fn check_residual_assumptions(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        let off_mean = match self.model {
            ModelKind::Expectile { expectile, .. } if expectile != 0.5 => Some(expectile),
            _ => None,
        };
        if let Some(tau) = off_mean {
            for (on, key, what) in [
                (
                    self.emit_calibration,
                    "emit_calibration",
                    "its Wald test asks whether the target's mean is the prediction",
                ),
                (
                    self.emit_breaks,
                    "emit_breaks",
                    "its CUSUM sums residuals whose mean is 0 under no break",
                ),
            ] {
                if on {
                    no.refuse(format!(
                        "spec {name:?}: {key} tests a fit of the mean, but expectile {} \
                         is not the mean, so its residuals' mean is not 0 even where it \
                         fits exactly, and the test rejects on every row: {what}. Leave \
                         out {key}, or fit expectile 0.5, the mean.",
                        num_label(tau)
                    ));
                }
            }
        }
        // A Tobit's `pred` is the censored mean, so `y - pred` is centered,
        // but its variance and shape move with the chance of censoring (a
        // point mass at the limit beside a truncated normal), so every check
        // of a constant, normal residual rejects on a stream the model fits
        // exactly (PLAN 812).
        if matches!(self.model, ModelKind::Tobit(_)) {
            for (on, key) in [
                (self.emit_calibration, "emit_calibration"),
                (self.emit_breaks, "emit_breaks"),
                (self.emit_specification, "emit_specification"),
                (self.emit_tails, "emit_tails"),
                (self.emit_white, "emit_white"),
                (self.emit_arch_lm, "emit_arch_lm"),
            ] {
                if on {
                    no.refuse(format!(
                        "spec {name:?}: {key} tests residuals of a constant variance and a \
                         normal shape, but a tobit's target is seen through its limits: its \
                         residual about the censored mean is a point mass at the limit beside a \
                         cut normal, whose variance and shape move with the chance of \
                         censoring, so the test rejects on every row of a stream the model fits \
                         exactly. Leave out {key}; zscore is the exact rows' standardized \
                         residual about the latent mean."
                    ));
                }
            }
        }
    }

    /// Residual checks whose null is a constant variance or a normal shape,
    /// on a fit whose residuals' variance follows its mean. Refused only
    /// where a bank is new: 2.0.0 took `emit_specification` and `emit_tails`
    /// on a logistic or a Poisson fit, and a state it saved loads.
    pub(crate) fn check_constant_variance(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        if let Some(label) = self.variance_follows_mean() {
            let mean_label = "its";
            for (on, key, what) in [
                (
                    self.emit_specification,
                    "emit_specification",
                    "Breusch-Pagan's null is a constant variance, and RESET's is read \
                     under one",
                ),
                (
                    self.emit_tails,
                    "emit_tails",
                    "Jarque-Bera's null is a normal residual",
                ),
                (
                    self.emit_white,
                    "emit_white",
                    "White's null is a constant variance",
                ),
                (
                    self.emit_arch_lm,
                    "emit_arch_lm",
                    "ARCH LM's null is a constant variance, and a squared residual whose \
                     variance follows a persistent mean is correlated with the last ones",
                ),
            ] {
                if on {
                    no.refuse(format!(
                        "spec {name:?}: {key} tests residuals of constant variance and a \
                         normal shape, but {label} residuals have a variance that moves with \
                         the mean, and their own shape, so the test rejects on every row of a \
                         stream it fits exactly: {what}. Leave out {key}; emit_calibration and \
                         emit_breaks read {mean_label} mean."
                    ));
                }
            }
        }
    }
}
