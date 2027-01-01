//! Each model's own settings, checked by the spec: the arm of
//! `Spec::validate_each` that reads `self.model`, kept apart for its size.

use super::*;

impl Spec {
    /// Why an `hmm`'s `targets` do not name its one target, where they are
    /// given and do not.
    pub(super) fn hmm_not_one_target(&self) -> Option<String> {
        let ModelKind::Hmm {
            targets: Some(ys), ..
        } = &self.model
        else {
            return None;
        };
        let held = match ys.len() {
            0 => "is empty".to_string(),
            1 => return None,
            n => format!("lists {n}"),
        };
        Some(format!(
            "spec {:?}: hmm takes one target, the column its regimes regress, but targets {held}. \
             Name one column in targets, or leave targets out for the regimes of the features \
             alone.",
            self.name
        ))
    }

    /// Every problem in the model's own settings, added to `no`.
    /// Refuses a delay of any of the three kinds (`embargo`, `label_clock`,
    /// a formula target) on a model whose prediction reads `lags`: a row
    /// learned late reads its own lags, one row back, but a row predicted
    /// reads the newest values learned, the delay's span back, so the fit
    /// and its predictions would not be the same regression. The reason is
    /// the mechanism's, so it is decided by [`Spec::learns_late`] and not by
    /// the key that asks for the delay.
    fn refuse_late_lags(&self, kind: &str, lags: &str, no: &mut rheon_core::Refusals) {
        match self.learns_late() {
            Some("a formula target") => no.refuse(format!(
                "spec {:?}: a formula target does not apply to {kind}, whose prediction reads \
                 {lags}: a row learned late reads its own lags, one row back, but a row \
                 predicted reads the newest values learned, the delay's span back, so the fit \
                 and its predictions would not be the same regression. Give the target as a \
                 column.",
                self.name
            )),
            Some(by) => no.refuse(format!(
                "spec {:?}: {by} does not apply to {kind}, whose prediction reads {lags}: a row \
                 learned late reads its own lags, one row back, but a row predicted reads the \
                 newest values learned, the delay's span back, so the fit and its predictions \
                 would not be the same regression. Leave {by} out.",
                self.name
            )),
            None => {}
        }
    }

    pub(super) fn validate_model(&self, no: &mut rheon_core::Refusals) {
        // The decay parameter a spec set, named in the refusals of the
        // models that take none.
        let decay_key = if self.half_life.is_some() {
            "half_life"
        } else {
            "lam"
        };
        // A `coef_prior` of the wrong shape, `rls`'s and `ewridge`'s: what
        // it must hold, and what it holds (`2 lists of 3`, or `2 lists, of 3
        // and 2 coefficients`).
        let coef_prior_refusal = |c: &[Vec<f64>], k_total: usize| {
            let mut lens: Vec<usize> = c.iter().map(Vec::len).collect();
            lens.dedup();
            let s = if c.len() == 1 { "" } else { "s" };
            let holds = match lens.as_slice() {
                [] => "none".to_string(),
                [one] => format!("{} list{s} of {one}", c.len()),
                _ => format!(
                    "{} list{s}, of {} coefficients",
                    c.len(),
                    c.iter()
                        .map(|v| v.len().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            let each = if self.m() == 1 {
                "the target".to_string()
            } else {
                format!("each of the {} targets", self.m())
            };
            let order = if self.fit_intercept {
                "the intercept first, then one for each feature"
            } else {
                "one for each feature"
            };
            format!(
                "spec {:?}: coef_prior must hold one list of {k_total} coefficients for {each}, \
             but it holds {holds}. Give one list for each target, {order} in the order of \
             features.",
                self.name
            )
        };
        match &self.model {
            ModelKind::Holt {
                trend_half_life,
                trend,
                horizons,
                ..
            } => {
                let labels: Vec<String> = horizons
                    .iter()
                    .flatten()
                    .map(crate::SpanHorizon::label)
                    .collect();
                no.take(
                    crate::spec::check_horizon_labels("holt", &labels).map_err(|e| {
                        format!("spec {:?}: {}", self.name, e.trim_start_matches("holt: "))
                    }),
                );
                if *trend == Some(false) && trend_half_life.is_some() {
                    no.refuse(format!(
                        "spec {:?}: trend_half_life sets how fast the trend forgets, but \
                     trend=False holds the trend at 0. Leave trend_half_life out, or set \
                     trend=True.",
                        self.name
                    ));
                }
                if let Some(h) = trend_half_life
                    .as_ref()
                    .filter(|h| h.value() <= 0.0 || h.value().is_nan())
                {
                    no.refuse(format!(
                        "spec {:?}: trend_half_life must be above 0, but it is {h}. Set \
                     trend_half_life to a positive number of clock units, or to inf to fit \
                     the trend over the whole history.",
                        self.name
                    ));
                }
            }
            ModelKind::Pa {
                mode,
                c,
                eps,
                eps_outlier_threshold,
                ..
            } => {
                const MODE: [&str; 3] = ["pa", "pa1", "pa2"];
                if let Some(md) = mode
                    && !MODE.contains(&md.as_str())
                {
                    no.refuse(spec_words_refusal(&self.name, "mode", &MODE, md));
                }
                if let Some(v) = c.filter(|v| v.0 <= 0.0 || v.0.is_nan()) {
                    no.refuse(format!(
                        "spec {:?}: c must be above 0, but it is {}. Set c to a positive value: \
                     the larger it is, the further one row can move the coefficients, and \
                     inf caps nothing.",
                        self.name,
                        num_label(v.0)
                    ));
                } else if c.is_some() && mode.as_deref() == Some("pa") {
                    // Refused where nothing reads it, as `sgd`'s `power` is.
                    no.refuse(format!(
                        "spec {:?}: c caps the step under mode=\"pa1\" and damps it under \
                     mode=\"pa2\", but mode is \"pa\", which reads neither. Leave c out, or \
                     set mode=\"pa1\" or \"pa2\".",
                        self.name
                    ));
                }
                // A tube of `inf` holds every row: a model that never learns
                // (review 2026-09-12, S27).
                if let Some(v) = eps.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "eps",
                        "",
                        &Got::One(num_label(v)),
                        Some("to move the fit on every row with a residual other than 0"),
                        None,
                    ));
                }
                if let Some(t) = eps_outlier_threshold.filter(|t| !positive(t.0)) {
                    no.refuse(eps_threshold_refusal(&self.name, t));
                }
            }
            ModelKind::Sgd {
                loss,
                huber_delta,
                huber_scale,
                huber_scale_half_life,
                huber_refit_rows,
                huber_refit_span,
                max_state_bytes,
                refit_budget,
                quantile,
                eps,
                learning_rate,
                schedule,
                power,
                l1,
                l2,
                strict_binary,
                invariant,
                start_outlier_threshold,
                eps_outlier_threshold,
                ..
            } => {
                no.take(check_huber_scale(
                    &self.name,
                    huber_scale.as_deref(),
                    huber_scale_half_life.as_ref(),
                ));
                no.take(check_refit_budget(&self.name, *refit_budget));
                const OK: [&str; 6] = [
                    "squared",
                    "huber",
                    "quantile",
                    "epsilon_insensitive",
                    "poisson",
                    "logistic",
                ];
                // A loss outside the words is said once, and the checks of
                // what each loss uses below read none.
                let loss_known = loss.as_ref().is_none_or(|l| OK.contains(&l.as_str()));
                if let Some(l) = loss {
                    if !loss_known {
                        no.refuse(spec_words_refusal(&self.name, "loss", &OK, l));
                    }
                    if l == "quantile" && quantile.is_none() {
                        no.refuse(format!(
                            "spec {:?}: loss=\"quantile\" needs a quantile level, but quantile \
                         is not set. Set quantile to the level to fit, such as 0.5 for the \
                         median.",
                            self.name
                        ));
                    }
                }
                const SCHEDULE: [&str; 4] = ["constant", "inv_scaling", "adagrad", "optimal"];
                let schedule_known = schedule
                    .as_ref()
                    .is_none_or(|sc| SCHEDULE.contains(&sc.as_str()));
                if let Some(sc) = schedule
                    && !schedule_known
                {
                    no.refuse(spec_words_refusal(&self.name, "schedule", &SCHEDULE, sc));
                }
                if let Some(v) = learning_rate.filter(|v| *v <= 0.0 || !v.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: learning_rate must be finite and above 0, but it is {}. Set \
                     learning_rate to a finite positive step size, such as 0.01.",
                        self.name,
                        num_label(v)
                    ));
                }
                if let Some(v) = l1.filter(|v| !non_negative(*v) || !v.is_finite()) {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "l1",
                        "",
                        &Got::One(num_label(v)),
                        Some("for no L1 penalty"),
                        None,
                    ));
                }
                // Unchecked, a NaN reached the core's `f64::clamp`, which
                // panics on a NaN bound.
                if let Some(d) = huber_delta.filter(|d| !positive(d.0)) {
                    no.refuse(format!(
                        "spec {:?}: huber_delta must be above 0, but it is {}. Set huber_delta \
                     to a positive cut in units of the residuals' scale, or to inf for the \
                     squared loss.",
                        self.name,
                        num_label(d.0)
                    ));
                }
                if let Some(d) = start_outlier_threshold.filter(|d| !positive(d.0)) {
                    no.refuse(format!(
                        "spec {:?}: start_outlier_threshold must be above 0, but it is {}. Set \
                     start_outlier_threshold to a positive number of scales, such as 4, or to \
                     inf to start the intercept at the mean of the first rows.",
                        self.name,
                        num_label(d.0)
                    ));
                }
                if let Some(t) = eps_outlier_threshold.filter(|t| !positive(t.0)) {
                    no.refuse(eps_threshold_refusal(&self.name, t));
                }
                // A parameter of a loss or a schedule the spec does not use
                // is refused, as a switch that is off is: each was taken and
                // ignored. The builder has refused them since task 160 (YA8);
                // a dict or a TOML file is refused here, in its words (YA8b).
                // A null is the default, not a value given.
                let loss = loss.as_deref().unwrap_or("squared");
                let schedule = self.sgd_schedule_or_default().unwrap_or("constant");
                if schedule_known && schedule == "optimal" {
                    if learning_rate.is_some() {
                        no.refuse(format!(
                            "spec {:?}: learning_rate does not apply under schedule=\"optimal\", \
                             which derives its rate from l1 + l2. Leave learning_rate out, or \
                             pick another schedule.",
                            self.name
                        ));
                    }
                    let l1_ok = l1.is_none_or(|v| v.is_finite() && v >= 0.0);
                    let l2_ok = l2.is_none_or(|v| v.is_finite() && v >= 0.0);
                    if l1_ok && l2_ok {
                        let alpha = l1.unwrap_or(0.0) + l2.unwrap_or(0.0);
                        if !(alpha.is_finite() && alpha > 0.0) {
                            no.refuse(format!(
                                "spec {:?}: schedule=\"optimal\" requires l1 + l2 to be finite \
                                 and above 0, but it is {}. Set l2 (or l1) to a positive penalty, \
                                 or pick another schedule.",
                                self.name,
                                num_label(alpha)
                            ));
                        }
                    }
                }
                if *invariant {
                    if loss_known && loss != "squared" {
                        no.refuse(format!(
                            "spec {:?}: invariant=True applies only under loss=\"squared\", but \
                             loss is {loss:?}. Leave invariant out, or set loss=\"squared\".",
                            self.name
                        ));
                    }
                    if schedule_known && schedule == "adagrad" {
                        no.refuse(format!(
                            "spec {:?}: invariant=True cannot be combined with \
                             schedule=\"adagrad\", whose per-coordinate rates have no scalar \
                             step size. Leave invariant out, or set schedule to \"constant\", \
                             \"inv_scaling\" or \"optimal\".",
                            self.name
                        ));
                    }
                }
                // Two losses read it, so it is not in the list below.
                if start_outlier_threshold.is_some() {
                    if loss_known && !matches!(loss, "quantile" | "epsilon_insensitive") {
                        no.refuse(format!(
                            "spec {:?}: start_outlier_threshold applies only under \
                             loss=\"quantile\" or loss=\"epsilon_insensitive\", but loss is \
                             {loss:?}, which does not use it. Leave start_outlier_threshold out, \
                             or set one of those losses.",
                            self.name
                        ));
                    } else if !self.fit_intercept {
                        no.refuse(format!(
                            "spec {:?}: start_outlier_threshold sets where the intercept starts, \
                             but fit_intercept is False. Leave start_outlier_threshold out, or \
                             set fit_intercept=True.",
                            self.name
                        ));
                    }
                }
                for (key, given, what, owner, chosen) in [
                    ("huber_delta", huber_delta.is_some(), "loss", "huber", loss),
                    ("huber_scale", huber_scale.is_some(), "loss", "huber", loss),
                    (
                        "huber_scale_half_life",
                        huber_scale_half_life.is_some(),
                        "loss",
                        "huber",
                        loss,
                    ),
                    (
                        "huber_refit_rows",
                        huber_refit_rows.is_some(),
                        "loss",
                        "huber",
                        loss,
                    ),
                    // The span refit and the cap on its buffers are the Huber
                    // loss's too: the model refused them, but after any other
                    // problem the spec's checks found (review 2026-11-23,
                    // SPEC-7).
                    (
                        "huber_refit_span",
                        huber_refit_span.is_some(),
                        "loss",
                        "huber",
                        loss,
                    ),
                    (
                        "max_state_bytes",
                        max_state_bytes.is_some()
                            || (self.max_state_bytes.is_some() && !self.has_diagnostic_state_cap()),
                        "loss",
                        "huber",
                        loss,
                    ),
                    (
                        "refit_budget",
                        refit_budget.is_some(),
                        "loss",
                        "huber",
                        loss,
                    ),
                    ("quantile", quantile.is_some(), "loss", "quantile", loss),
                    ("eps", eps.is_some(), "loss", "epsilon_insensitive", loss),
                    (
                        "eps_outlier_threshold",
                        eps_outlier_threshold.is_some(),
                        "loss",
                        "epsilon_insensitive",
                        loss,
                    ),
                    ("strict_binary", *strict_binary, "loss", "logistic", loss),
                    (
                        "power",
                        power.is_some(),
                        "schedule",
                        "inv_scaling",
                        schedule,
                    ),
                ] {
                    let known = if what == "loss" {
                        loss_known
                    } else {
                        schedule_known
                    };
                    if given && known && chosen != owner {
                        no.refuse(format!(
                            "spec {:?}: {key} applies only under {what}={owner:?}, but {what} is \
                         {chosen:?}, which does not use it. Leave {key} out, or set \
                         {what}={owner:?}.",
                            self.name
                        ));
                    }
                }
            }
            ModelKind::EwCov {
                stats,
                // Either value is a choice.
                bias: _,
                precision_prior,
                mahal_quantiles,
                pca,
                pca_every,
                max_rows_between_pcas,
                lags,
                // Checked with `ew_ridge`'s (`gram_threads_given`).
                gram_threads: _,
                window_size: window,
                // Checked with every windowed kind's (`window_cadence`).
                snapshot_every: _,
                max_rows_between_snapshots: _,
                window_budget: _,
                closed: _,
                shrinkage,
                shrinkage_target,
            } => {
                // The lag ring is sized before the first row: 2^20 lags where
                // no max_state_bytes is written, what a written one holds
                // past it (PLAN 700). The type holds only the count guard,
                // and refuses past it in its own words.
                if let Some(lag_list) = lags.as_ref()
                    && let Some(&l) = lag_list.iter().max()
                    && l <= rheon_core::lag_most(rheon_core::COUNT_GUARD)
                {
                    let instances = self.decays().map_or(1, |d| d.len()) as u64;
                    let bytes = rheon_core::EwLagCov::checked_state_bytes(self.k(), lag_list)
                        .and_then(|b| b.checked_mul(instances));
                    if bytes.is_none() {
                        no.refuse(format!(
                            "spec {:?}: lags sizes a ring whose byte count overflows 64 bits. \
                             Lower each lag in lags.",
                            self.name
                        ));
                    } else {
                        no.take(
                            rheon_core::check_lag_ceiling_bytes(
                                "lags",
                                l,
                                self.state_cap_given(),
                                bytes,
                            )
                            .map_err(|e| format!("spec {:?}: {e}", self.name)),
                        );
                    }
                }
                // The shrinkage's own rules (an estimator's name, an
                // intensity in [0, 1], a symmetric PSD target of `k` by `k`
                // under a fixed one), each refused by the spec's name.
                for e in crate::spec::shrinkage_refusals(
                    self,
                    "ew_cov",
                    shrinkage.as_ref(),
                    shrinkage_target.as_ref(),
                    self.k(),
                    window.is_some(),
                ) {
                    no.refuse(e);
                }
                if shrinkage.is_none()
                    && stats
                        .as_ref()
                        .is_some_and(|st| st.iter().any(|s| s == "shrinkage"))
                {
                    no.refuse(format!(
                        "spec {:?}: \"shrinkage\" in stats needs shrinkage, but it is not set. \
                         Set shrinkage to \"ledoit_wolf\", \"oas\" or a fixed intensity, or \
                         leave \"shrinkage\" out of stats.",
                        self.name
                    ));
                }
                if let Some(w) = window
                    && (!w.value().is_finite() || w.value() <= 0.0)
                {
                    no.refuse(format!(
                        "spec {:?}: window_size must be finite and above 0, but it is {w}. Set \
                     window_size to the age, in clock units, past which a row counts for \
                     nothing, or leave it out for no hard window.",
                        self.name
                    ));
                }
                const OK: [&str; 11] = [
                    "mean",
                    "var",
                    "std",
                    "cov",
                    "raw_cov",
                    "corr",
                    "partial_corr",
                    "mahal",
                    "loglik",
                    "lag_corr",
                    "shrinkage",
                ];
                if let Some(stats) = stats {
                    // `stats = []` stays legal: it is the accumulate-only use
                    // (docs/ENHANCEMENTS.md E43), which writes `weight_sum`
                    // alone and keeps the Gram, not a spelling of absent.
                    let unknown: Vec<&String> = stats
                        .iter()
                        .filter(|st| !OK.contains(&st.as_str()))
                        .collect();
                    for st in &unknown {
                        let renamed = RENAMED_VALUES
                            .iter()
                            .find(|(old, new)| *old == st.as_str() && OK.contains(new));
                        no.refuse(match renamed {
                            Some((old, new)) => format!(
                                "spec {:?}: stats lists {old:?}, which was renamed {new:?}. \
                             Write {new:?} in stats.",
                                self.name
                            ),
                            None => spec_words_refusal(&self.name, "stats", &OK, st),
                        });
                    }
                    let pairwise: Vec<&str> = stats
                        .iter()
                        .map(String::as_str)
                        .filter(|st| ["cov", "corr", "partial_corr"].contains(st))
                        .collect();
                    if self.k() < 2 && !pairwise.is_empty() {
                        let listed = checks::listed(
                            &pairwise
                                .iter()
                                .map(|s| format!("{s:?}"))
                                .collect::<Vec<_>>(),
                        );
                        no.refuse(format!(
                            "spec {:?}: stats lists {listed}, which {} two features, but \
                         features names {}. Name at least two columns in features, or \
                         leave {listed} out of stats.",
                            self.name,
                            if pairwise.len() == 1 {
                                "compares"
                            } else {
                                "compare"
                            },
                            columns_counted(self.k())
                        ));
                    }
                    if stats.iter().any(|st| st == "partial_corr") && precision_prior.is_none() {
                        no.refuse(format!(
                            "spec {:?}: \"partial_corr\" in stats needs precision_prior, but it \
                         is not set: the partial correlations are read from the precision \
                         matrix it regularizes. Set precision_prior, such as 1e-6, or leave \
                         \"partial_corr\" out of stats.",
                            self.name
                        ));
                    }
                    if stats.iter().any(|st| st == "mahal") && precision_prior.is_none() {
                        no.refuse(format!(
                            "spec {:?}: \"mahal\" in stats needs precision_prior, but it is not \
                         set: the covariances cannot be inverted until more rows than \
                         features have been learned. Set precision_prior, such as 1e-6, or \
                         leave \"mahal\" out of stats.",
                            self.name
                        ));
                    }
                    if stats.iter().any(|st| st == "loglik") && precision_prior.is_none() {
                        no.refuse(format!(
                            "spec {:?}: \"loglik\" in stats needs precision_prior, but it is not \
                         set: the Gaussian log-likelihood inverts the regularized covariance \
                         matrix. Set precision_prior, such as 1e-6, or leave \"loglik\" out of \
                         stats.",
                            self.name
                        ));
                    }
                }
                if let Some(p) = precision_prior.filter(|p| *p <= 0.0 || !p.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: precision_prior must be finite and above 0, but it is {}. \
                     Set precision_prior to a small positive value added to each variance \
                     before the covariances are inverted, such as 1e-6.",
                        self.name,
                        num_label(p)
                    ));
                }
                let has_lag_corr = stats
                    .as_ref()
                    .is_some_and(|st| st.iter().any(|s| s == "lag_corr"));
                // An empty list is refused by the lags' own check below.
                if has_lag_corr && lags.is_none() {
                    no.refuse(format!(
                        "spec {:?}: \"lag_corr\" in stats needs lags, but lags is not set. Set \
                     lags to the lags to report, such as [1, 2, 5], or leave \"lag_corr\" \
                     out of stats.",
                        self.name
                    ));
                }
                if let Some(lags) = lags {
                    // The list's own rules are the running sums', so the CLI
                    // and the bank get one message, each problem of it named
                    // by the spec.
                    no.take(
                        rheon_core::EwLagCov::new(self.k().max(1), lags.clone())
                            .map(|_| ())
                            .map_err(|e| {
                                e.lines()
                                    .map(|l| format!("spec {:?}: {l}", self.name))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            }),
                    );
                }
                if let Some(levels) = mahal_quantiles {
                    // An empty list asked for nothing and was taken without a
                    // word, where `resid_quantiles = []` is refused (review
                    // 2026-10-06, YA5).
                    if levels.is_empty() {
                        no.refuse(format!(
                            "spec {:?}: mahal_quantiles must list at least one level, but it is \
                         empty. Give one or more levels, such as [0.99], or leave \
                         mahal_quantiles out.",
                            self.name
                        ));
                    } else {
                        let has_mahal = stats
                            .as_ref()
                            .is_some_and(|st| st.iter().any(|s| s == "mahal"));
                        if !has_mahal {
                            no.refuse(format!(
                                "spec {:?}: mahal_quantiles needs \"mahal\" in stats, but stats \
                             does not list it. Add \"mahal\" to stats, or leave out \
                             mahal_quantiles.",
                                self.name
                            ));
                        }
                        // Each level names its own fields (review 2026-11-23,
                        // SPEC-10).
                        if let Some(d) = first_duplicate(levels) {
                            no.refuse(format!(
                                "spec {:?}: mahal_quantiles must list each level once, since \
                                 each names its own fields, but it lists {} more than once. \
                                 Remove the repeats from mahal_quantiles.",
                                self.name,
                                num_label(d)
                            ));
                        }
                        let bad: Vec<String> = levels
                            .iter()
                            .filter(|q| !(**q > 0.0 && **q < 1.0))
                            .map(|q| num_label(*q))
                            .collect();
                        if !bad.is_empty() {
                            no.refuse(format!(
                                "spec {:?}: mahal_quantiles must each be above 0 and below 1, \
                             but {} {}. Set each to a level above 0 and below 1, such as \
                             0.99.",
                                self.name,
                                if bad.len() == 1 {
                                    "one of them is"
                                } else {
                                    "these are not:"
                                },
                                bad.join(", ")
                            ));
                        }
                    }
                }
                // `0` was a second spelling of absent (review 2026-10-06,
                // PC9; docs/PLAN.md task 196, U7).
                if *pca == Some(0) {
                    no.refuse(format!(
                        "spec {:?}: pca must be at least 1, but it is 0, which asks for no \
                     component. Set pca to the number of components, or leave it out for \
                     none.",
                        self.name
                    ));
                }
                if let Some(r) = pca
                    && *r > self.k()
                {
                    no.refuse(format!(
                        "spec {:?}: pca must be at most the number of features ({}), but it is \
                     {r}. Set pca to {} or fewer components.",
                        self.name,
                        self.k(),
                        self.k()
                    ));
                }
                if let Some(e) = pca_every
                    .as_ref()
                    .filter(|e| !non_negative(e.value()) || !e.value().is_finite())
                {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "pca_every",
                        " clock units",
                        &Got::One(e.to_string()),
                        Some("to refresh the principal components on every row"),
                        None,
                    ));
                }
                for (key, given) in [
                    ("pca_every", pca_every.is_some()),
                    ("max_rows_between_pcas", max_rows_between_pcas.is_some()),
                ] {
                    // `pca = 0` is refused above, and says so once.
                    if given && pca.is_none() {
                        no.refuse(format!(
                            "spec {:?}: {key} schedules the refreshes of the principal \
                         components, but pca, the number of them, is not set. Set pca, or \
                         leave {key} out.",
                            self.name
                        ));
                    }
                }
            }
            ModelKind::KMeans {
                k,
                init,
                seed,
                update_every_rows,
                split_merge,
                split_merge_every_rows,
                dead_frac,
                standardize,
                scale_floor,
                warm_rows,
                warm_span,
                update_every,
                split_merge_every,
                centers,
                learn,
                emit_distances: _,
                emit_inertia: _,
                emit_radius: _,
            } => {
                if warm_rows.is_some() && warm_span.is_some() {
                    no.refuse(format!(
                        "spec {:?}: warm_span and warm_rows are two warm-ups, and the centers \
                         are seeded once. Leave one of them out.",
                        self.name
                    ));
                }
                if *k == 0 {
                    no.refuse(format!(
                        "spec {:?}: n_clusters must be at least 1, but it is 0. Set n_clusters \
                     to the number of clusters to fit.",
                        self.name
                    ));
                }
                if let Some(cs) = centers {
                    if *learn == Some(true) {
                        no.refuse(format!(
                            "spec {:?}: learn=True cannot be set with centers, which are frozen: \
                             given centers are read as they are and never learned. Leave out \
                             learn, or leave out centers to learn them from the stream.",
                            self.name
                        ));
                    }
                    if *k > 0 && cs.len() != *k {
                        no.refuse(format!(
                            "spec {:?}: centers must hold one center per cluster, n_clusters \
                             ({2}), but it holds {1}. Pass {2} centers, or set n_clusters to \
                             {1}.",
                            self.name,
                            cs.len(),
                            k
                        ));
                    }
                    if cs.iter().any(|c| c.len() != self.k()) {
                        no.refuse(format!(
                            "spec {:?}: every center in centers must have one coordinate per \
                             feature ({}), but one has another count. Pass one coordinate per \
                             feature, in the order of features, for every center.",
                            self.name,
                            self.k()
                        ));
                    }
                    if cs.iter().flatten().any(|v| !v.is_finite()) {
                        no.refuse(format!(
                            "spec {:?}: centers must hold finite numbers, but one coordinate \
                             is not finite, which no row's distance could be read from. Pass \
                             finite coordinates in every center.",
                            self.name
                        ));
                    }
                    for (param, set) in [
                        ("warm_rows", warm_rows.is_some()),
                        ("warm_span", warm_span.is_some()),
                        ("init", init.is_some()),
                        ("seed", seed.is_some()),
                        ("update_every_rows", update_every_rows.is_some()),
                        ("update_every", update_every.is_some()),
                        ("split_merge", split_merge.is_some()),
                        ("split_merge_every_rows", split_merge_every_rows.is_some()),
                        ("split_merge_every", split_merge_every.is_some()),
                        ("dead_frac", dead_frac.is_some()),
                    ] {
                        if set {
                            no.refuse(format!(
                                "spec {:?}: {param} applies only when fitting centers from the \
                                 stream, not with fixed centers. Leave {param} out.",
                                self.name
                            ));
                        }
                    }
                } else if *learn == Some(false) {
                    no.refuse(format!(
                        "spec {:?}: learn=False requires centers to score against. Pass centers, \
                         or leave out learn.",
                        self.name
                    ));
                }
                if let Some(rule) = init
                    && !INIT_WORDS.contains(&rule.as_str())
                {
                    no.refuse(spec_words_refusal(&self.name, "init", &INIT_WORDS, rule));
                }
                if update_every_rows.is_some_and(|v| v == 0) {
                    no.refuse(format!(
                        "spec {:?}: update_every_rows must be at least 1, but it is 0. Set \
                     update_every_rows to 1 or more, where 1 moves the centers on every row.",
                        self.name
                    ));
                }
                if split_merge_every_rows.is_some_and(|v| v == 0) {
                    no.refuse(format!(
                        "spec {:?}: split_merge_every_rows must be at least 1, but it is 0. Set \
                     split_merge_every_rows to the learned rows between split-merge checks, 1 \
                     or more.",
                        self.name
                    ));
                }
                if let Some(v) = split_merge.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "split_merge",
                        "",
                        &Got::One(num_label(v)),
                        Some("to learn every row, with no split or merge"),
                        None,
                    ));
                }
                if let Some(v) = dead_frac.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "dead_frac",
                        "",
                        &Got::One(num_label(v)),
                        Some("to never re-place a center whose weight has decayed"),
                        Some(0.5),
                    ));
                }
                if let Some(v) = scale_floor.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                    &format!("spec {:?}", self.name),
                    "scale_floor",
                    "",
                    &Got::One(num_label(v)),
                    Some(
                        "to measure distances by each feature's exponentially weighted variance alone",
                    ),
                    None,
                ));
                }
                let std_on = standardize.unwrap_or(centers.is_none());
                if !std_on && scale_floor.is_some() {
                    no.refuse(format!(
                        "spec {:?}: scale_floor floors the variances that distances are measured \
                     in under standardize=True, but standardize is False, which measures in \
                     the features' own units. Leave scale_floor out, or set \
                     standardize=True.",
                        self.name
                    ));
                }
            }
            ModelKind::Micro {
                eps,
                beta_mu,
                max_clusters,
                prune_every,
                macro_link,
                standardize,
                scale_floor,
                ..
            } => {
                if !(eps.is_finite() && *eps > 0.0) {
                    no.refuse(format!(
                        "spec {:?}: eps must be finite and above 0, but it is {}. Set eps to \
                     the largest spread along each feature that one of the small clusters the \
                     model keeps may have, in the feature's standard deviations (its own \
                     units under standardize=False), such as 0.3.",
                        self.name,
                        num_label(*eps)
                    ));
                }
                if let Some(v) = beta_mu.filter(|v| !(v.is_finite() && *v > 0.0)) {
                    no.refuse(format!(
                        "spec {:?}: beta_mu must be finite and above 0, but it is {}. Set \
                     beta_mu to the weight, in rows of the stream's mean weight, at which one \
                     of the small clusters the model keeps stops counting as an outlier, such \
                     as 3.",
                        self.name,
                        num_label(v)
                    ));
                }
                if max_clusters.is_some_and(|v| v == 0) {
                    no.refuse(format!(
                        "spec {:?}: max_clusters must be at least 1, but it is 0. Set \
                     max_clusters to the most small clusters the model may keep at once.",
                        self.name
                    ));
                }
                if let Some(e) = prune_every
                    .as_ref()
                    .filter(|e| !non_negative(e.value()) || !e.value().is_finite())
                {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "prune_every",
                        " clock units",
                        &Got::One(e.to_string()),
                        Some("to prune and join, on every row, the small clusters the model keeps"),
                        None,
                    ));
                }
                if let Some(v) = macro_link.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "macro_link",
                        "",
                        &Got::One(num_label(v)),
                        Some("to join none of the small clusters the model keeps"),
                        None,
                    ));
                }
                if let Some(v) = scale_floor.filter(|v| *v < 0.0 || !v.is_finite()) {
                    no.refuse(at_least_zero(
                    &format!("spec {:?}", self.name),
                    "scale_floor",
                    "",
                    &Got::One(num_label(v)),
                    Some(
                        "to measure distances by each feature's exponentially weighted variance alone",
                    ),
                    None,
                ));
                }
                if *standardize == Some(false) && scale_floor.is_some() {
                    no.refuse(format!(
                        "spec {:?}: scale_floor floors the variances that distances are measured \
                     in under standardize=True, but standardize is False, which measures in \
                     the features' own units. Leave scale_floor out, or set \
                     standardize=True.",
                        self.name
                    ));
                }
            }
            ModelKind::EwClass {
                classes,
                covariance_type,
                precision_prior,
                window_size: window,
                // Checked with every windowed kind's (`window_cadence`).
                snapshot_every: _,
                max_rows_between_snapshots: _,
                window_budget: _,
                closed: _,
                priors,
                reg_param,
                var_smoothing,
                shrinkage,
                shrinkage_target,
                likelihood,
                alpha,
                binarize,
                norm,
                n_categories,
            } => {
                // A discrete likelihood (PLAN 808): its words, the settings
                // only it reads, and the Gaussian ones it does not; the
                // model checks the values ([`rheon_core::NaiveBayes`]).
                let lk = match likelihood.as_deref().map(rheon_core::Likelihood::parse) {
                    Some(Ok(lk)) => lk,
                    Some(Err(e)) => {
                        no.refuse(format!("spec {:?}: {e}", self.name));
                        None
                    }
                    None => None,
                };
                let lk_word = lk.map_or("gaussian", |l| l.name());
                if lk.is_none() && likelihood.as_deref().is_none_or(|w| w == "gaussian") {
                    for (key, given) in [
                        ("alpha", alpha.is_some()),
                        ("binarize", binarize.is_some()),
                        ("norm", norm.is_some()),
                        ("n_categories", n_categories.is_some()),
                    ] {
                        if given {
                            no.refuse(format!(
                                "spec {:?}: {key} applies only under a naive Bayes likelihood,                                  but likelihood is \"gaussian\". Set likelihood, or leave {key}                                  out.",
                                self.name
                            ));
                        }
                    }
                }
                if let Some(lk) = lk {
                    for (key, given, owner) in [
                        (
                            "binarize",
                            binarize.is_some(),
                            rheon_core::Likelihood::Bernoulli,
                        ),
                        ("norm", norm.is_some(), rheon_core::Likelihood::Complement),
                        (
                            "n_categories",
                            n_categories.is_some(),
                            rheon_core::Likelihood::Categorical,
                        ),
                    ] {
                        if given && lk != owner {
                            no.refuse(format!(
                                "spec {:?}: {key} applies only under likelihood {:?}, but \
                                 likelihood is {lk_word:?}. Leave {key} out.",
                                self.name,
                                owner.name()
                            ));
                        }
                    }
                    if lk == rheon_core::Likelihood::Categorical && n_categories.is_none() {
                        no.refuse(format!(
                            "spec {:?}: likelihood \"categorical\" needs n_categories, each \
                             feature's number of categories. List one count per feature.",
                            self.name
                        ));
                    }
                    if let Some(a) = alpha
                        && !(a.is_finite() && *a > 0.0)
                    {
                        no.refuse(format!(
                            "spec {:?}: alpha must be finite and above 0, but it is {}. Set \
                             alpha to the count each slot starts with, such as 1.",
                            self.name,
                            num_label(*a)
                        ));
                    }
                    if covariance_type.as_deref().is_some_and(|c| c != "diag") {
                        no.refuse(format!(
                            "spec {:?}: likelihood {lk_word:?} reads each feature alone, so it \
                             takes no covariance_type but \"diag\". Leave covariance_type out.",
                            self.name
                        ));
                    }
                    if *precision_prior != 0.0 {
                        no.refuse(format!(
                            "spec {:?}: precision_prior is the Gaussian likelihood's ridge, but \
                             likelihood is {lk_word:?}, which alpha smooths. Leave \
                             precision_prior out.",
                            self.name
                        ));
                    }
                    for (key, given) in [
                        ("reg_param", reg_param.is_some()),
                        ("var_smoothing", var_smoothing.is_some()),
                        ("shrinkage", shrinkage.is_some()),
                    ] {
                        if given {
                            no.refuse(format!(
                                "spec {:?}: {key} regularizes a Gaussian likelihood, but \
                                 likelihood is {lk_word:?}. Leave {key} out.",
                                self.name
                            ));
                        }
                    }
                    if lk == rheon_core::Likelihood::Complement && priors.is_some() {
                        no.refuse(format!(
                            "spec {:?}: likelihood \"complement\" reads no class prior, so \
                             priors would be ignored. Leave priors out.",
                            self.name
                        ));
                    }
                }
                for e in crate::spec::shrinkage_refusals(
                    self,
                    "ew_class",
                    shrinkage.as_ref(),
                    shrinkage_target.as_ref(),
                    self.k(),
                    window.is_some(),
                ) {
                    no.refuse(e);
                }
                if shrinkage.is_some() && reg_param.is_some() {
                    no.refuse(format!(
                        "spec {:?}: shrinkage and reg_param cannot both be set: each regularizes \
                         the same class covariance, so the two would compound. Leave one of \
                         them out.",
                        self.name
                    ));
                }
                if shrinkage.is_some() && covariance_type.as_deref() == Some("diag") {
                    no.refuse(format!(
                        "spec {:?}: shrinkage needs covariance_type \"full\" or \"tied\", but \
                         it is \"diag\": a diagonal class keeps its variances alone, which is no \
                         matrix to shrink. Use covariance_type \"full\" or \"tied\", or leave \
                         out shrinkage.",
                        self.name
                    ));
                }
                if let Some(w) = window
                    && (!w.value().is_finite() || w.value() <= 0.0)
                {
                    no.refuse(format!(
                        "spec {:?}: window_size must be finite and above 0, but it is {w}. Set \
                     window_size to the age, in clock units, past which a row counts for \
                     nothing, or leave it out for no hard window.",
                        self.name
                    ));
                }
                if self.targets.len() != 1 {
                    no.refuse(format!(
                        "spec {:?}: ew_class reads one target, the column of classes, but \
                     targets names {}. Set targets to that column alone.",
                        self.name,
                        columns_counted(self.targets.len())
                    ));
                }
                if classes.len() < 2 {
                    no.refuse(format!(
                        "spec {:?}: classes must list at least 2 classes, but it lists {}. List \
                     every class the column of classes holds in classes.",
                        self.name,
                        classes.len()
                    ));
                }
                let mut seen = std::collections::HashSet::new();
                if let Some(dup) = classes.iter().find(|c| !seen.insert(c.as_str())) {
                    no.refuse(format!(
                        "spec {:?}: classes must name each class once, but it lists {dup:?} \
                     more than once. Remove the repeats from classes.",
                        self.name
                    ));
                }
                if classes.iter().any(|c| c.is_empty()) {
                    no.refuse(format!(
                        "spec {:?}: classes must name each class, but one of its names is \
                     empty. Give that class a name.",
                        self.name
                    ));
                }
                let cov_parsed = match covariance_type {
                    Some(c) => match rheon_core::Covariance::parse(c) {
                        Ok(cv) => Some(cv),
                        Err(e) => {
                            no.refuse(format!("spec {:?}: {e}", self.name));
                            None
                        }
                    },
                    None => Some(rheon_core::Covariance::Full),
                };
                let has_reg = reg_param.is_some() || var_smoothing.is_some();
                if lk.is_some() {
                    // Checked with the likelihood's settings above.
                } else if has_reg {
                    if !(precision_prior.is_finite() && *precision_prior >= 0.0) {
                        no.refuse(format!(
                            "spec {:?}: precision_prior must be finite and at least 0 when \
                             reg_param or var_smoothing is set, but it is {}. Set \
                             precision_prior to 0 or a positive ridge.",
                            self.name,
                            num_label(*precision_prior)
                        ));
                    }
                } else if !(precision_prior.is_finite() && *precision_prior > 0.0) {
                    no.refuse(format!(
                        "spec {:?}: precision_prior must be finite and above 0, but it is {}. \
                     Set precision_prior to the positive ridge each class's covariance \
                     starts with.",
                        self.name,
                        num_label(*precision_prior)
                    ));
                }
                if let Some(r) = reg_param
                    && !(r.is_finite() && (0.0..=1.0).contains(r))
                {
                    no.refuse(format!(
                        "spec {:?}: reg_param must be finite and between 0 and 1, but it is {}. \
                         Set reg_param to a fraction in [0, 1], such as 0.1.",
                        self.name,
                        num_label(*r)
                    ));
                }
                if let Some(v) = var_smoothing.as_ref().filter(|_| lk.is_none()) {
                    if !(v.is_finite() && *v >= 0.0) {
                        no.refuse(format!(
                            "spec {:?}: var_smoothing must be finite and at least 0, but it is \
                             {}. Set var_smoothing to a non-negative fraction such as 1e-9.",
                            self.name,
                            num_label(*v)
                        ));
                    }
                    if let Some(cv) = cov_parsed
                        && cv != rheon_core::Covariance::Diagonal
                    {
                        no.refuse(format!(
                            "spec {:?}: var_smoothing applies only under covariance_type=\"diag\", \
                             but covariance_type is {:?}. Set covariance_type=\"diag\", or leave \
                             var_smoothing out.",
                            self.name,
                            cv.name()
                        ));
                    }
                    if reg_param.is_some() {
                        no.refuse(format!(
                            "spec {:?}: var_smoothing and reg_param cannot both be set: each sets \
                             a different non-fading diagonal regularizer. Leave one of them out.",
                            self.name
                        ));
                    }
                }
                if let Some(ps) = priors {
                    if ps.len() != classes.len() {
                        no.refuse(format!(
                            "spec {:?}: priors must list one probability per class ({}), but it \
                             lists {}. Give one positive probability per class, summing to 1.",
                            self.name,
                            classes.len(),
                            ps.len()
                        ));
                    } else if ps.iter().any(|p| !(p.is_finite() && *p > 0.0)) {
                        no.refuse(format!(
                            "spec {:?}: priors must each be finite and above 0. Set every class \
                             prior to a positive probability summing to 1.",
                            self.name
                        ));
                    } else {
                        let sum: f64 = ps.iter().sum();
                        if (sum - 1.0).abs() > 1e-6 {
                            no.refuse(format!(
                                "spec {:?}: priors must sum to 1, but they sum to {sum}. Set \
                                 priors so their sum is 1.",
                                self.name
                            ));
                        }
                    }
                }
            }
            // Checked above, with the features: its refusals come before the
            // shared checks so that `half_life` is named for what it is here.
            ModelKind::SeqTest { .. } => {}
            // Its features and its kernels are checked above; every value
            // is the model's own to check.
            ModelKind::Hawkes { .. } => {}
            // Its features are checked above. Every value is the model's own
            // to check, here at the call, among them the state's bytes
            // against `max_state_bytes` where the settings fix them (a window
            // of rows, `lm_window_rows`). A decay refused is `decays`' to say.
            ModelKind::Realized { window_size, .. } => {
                let bad_window = window_size
                    .as_ref()
                    .is_some_and(|w| !(w.value().is_finite() && w.value() > 0.0));
                if let Some(w) = window_size.as_ref().filter(|_| bad_window) {
                    no.refuse(format!(
                        "spec {:?}: window_size must be a finite span of the clock above \
                         0, but it is {w}. Give the span the estimators are measured over, \
                         or leave it out for no window.",
                        self.name
                    ));
                }
                if let Some((_, decay)) = self
                    .decays()
                    .ok()
                    .and_then(|d| d.into_iter().next())
                    .filter(|_| !bad_window)
                {
                    no.take(
                        crate::stream::realized_cfg(self, decay)
                            .and_then(|c| c.validate())
                            .map_err(|e| {
                                e.lines()
                                    .map(|l| {
                                        format!(
                                            "spec {:?}: {}",
                                            self.name,
                                            l.trim_start_matches("realized: ")
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            }),
                    );
                }
            }
            // Its features are checked above; its terms' shapes by the
            // builder of its configuration, every other value by the model.
            ModelKind::PowerVariation { window_size, .. } => {
                let bad_window = window_size
                    .as_ref()
                    .is_some_and(|w| !(w.value().is_finite() && w.value() > 0.0));
                if let Some(w) = window_size.as_ref().filter(|_| bad_window) {
                    no.refuse(format!(
                        "spec {:?}: window_size must be a finite span of the clock above \
                         0, but it is {w}. Give the span the terms are summed over, or \
                         leave it out for no window.",
                        self.name
                    ));
                }
                if let Some((_, decay)) = self
                    .decays()
                    .ok()
                    .and_then(|d| d.into_iter().next())
                    .filter(|_| !bad_window)
                {
                    no.take(
                        crate::stream::power_variation_cfg(self, decay)
                            .and_then(|c| c.validate())
                            .map_err(|e| {
                                e.lines()
                                    .map(|l| {
                                        format!(
                                            "spec {:?}: {}",
                                            self.name,
                                            l.trim_start_matches("power_variation: ")
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            }),
                    );
                }
            }
            // Its features are checked above. A decay is of the evidence the
            // parameters are fitted from, the shared checks' to read; the
            // start is rows or a span of the clock, not both; every other
            // value is the model's own to check, here at the call, under the
            // first decay the spec's grid gives, where the state's size
            // against its cap is known too.
            ModelKind::Garch {
                warm_rows,
                warm_span,
                ..
            } => {
                if warm_rows.is_some() && warm_span.is_some() {
                    no.refuse(format!(
                        "spec {:?}: warm_rows (a count of rows) and warm_span (a span of the \
                     clock) both say where the start closes. Leave one of them out.",
                        self.name
                    ));
                }
                // The recursion is a row's: its prediction is the one-step
                // variance after the newest return learned, which under a
                // delay is the delay's rows behind the row predicted.
                self.refuse_late_lags("garch", "the newest return learned", no);
                let decay = self
                    .decays()
                    .ok()
                    .and_then(|d| d.first().map(|(_, d)| *d))
                    .unwrap_or(rheon_core::Decay::Halflife(f64::INFINITY));
                no.take(
                    crate::stream::garch_cfg(self, decay)
                        .map(|_| ())
                        .map_err(|e| {
                            format!("spec {:?}: {}", self.name, e.trim_start_matches("garch: "))
                        }),
                );
            }
            // Its features are checked above; the decay and `min_weight` are
            // the shared checks', and every value of its own the model's.
            ModelKind::DistFit { .. } => {
                no.take(
                    crate::stream::dist_fit_cfg(self, rheon_core::Decay::Halflife(f64::INFINITY))
                        .map(|_| ())
                        .map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("dist_fit: ")
                            )
                        }),
                );
            }
            // Its features are checked above. A decay is legal: it acts on
            // the targets, the weight and the estimator's gain. Each start
            // is rows or a span of the clock, not both; every other value is
            // the model's own to check, at the call, where the state's size
            // against its cap is known too.
            ModelKind::Dcc {
                warm_rows,
                warm_span,
                margin_warm_rows,
                margin_warm_span,
                ..
            } => {
                for (rows, span, r, sp) in [
                    (
                        warm_rows.is_some(),
                        warm_span.is_some(),
                        "warm_rows",
                        "warm_span",
                    ),
                    (
                        margin_warm_rows.is_some(),
                        margin_warm_span.is_some(),
                        "margin_warm_rows",
                        "margin_warm_span",
                    ),
                ] {
                    if rows && span {
                        no.refuse(format!(
                            "spec {:?}: {r} (a count of rows) and {sp} (a span of the clock) \
                             both say where the start closes. Leave one of them out.",
                            self.name
                        ));
                    }
                }
                self.refuse_late_lags("dcc", "the newest returns learned", no);
                no.take(
                    crate::stream::dcc_cfg(self, Decay::Halflife(f64::INFINITY))
                        .map(|_| ())
                        .map_err(|e| {
                            format!("spec {:?}: {}", self.name, e.trim_start_matches("dcc: "))
                        }),
                );
            }

            // Its features are checked with the shared checks; every value is
            // the model's own to check, here at the call, where the state's
            // size against its cap is known too.
            ModelKind::Pca { .. } => {
                let decay = self
                    .decays()
                    .ok()
                    .and_then(|d| d.first().map(|(_, d)| *d))
                    .unwrap_or(rheon_core::Decay::Halflife(f64::INFINITY));
                no.take(
                    crate::stream::pca_cfg(self, decay)
                        .and_then(|cfg| cfg.validate())
                        .map_err(|e| {
                            format!("spec {:?}: {}", self.name, e.trim_start_matches("pca: "))
                        }),
                );
            }
            // Its features are checked with the shared checks; every value is
            // the model's own to check, here at the call.
            ModelKind::Gmm(_) => {
                let decay = self
                    .decays()
                    .ok()
                    .and_then(|d| d.first().map(|(_, d)| *d))
                    .unwrap_or(rheon_core::Decay::Halflife(f64::INFINITY));
                no.take(
                    crate::stream::gmm_cfg(self, decay)
                        .and_then(rheon_core::Gmm::new)
                        .map(|_| ())
                        .map_err(|e| {
                            format!("spec {:?}: {}", self.name, e.trim_start_matches("gmm: "))
                        }),
                );
            }
            // Its features are checked above. A decay scales every
            // centroid's weight alike; a window, which would take a row out
            // of a centroid, is refused where serde meets it (`renamed.rs`).
            // Every value is the model's own to check, here at the call,
            // where the state's size against its cap is known too, under the
            // first decay the spec's grid gives; the rest are checked by
            // `build_models` when the bank is built.
            ModelKind::TDigest { .. } => {
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                if let Some((_, decay)) = decays.first() {
                    no.take(
                        crate::stream::tdigest_cfg(self, *decay)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("tdigest: ")
                                )
                            }),
                    );
                }
            }
            // Its features are checked above. A decay is its rounded form and
            // a window its exact one, refused together by the model. Every
            // value is the model's own to check, here at the call, under
            // the first decay the spec's grid gives; the rest are checked by
            // `build_models` when the bank is built.
            ModelKind::DdSketch { .. } => {
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                if let Some((_, decay)) = decays.first() {
                    no.take(
                        crate::stream::ddsketch_cfg(self, *decay)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("ddsketch: ")
                                )
                            }),
                    );
                }
            }
            // Its one feature is checked above. Every value is the model's
            // own to check, here at the call, where the state's size against
            // its cap is known too, under the spec's first decay.
            ModelKind::Isotonic { .. } => {
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                if let Some((_, decay)) = decays.first() {
                    no.take(
                        crate::stream::isotonic_cfg(self, *decay)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("isotonic: ")
                                )
                            }),
                    );
                }
            }
            ModelKind::Krls(_) => {
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                for (_, decay) in &decays {
                    if let Err(e) = crate::spec::krls_cfg(self, *decay) {
                        no.refuse(format!(
                            "spec {:?}: {}",
                            self.name,
                            e.trim_start_matches("krls: ")
                        ));
                        break;
                    }
                }
            }
            ModelKind::Dependence(_) => {
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                let chosen = decays
                    .iter()
                    .find(|(_, d)| {
                        matches!(d, Decay::Halflife(h) if h.is_finite())
                            || matches!(d, Decay::Lam(l) if *l < 1.0)
                    })
                    .or_else(|| decays.first());
                if let Some((_, decay)) = chosen {
                    no.take(
                        crate::spec::dependence_cfg(self, *decay)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("dependence: ")
                                )
                            }),
                    );
                }
            }
            // Every value is the model's own to check, here at the call,
            // where the state's size against its cap is known too; the
            // decay is checked with the spec's others.
            // Its features are checked above; every value is the model's own.
            ModelKind::Spectral(_) => {
                no.take(
                    crate::stream::spectral_cfg(self, rheon_core::Decay::Halflife(f64::INFINITY))
                        .map(|_| ())
                        .map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("spectral: ")
                            )
                        }),
                );
            }
            ModelKind::VectorAr(_) => {
                // As for `ar`: under a delay the rows predicted would read
                // older lags than the rows learned.
                self.refuse_late_lags("vector_ar", "the targets' last values", no);
                no.take(
                    crate::spec::vector_ar_cfg(self, rheon_core::Decay::Halflife(f64::INFINITY))
                        .map(|_| ())
                        .map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("vector_ar: ")
                            )
                        }),
                );
            }
            ModelKind::HoeffdingTreeClassifier(t) => {
                crate::spec::tree::validate_hoeffding_tree_classifier(self, t, decay_key, no);
            }
            ModelKind::HoeffdingTreeRegressor(_) => {
                crate::spec::tree::validate_hoeffding_tree_regressor(self, decay_key, no);
            }
            ModelKind::AmfClassifier(t) => {
                crate::spec::amf::validate_amf_classifier(self, t, decay_key, no);
            }
            ModelKind::AmfRegressor(_) => {
                crate::spec::amf::validate_amf_regressor(self, decay_key, no);
            }
            ModelKind::HatClassifier(t) => {
                crate::spec::hat::validate_hat_classifier(self, t, decay_key, no);
            }
            ModelKind::HatRegressor(_) => {
                crate::spec::hat::validate_hat_regressor(self, decay_key, no);
            }
            ModelKind::ArfClassifier(t) => {
                crate::spec::arf::validate_arf_classifier(self, t, decay_key, no);
            }
            ModelKind::ArfRegressor(_) => {
                crate::spec::arf::validate_arf_regressor(self, decay_key, no);
            }
            ModelKind::OnlineBaggingClassifier(_)
            | ModelKind::OnlineBaggingRegressor(_)
            | ModelKind::OnlineBoostingClassifier(_) => {
                crate::spec::ensemble::validate_wrapper(self, no);
            }
            ModelKind::SgtClassifier(t) => {
                crate::spec::sgt::validate_sgt_classifier(self, t, decay_key, no);
            }
            ModelKind::SgtRegressor(_) => {
                crate::spec::sgt::validate_sgt_regressor(self, decay_key, no);
            }
            ModelKind::AmRules(_) => {
                crate::spec::amrules::validate_amrules(self, decay_key, no);
            }
            // Every value is the model's own to check, under each decay
            // the spec's grid gives, where the window's bytes against the
            // cap are known too.
            ModelKind::KnnRegressor(_) => crate::spec::knn::validate_knn_regressor(self, no),
            ModelKind::KnnClassifier(t) => crate::spec::knn::validate_knn_classifier(self, t, no),
            ModelKind::Fm(_) => crate::spec::fm::validate_fm(self, no),
            ModelKind::Multinomial(m) => {
                crate::spec::multinomial::validate_multinomial(self, m, no);
            }
            ModelKind::Tobit(_) => {
                crate::spec::tobit::validate_tobit(self, no);
            }
            ModelKind::DynamicFactor(_) => {
                // A row learned late steps the factors' VAR a row late: its
                // filter and its predictions would read different rows.
                self.refuse_late_lags("dynamic_factor", "the factors filtered to the last row", no);
                crate::spec::dynamic_factor::validate_dynamic_factor(self, no);
            }
            ModelKind::Ordinal(o) => crate::spec::ordinal::validate_ordinal(self, o, no),
            // A decay forgets the rows the parameters are estimated from
            // (given parameters, which nothing estimates, refuse one). Every
            // value is the model's own to check, here at the call, where the
            // state's size against its cap is known too, under the first
            // decay the spec's grid gives; the rest are checked by
            // `build_models` when the bank is built.
            ModelKind::Sarima { .. } => {
                // As `ar`'s: a row learned late reads lags one slot back,
                // a row predicted the last values learned.
                self.refuse_late_lags("sarima", "the target's last slots", no);
                let decays = self
                    .decays()
                    .unwrap_or_else(|_| vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
                if let Some((_, decay)) = decays.first() {
                    no.take(
                        crate::stream::sarima_cfg(self, *decay)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("sarima: ")
                                )
                            }),
                    );
                }
            }
            ModelKind::Ar { lags, .. } => {
                // An order is a coefficient, and an output field, a lag: an
                // output's width, which no cap lifts. A deep lag is listed.
                if let Some(p) = lags.order_past_its_bound() {
                    no.refuse(format!(
                        "spec {:?}: lags as an order must be at most {}, but it is {p}: an order \
                         fits a coefficient, and writes an output field, for every lag up to \
                         it. Give a lower order, or list the lags to keep, such as [1, {p}].",
                        self.name,
                        rheon_core::MAX_LAG
                    ));
                }
                // A late target joins the lags late: a row learned under an
                // embargo reads lags one row back, but a row predicted reads
                // the last values learned, the embargo's span back, so the
                // fit and its predictions would not be the same regression.
                self.refuse_late_lags("ar", "the target's last values", no);
                no.take(
                    crate::stream::ar_cfg(self, rheon_core::Decay::Halflife(f64::INFINITY))
                        .map(|_| ())
                        .map_err(|e| {
                            format!("spec {:?}: {}", self.name, e.trim_start_matches("ar: "))
                        }),
                );
            }
            // The shared checks (non-empty features and targets, no column on
            // both sides, a decay, `min_weight` per target, no residual
            // diagnostics) and one of its own: given edges and the knobs for
            // learning them are two ways of saying where the bins are, and a
            // spec that says both is a spec with a mistake in it. The core
            // checks the edges and the lags themselves.
            ModelKind::Marginal {
                bins,
                bin_rule,
                bin_warm_rows,
                bin_edges,
                bin_budget,
                bin_stat,
                bin_huber_delta,
                bin_refit_rows,
                refit_budget,
                window_size: window,
                lags,
                cross_lags,
                window_lags,
                feature_moments,
                bin_warm_span,
                bin_refit_span,
                ..
            } => {
                /// `a`, `a and b`, `a, b and c`.
                fn listed_and(v: &[&str]) -> String {
                    match v.split_last() {
                        Some((last, rest)) if !rest.is_empty() => {
                            format!("{} and {last}", rest.join(", "))
                        }
                        _ => v.join(""),
                    }
                }
                // Where the feature moments are kept (docs/PLAN.md task 125).
                // The core refuses `"shared"` with a window too, and says
                // why; here it is refused where the spec is made. With lags
                // it is taken: each feature's autocovariance at each lag is
                // then kept once, beside the shared moments.
                match feature_moments.as_deref() {
                    None | Some("per_target") => {}
                    Some("shared") if window.is_some() => {
                        no.refuse(format!(
                            "spec {:?}: feature_moments=\"shared\" and window_size cannot both \
                         be set: the hard window removes a row's moments about each \
                         feature's mean over its target's rows, and the shared mean also \
                         moves on rows where that target is null, so the moments the hard \
                         window removes would not match the ones it added. Set \
                         feature_moments=\"per_target\", or leave out window_size.",
                            self.name
                        ));
                    }
                    Some("shared") => {}
                    Some(other) => {
                        no.refuse(spec_words_refusal(
                            &self.name,
                            "feature_moments",
                            &["per_target", "shared"],
                            other,
                        ));
                    }
                }
                // An empty list asks for nothing, as `ew_cov`'s does.
                if lags.as_ref().is_some_and(Vec::is_empty) {
                    no.refuse(format!(
                        "spec {:?}: lags must hold at least one lag, but it is empty. Give at \
                     least one lag, such as [1], or leave lags out.",
                        self.name
                    ));
                }
                // Lags under a window cost the snapshot its lag moments, and
                // the spec says so by name before it pays (the user,
                // 2026-09-28: "implement but with an api parameter that
                // documents the impact"; docs/PLAN.md task 137).
                let n_lags = lags.as_ref().map_or(0, Vec::len);
                match (window.is_some(), n_lags > 0, window_lags.unwrap_or(false)) {
                    (true, true, false) => {
                        let (p, t) = (self.k() as f64, self.m() as f64);
                        let l = n_lags as f64;
                        let c = cross_lags.as_ref().map_or(l, |c| c.len() as f64);
                        let base = (3.0 * p + 5.0) * t;
                        // The lagged products, the lagged rows' own sums
                        // and the rows' sums now over the rows matched
                        // with a lagged one, with their weights.
                        let more = 6.0 * l * t + 3.0 * (l + c) * p * t;
                        no.refuse(format!(
                            "spec {:?}: lags under a hard window need window_lags=True, since \
                         each snapshot then also holds the lag moments: {more} values \
                         beside the {base} it holds without them, {} times the size. Set \
                         window_lags=True to accept that, adding cross_lags=[] to hold the \
                         fewest, or leave out window_size or lags.",
                            self.name,
                            crate::figures::three_figures(
                                (base + more) / base,
                                crate::figures::Round::Up
                            )
                        ));
                    }
                    (window_set, lags_set, true) if !(window_set && lags_set) => {
                        no.refuse(format!(
                            "spec {:?}: window_lags applies only with both window_size and lags, \
                         but {}. Leave window_lags out, or set {}.",
                            self.name,
                            match (window_set, lags_set) {
                                (false, false) => "neither is set",
                                (false, true) => "window_size is not set",
                                _ => "lags is not set",
                            },
                            match (window_set, lags_set) {
                                (false, false) => "window_size and lags",
                                (false, true) => "window_size",
                                _ => "lags",
                            }
                        ));
                    }
                    _ => {}
                }
                if bin_edges.is_some()
                    && (bins.is_some()
                        || bin_rule.is_some()
                        || bin_warm_rows.is_some()
                        || bin_warm_span.is_some())
                {
                    let learning: Vec<&str> = [
                        ("bins", bins.is_some()),
                        ("bin_rule", bin_rule.is_some()),
                        ("bin_warm_rows", bin_warm_rows.is_some()),
                        ("bin_warm_span", bin_warm_span.is_some()),
                    ]
                    .into_iter()
                    .filter_map(|(k, given)| given.then_some(k))
                    .collect();
                    no.refuse(format!(
                        "spec {:?}: bin_edges fixes the bins, but {} also set, which {} how to \
                     learn them. Leave out bin_edges, or {}.",
                        self.name,
                        match learning.as_slice() {
                            [one] => format!("{one} is"),
                            many => format!("{} are", listed_and(many)),
                        },
                        if learning.len() == 1 { "sets" } else { "set" },
                        listed_and(&learning)
                    ));
                }
                // Learning the bins needs bins to learn: without `bins` (and
                // without `bin_edges`, refused beside them above) these were
                // taken and had no effect, where `bin_budget` and `bin_stat`
                // without bins are refused (task 356).
                if bins.is_none()
                    && bin_edges.is_none()
                    && (bin_rule.is_some() || bin_warm_rows.is_some() || bin_warm_span.is_some())
                {
                    let learning: Vec<&str> = [
                        ("bin_rule", bin_rule.is_some()),
                        ("bin_warm_rows", bin_warm_rows.is_some()),
                        ("bin_warm_span", bin_warm_span.is_some()),
                    ]
                    .into_iter()
                    .filter_map(|(k, given)| given.then_some(k))
                    .collect();
                    let named = listed_and(&learning);
                    no.refuse(format!(
                        "spec {:?}: {named} {} how to learn the bins, but bins is not set, so \
                     there are none to learn. Set bins, or leave {named} out.",
                        self.name,
                        if learning.len() == 1 { "sets" } else { "set" },
                    ));
                }
                if bin_budget.is_some() && bins.is_none() && bin_edges.is_none() {
                    no.refuse(format!(
                        "spec {:?}: bin_budget bounds the memory of the bins, but neither bins \
                     nor bin_edges is set. Set bins or bin_edges, or leave bin_budget out.",
                        self.name
                    ));
                }
                // Each bin's location (docs/PLAN.md task 272 (c)): a
                // statistic of the bins, so it needs them; its cut belongs to
                // `"huber"` alone, and a cut given under the mean was taken
                // and ignored.
                match bin_stat.as_deref() {
                    None | Some("mean") | Some("huber") => {}
                    Some(other) => {
                        no.refuse(spec_words_refusal(
                            &self.name,
                            "bin_stat",
                            &["mean", "huber"],
                            other,
                        ));
                    }
                }
                if bin_stat.is_some() && bins.is_none() && bin_edges.is_none() {
                    no.refuse(format!(
                        "spec {:?}: bin_stat sets each bin's location, but neither bins nor \
                     bin_edges is set. Set bins or bin_edges, or leave bin_stat out.",
                        self.name
                    ));
                }
                if bin_huber_delta.is_some() && bin_stat.as_deref() != Some("huber") {
                    no.refuse(format!(
                        "spec {:?}: bin_huber_delta is the cut of bin_stat=\"huber\", but \
                     bin_stat is {:?}. Leave bin_huber_delta out, or set \
                     bin_stat=\"huber\".",
                        self.name,
                        bin_stat.as_deref().unwrap_or("mean")
                    ));
                } else if let Some(d) = bin_huber_delta.filter(|d| !positive(d.0)) {
                    no.refuse(format!(
                        "spec {:?}: bin_huber_delta must be above 0, but it is {}. Set \
                     bin_huber_delta to a positive cut, or to inf for the mean.",
                        self.name,
                        num_label(d.0)
                    ));
                }
                no.take(checks::check_bin_refit(
                    &self.name,
                    bin_stat.as_deref(),
                    *bin_huber_delta,
                    (bin_refit_rows.is_some(), bin_refit_span.is_some()),
                    *refit_budget,
                ));
                // A count and a span of the clock both say how long the
                // first rows are held.
                for (span, rows, given) in [
                    (
                        "bin_warm_span",
                        "bin_warm_rows",
                        bin_warm_span.is_some() && bin_warm_rows.is_some(),
                    ),
                    (
                        "bin_refit_span",
                        "bin_refit_rows",
                        bin_refit_span.is_some() && bin_refit_rows.is_some(),
                    ),
                ] {
                    if given {
                        no.refuse(format!(
                            "spec {:?}: {span} (a span of the clock) and {rows} (a count of \
                             rows) both say how long the first rows are held. Leave one of \
                             them out.",
                            self.name
                        ));
                    }
                }
                // The lag ring is sized before the first row: `[2^62]`
                // panicked inside the builder (review 2026-10-06, CD10).
                if let Some(lag_list) = lags.as_ref()
                    && let Some(&l) = lag_list.iter().max()
                {
                    let instances = self.decays().map_or(1, |d| d.len()) as u64;
                    let b = rheon_core::marginal_lag_bytes(
                        self.k(),
                        self.m(),
                        lag_list,
                        cross_lags.as_deref(),
                    );
                    let bytes = (b < u64::MAX)
                        .then(|| b.checked_mul(instances))
                        .flatten()
                        .and_then(|b| b.checked_add(self.window_origin_bytes()));
                    no.take(
                        rheon_core::check_lag_ceiling_bytes(
                            "lags",
                            l,
                            self.state_cap_given(),
                            bytes,
                        )
                        .map_err(|e| format!("spec {:?}: {e}", self.name)),
                    );
                }
            }
            ModelKind::Bocpd {
                hazard,
                hazard_col,
                hazard_rows,
                ..
            } => {
                // The model reads `targets[0]` as the hazard whatever the name
                // here says, so the two must be one column (review
                // 2026-09-12, C20).
                // The slot is the column itself, not a table: a table's name
                // means nothing here, and its column is what the model would
                // read (review 2026-09-26, D4: the names were compared, so a
                // table named like the hazard put another column in the slot).
                if let Some(h) = hazard_col
                    && self.targets.defs() != [crate::targets::TargetDef::plain(h.clone())]
                {
                    no.refuse(format!(
                        "spec {:?}: bocpd reads hazard_col {h:?} as its one target, but targets \
                     is {:?}. Set targets to [{h:?}], the column itself.",
                        self.name,
                        self.targets.as_slice()
                    ));
                }
                if self.half_life.is_some() || self.lam.is_some() {
                    no.refuse(format!(
                        "spec {:?}: {} does not apply to bocpd, which forgets at each break, at \
                     the rate hazard_rows or hazard sets. Leave {} out, and set hazard_rows \
                     or hazard instead.",
                        self.name, decay_key, decay_key
                    ));
                }
                // Two readings of one chance, refused together as every pair
                // of a count and a span is (task 547): `hazard_rows` the
                // chance after each row, `hazard` the chance over each clock
                // step before the row.
                if let (Some(h), Some(r)) = (hazard, hazard_rows) {
                    no.refuse(format!(
                        "spec {:?}: hazard ({h}) and hazard_rows ({r}) cannot both be set: \
                     hazard_rows is the expected rows between changepoints, a chance of a \
                     break after each row, and hazard the expected clock time between them, \
                     a chance over each clock step. Give one.",
                        self.name
                    ));
                }
                // A column's value is the chance of a break after its row, and
                // `hazard`'s the chance of the step before each row: a null
                // falling back to it would put both on one boundary (task
                // 179). A column falls back to `hazard_rows`.
                if let (Some(c), Some(h)) = (hazard_col, hazard) {
                    no.refuse(format!(
                        "spec {:?}: hazard_col {c:?} and hazard ({h}) cannot both be set: the \
                     column gives a chance of a break after each row, and hazard a chance \
                     over each clock step. Give the column's fallback as hazard_rows, or \
                     leave out hazard_col.",
                        self.name
                    ));
                }
                no.take(crate::stream::bocpd_cfg(self).map(|_| ()));
            }
            ModelKind::CorrChange { scalar, kind, .. } => {
                if !scalar.unwrap_or(false) && (self.half_life.is_some() || self.lam.is_some()) {
                    // `scalar` itself applies only to the two kinds that
                    // take it, so it is offered only there.
                    no.refuse(if kind.as_deref() == Some("window") {
                        format!(
                            "spec {:?}: {decay_key} does not apply to corrchange under \
                         kind=\"window\", which does not decay. Leave {decay_key} out.",
                            self.name
                        )
                    } else {
                        format!(
                            "spec {:?}: {decay_key} applies to corrchange only under \
                         scalar=True, where it sets how fast the spread each feature is \
                         divided by forgets. Leave {decay_key} out, or set scalar=True.",
                            self.name
                        )
                    });
                }
                // The model's own checks too, `n_perm`'s ceiling among them,
                // so a spec meets them here (review 2026-10-06, CD10).
                // The configuration's own problems stop the model's checks,
                // which read the configuration it builds.
                match crate::stream::corrchange_cfg(self) {
                    Ok(c) => {
                        no.take(c.validate());
                    }
                    Err(e) => {
                        no.take(Err(e));
                        let _ = no.stop_here();
                    }
                }
            }
            ModelKind::Hmm {
                k,
                exog_tvtp,
                targets,
                ..
            } => {
                // `k` sizes the transition matrix and the states before the
                // first row, as `kmeans`' sizes its centres; held here before
                // the configuration is built from it (review 2026-10-06,
                // CF2's sibling). The configuration reads it, so a refused
                // `k` stops the model's checks here.
                let k_ok = no.take(rheon_core::Hmm::check_k(*k));
                // As `bocpd`'s `hazard_col` (review 2026-09-12, C20).
                if let Some([y]) = targets.as_deref() {
                    let mut want = vec![crate::targets::TargetDef::plain(y.clone())];
                    want.extend(
                        exog_tvtp
                            .iter()
                            .map(|z| crate::targets::TargetDef::plain(z.clone())),
                    );
                    if self.targets.defs() != want.as_slice() {
                        let cols: Vec<&str> = std::iter::once(y.as_str())
                            .chain(exog_tvtp.as_deref())
                            .collect();
                        no.refuse(format!(
                            "spec {:?}: hmm regresses its one target, {y:?}{}, so the spec's own \
                             targets are {cols:?}, but they are given as {:?}. Leave them out, or \
                             set them to {cols:?}.",
                            self.name,
                            if exog_tvtp.is_some() {
                                ", and reads exog_tvtp after it"
                            } else {
                                ""
                            },
                            self.targets.as_slice()
                        ));
                    }
                } else if let Some(why) = self.hmm_not_one_target() {
                    no.refuse(why);
                } else if let Some(z) = exog_tvtp
                    && self.targets.defs() != [crate::targets::TargetDef::plain(z.clone())]
                {
                    no.refuse(format!(
                        "spec {:?}: hmm reads exog_tvtp {z:?} as its one target, but targets is \
                     {:?}. Set targets to [{z:?}], the column itself.",
                        self.name,
                        self.targets.as_slice()
                    ));
                }
                if k_ok {
                    no.take(crate::stream::hmm_cfg(self).map(|_| ()));
                    no.take(self.check_smoother());
                } else {
                    let _ = no.stop_here();
                }
            }
            ModelKind::Glm {
                family,
                var_power,
                alpha,
                refit_budget,
                solve_every,
                ..
            } => {
                no.take(check_refit_budget(&self.name, *refit_budget));
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
                // The power is the Tweedie family's: refused where nothing
                // reads it, as `pa`'s `c` is under mode="pa".
                let family = family.as_deref().unwrap_or("poisson");
                if var_power.is_some() && family != "tweedie" {
                    no.refuse(format!(
                        "spec {:?}: var_power is the Tweedie family's power, but family is \
                         {family:?}, which reads none. Leave var_power out, or set \
                         family=\"tweedie\".",
                        self.name
                    ));
                }
                // And `alpha` the negative binomial's, which needs one.
                if alpha.is_some() != (family == "negative_binomial") {
                    no.refuse(if alpha.is_some() {
                        format!(
                            "spec {:?}: alpha is the negative binomial family's \
                             overdispersion, but family is {family:?}, which reads none. \
                             Leave alpha out, or set family=\"negative_binomial\".",
                            self.name
                        )
                    } else {
                        format!(
                            "spec {:?}: the negative binomial family needs alpha, its \
                             overdispersion (the share of the mean's square in the \
                             variance), and none was given. Set alpha above 0: a fit of \
                             the negative binomial to past data estimates it.",
                            self.name
                        )
                    });
                }
                // The words, the numbers being the model's own to check as
                // it is built;
                // and the refit's buffers against the group's cap, here at the
                // call, where their size is known.
                no.take(crate::stream::glm_cfg(self).and_then(|c| {
                    c.check_refit_cap().map_err(|e| {
                        format!("spec {:?}: {}", self.name, e.trim_start_matches("glm: "))
                    })
                }));
            }
            ModelKind::Expectile {
                refit_budget,
                window_size,
                solve_every,
                ..
            } => {
                no.take(check_refit_budget(&self.name, *refit_budget));
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
                let bad_window = window_size
                    .as_ref()
                    .is_some_and(|w| !(w.value().is_finite() && w.value() > 0.0));
                if let Some(w) = window_size
                    .as_ref()
                    .filter(|w| !(w.value().is_finite() && w.value() > 0.0))
                {
                    no.refuse(format!(
                        "spec {:?}: window_size must be a finite span of the clock above \
                         0, but it is {w}. Give the span the fit keeps rows of, or leave it \
                         out for no window.",
                        self.name
                    ));
                }
                // The settings, here at the call: the model's own checks,
                // among them the state's bytes against `max_state_bytes`
                // where the settings fix them (a refit buffer, a window of
                // rows). A decay refused is `decays`' to say.
                if let Some((_, decay)) = self
                    .decays()
                    .ok()
                    .and_then(|d| d.into_iter().next())
                    .filter(|_| !bad_window)
                {
                    no.take(
                        crate::stream::expectile_cfg(self, decay)
                            .and_then(|c| c.validate())
                            .map_err(|e| {
                                e.lines()
                                    .map(|l| {
                                        format!(
                                            "spec {:?}: {}",
                                            self.name,
                                            l.trim_start_matches("expectile: ")
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            }),
                    );
                }
            }
            // The terms read against the features, and the model's own
            // checks of them (a joint cumulant, `bias=False` past order 4, a
            // lag of part of a row, the state's bytes where the settings fix
            // them), here at the call. A decay refused is `decays`' to say.
            ModelKind::EwmMoments { .. } => {
                if let Some((_, decay)) = self.decays().ok().and_then(|d| d.into_iter().next()) {
                    no.take(super::ewm_moments_cfg(self, decay).and_then(|c| c.validate()));
                }
            }
            ModelKind::Audit { .. } => {
                if self.half_life.is_some() || self.lam.is_some() {
                    no.refuse(format!(
                        "spec {:?}: {decay_key} does not apply to audit, which counts every row \
                     with no decay. Leave {decay_key} out.",
                        self.name
                    ));
                }
                if self.weight.is_some() {
                    no.refuse(format!(
                        "spec {:?}: weight does not apply to audit, which counts a value \
                     whatever its row weighs. Leave weight out. To audit the weight column, \
                     list it among the columns the audit reads.",
                        self.name
                    ));
                }
                if self.embargo.is_some() {
                    no.refuse(format!(
                        "spec {:?}: embargo does not apply to audit, which has no target to \
                     wait for. Leave embargo out.",
                        self.name
                    ));
                }
                if self.min_weight.is_some() {
                    // Taken and ignored until review 6 (F-10).
                    no.refuse(format!(
                        "spec {:?}: min_weight does not apply to audit, which predicts nothing \
                     to withhold. Leave min_weight out.",
                        self.name
                    ));
                }
                if self.group_close.is_some() {
                    // A closed group's counts left the bank with its stream,
                    // so `audit()` and `check()` never saw them (review 6,
                    // C-3 and F-3).
                    no.refuse(format!(
                        "spec {:?}: group_close does not apply to audit: a closed group's counts \
                     would leave the bank with it, where bank.audit() and bank.check() \
                     cannot read them. Leave group_close out.",
                        self.name
                    ));
                }
                no.take(crate::stream::audit_cfg(self).map(|_| ()));
            }
            ModelKind::Rcov { spot_bandwidth, .. } => {
                let spot = spot_bandwidth.is_some();
                if self.rcov_has_block() && (self.group.is_none() || self.group_close.is_none()) {
                    const SET_GROUP: &str = "group to the column that names each block";
                    const SET_CLOSE: &str = "group_close to \"monotone\" or \"session\"";
                    let (missing, set) = match (self.group.is_none(), self.group_close.is_none()) {
                        (true, true) => (
                            "group and group_close are",
                            format!("{SET_GROUP}, and {SET_CLOSE}"),
                        ),
                        (true, false) => ("group is", SET_GROUP.to_string()),
                        _ => ("group_close is", SET_CLOSE.to_string()),
                    };
                    no.refuse(format!(
                        "spec {:?}: rcov needs group and group_close, since it writes each \
                     block's covariance when its group closes, but {missing} not set. Set \
                     {set}{}.",
                        self.name,
                        if spot {
                            ""
                        } else {
                            ", or set spot_bandwidth for a covariance at every row"
                        }
                    ));
                }
                if self.embargo.is_some() && self.group_close.is_none() {
                    no.refuse(format!(
                        "spec {:?}: embargo does not apply to rcov, which has no target to \
                     wait for. Leave embargo out.",
                        self.name
                    ));
                }
                if spot && (self.half_life.is_some() || self.lam.is_some()) {
                    no.refuse(format!(
                        "spec {:?}: {decay_key} does not apply to rcov, whose covariance at \
                     each row decays by spot_bandwidth. Leave {decay_key} out.",
                        self.name
                    ));
                } else if self.half_life.is_some() || self.lam.is_some() {
                    no.refuse(format!(
                        "spec {:?}: {decay_key} does not apply to rcov, whose covariance is a \
                     sum over each block that group_close ends, with no decay. Leave \
                     {decay_key} out.",
                        self.name
                    ));
                }
                no.take(crate::stream::rcov_cfg(self).map(|_| ()));
            }
            // Every parameter check is `DecoCfg::validate`'s, so that the
            // CLI and the bank get the same messages; the configuration
            // resolves the blocks by name, a column that is not a feature
            // among them.
            ModelKind::Deco { .. } => {
                no.take(crate::stream::deco_cfg(self).map(|_| ()));
            }
            ModelKind::Ftrl {
                alpha,
                beta,
                l1,
                l2,
                max_step,
                ..
            } => {
                // At `inf` each is no setting: `alpha` leaves `-z/l2`, and
                // `beta`, `l1` or `l2` zeroes every coordinate for ever
                // (review 2026-09-12, S27).
                if let Some(a) = alpha.filter(|a| *a <= 0.0 || !a.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: alpha must be finite and above 0, but it is {}. Set alpha to \
                     a finite positive learning rate, such as the default 0.1.",
                        self.name,
                        num_label(a)
                    ));
                }
                for (name, v, zero) in [
                    ("beta", beta, None),
                    ("l1", l1, Some("for no L1 penalty")),
                    ("l2", l2, Some("for no L2 penalty")),
                ] {
                    if let Some(v) = v.filter(|v| *v < 0.0 || !v.is_finite()) {
                        no.refuse(at_least_zero(
                            &format!("spec {:?}", self.name),
                            name,
                            "",
                            &Got::One(num_label(v)),
                            zero,
                            None,
                        ));
                    }
                }
                if let Some(c) = max_step.filter(|c| !positive(c.0)) {
                    no.refuse(format!(
                        "spec {:?}: max_step must be above 0, but it is {}. Set max_step to a \
                         positive per-coordinate step limit, such as 1, or to inf for no cap.",
                        self.name,
                        num_label(c.0)
                    ));
                }
            }
            ModelKind::Huber {
                huber_delta,
                huber_scale,
                huber_scale_half_life,
                ridge,
                ridge_factor,
                standardize,
                ridge_scale,
                solve_every,
                feature_sets,
                refit_budget,
                norm,
                ..
            } => {
                const HUBER_NORM: [&str; 5] = ["huber", "tukey", "andrews", "hampel", "ramsay"];
                let norm_known = norm
                    .as_ref()
                    .is_none_or(|n| HUBER_NORM.contains(&n.as_str()));
                if let Some(n) = norm
                    && !norm_known
                {
                    no.refuse(spec_words_refusal(&self.name, "norm", &HUBER_NORM, n));
                }
                if let Some(d) = huber_delta.filter(|d| !positive(d.0)) {
                    no.refuse(format!(
                        "spec {:?}: huber_delta must be above 0, but it is {}. Set huber_delta \
                     to a positive cut in units of the residuals' scale, or to inf for least \
                     squares.",
                        self.name,
                        num_label(d.0)
                    ));
                }
                if norm.as_deref() == Some("ramsay")
                    && huber_delta.is_some_and(|d| d.0.is_infinite())
                {
                    no.refuse(format!(
                        "spec {:?}: huber_delta must be finite under norm=\"ramsay\", \
                         because its weight exp(-huber_delta * |e| / s) drops every nonzero \
                         residual to 0 at inf. Set huber_delta to a finite positive value, such \
                         as 0.3.",
                        self.name
                    ));
                }
                no.take(check_huber_scale(
                    &self.name,
                    huber_scale.as_deref(),
                    huber_scale_half_life.as_ref(),
                ));
                no.take(check_ridge(&self.name, *ridge));
                for e in check_ridge_factor(
                    &self.name,
                    *ridge_factor,
                    ridge.is_some(),
                    *standardize,
                    *ridge_scale == RidgeScale::Sum,
                    false,
                ) {
                    no.refuse(e);
                }
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
                no.take(check_feature_sets(
                    &self.name,
                    &self.features,
                    feature_sets.as_deref(),
                ));
                no.take(check_refit_budget(&self.name, *refit_budget));
            }
            ModelKind::Quantile {
                quantile,
                quantile_eps,
                ridge,
                ridge_factor,
                standardize,
                solve_every,
                refit_budget,
                ..
            } => {
                no.take(check_refit_budget(&self.name, *refit_budget));
                if !(0.0 < *quantile && *quantile < 1.0) {
                    no.refuse(format!(
                        "spec {:?}: quantile must be above 0 and below 1, but it is {}. Set \
                     quantile to the level to fit, such as 0.5 for the median.",
                        self.name,
                        num_label(*quantile)
                    ));
                }
                // A floor of `inf` weighs every row 0: a model that never
                // learns (review 2026-09-12, S27).
                if let Some(e) = quantile_eps.filter(|e| !positive(*e) || !e.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: quantile_eps must be finite and above 0, but it is {}. Set \
                     quantile_eps to the half-width of the band the fit steps in, in units \
                     of the residuals' scale.",
                        self.name,
                        num_label(e)
                    ));
                }
                no.take(check_ridge(&self.name, *ridge));
                for e in check_ridge_factor(
                    &self.name,
                    *ridge_factor,
                    ridge.is_some(),
                    *standardize,
                    false,
                    false,
                ) {
                    no.refuse(e);
                }
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
            }
            ModelKind::Kalman {
                coef_half_life,
                q,
                obs_var,
                p0,
                revert_half_life,
                horizons,
                coef_prior,
                ..
            } => {
                let labels: Vec<String> = horizons
                    .iter()
                    .flatten()
                    .map(crate::SpanHorizon::label)
                    .collect();
                no.take(
                    crate::spec::check_horizon_labels("kalman", &labels).map_err(|e| {
                        format!("spec {:?}: {}", self.name, e.trim_start_matches("kalman: "))
                    }),
                );
                let k_total = self.k() + usize::from(self.fit_intercept);
                // The intercept is a coefficient only where the spec fits one.
                let (included, each) = if self.fit_intercept {
                    (", intercept included", "the intercept first")
                } else {
                    ("", "one for each feature in order")
                };
                // One way of giving the process noise: `coef_half_life` was
                // required, and ignored beside `q` (review 2026-10-06, PC6).
                // Nonlinear observation families require explicit `q` and are
                // checked in `check_kalman_obs`.
                if self.kalman_is_gaussian_identity() {
                    match (coef_half_life, q) {
                        (Some(_), Some(_)) => {
                            no.refuse(format!(
                                "spec {:?}: coef_half_life and q cannot both be set: q gives the \
                             drift of each coefficient outright, and coef_half_life derives it. \
                             Leave out coef_half_life, or q.",
                                self.name
                            ));
                        }
                        (None, None) => {
                            no.refuse(format!(
                                "spec {:?}: kalman needs coef_half_life or q, but neither is set. \
                             Set coef_half_life to how fast a coefficient may drift, or q to its \
                             drift outright.",
                                self.name
                            ));
                        }
                        _ => {}
                    }
                }
                // A list one value or one per coefficient long; each value
                // above 0, `inf` meaning `what_inf`.
                // Each value is shown as the spec gave it: a duration as its
                // text, not its seconds.
                let mut per_coef = |key: &str, hs: &[Span], what_inf: &str| {
                    if hs.len() != 1 && hs.len() != k_total {
                        no.refuse(format!(
                            "spec {:?}: {key} must list one value, or one for each of the \
                         {k_total} coefficients{included}, but it lists {}. Give one value, \
                         which every coefficient takes, or a list of {k_total}, {each}.",
                            self.name,
                            hs.len()
                        ));
                    }
                    let bad: Vec<String> = hs
                        .iter()
                        .filter(|h| !positive(h.value()))
                        .map(Span::to_string)
                        .collect();
                    if !bad.is_empty() {
                        let (is, which) = match (hs.len(), bad.len()) {
                            (1, _) => ("it is", key.to_string()),
                            (_, 1) => ("one of its values is", "that value".to_string()),
                            _ => ("these values are not:", "each".to_string()),
                        };
                        no.refuse(format!(
                            "spec {:?}: {key} must be above 0, but {is} {}. Set {which} to a \
                         positive number of clock units, or to inf {what_inf}.",
                            self.name,
                            bad.join(", ")
                        ));
                    }
                };
                if let Some(hl) = coef_half_life {
                    per_coef(
                        "coef_half_life",
                        hl.spans(),
                        "to hold the coefficient fixed",
                    );
                }
                if let Some(rs) = revert_half_life {
                    per_coef(
                        "revert_half_life",
                        rs.spans(),
                        "for a coefficient that drifts with no pull toward 0",
                    );
                }
                if let Some(q) = q.as_ref().filter(|q| q.len() != k_total) {
                    no.refuse(format!(
                        "spec {:?}: q must list one value for each of the {k_total} \
                     coefficients{included}, but it lists {}. Give one value for each \
                     coefficient, {each}.",
                        self.name,
                        q.len()
                    ));
                }
                let bad: Vec<String> = q
                    .iter()
                    .flatten()
                    .filter(|v| !non_negative(v.0) || !v.0.is_finite())
                    .map(|v| num_label(v.0))
                    .collect();
                if !bad.is_empty() {
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "q",
                        "",
                        &Got::Of(bad),
                        Some("for no drift over time"),
                        None,
                    ));
                }
                if let Some(v) = obs_var.filter(|v| !positive(*v) || !v.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: obs_var must be finite and above 0, but it is {}. Set \
                     obs_var to the target's noise variance, or leave it out to estimate it \
                     from the residuals.",
                        self.name,
                        num_label(v)
                    ));
                }
                if let Some(v) = p0.filter(|v| !positive(*v) || !v.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: p0 must be finite and above 0, but it is {}. Set p0 to each \
                     slope's starting variance, as a multiple of the target's noise variance, \
                     such as the default 1.",
                        self.name,
                        num_label(v)
                    ));
                }
                if let Some(c) = coef_prior
                    && (c.len() != self.m() || c.iter().any(|v| v.len() != k_total))
                {
                    no.refuse(coef_prior_refusal(c, k_total));
                }
                self.check_kalman_obs(no);
                no.take(self.check_smoother());
            }
            ModelKind::Lasso {
                penalties,
                l1_ratio,
                select_half_life,
                solve_every,
                tol,
                ..
            } => {
                if penalties.is_empty() {
                    no.refuse(format!(
                        "spec {:?}: penalties must list at least one value, but it is empty. Set \
                     penalties to one or more values, largest first.",
                        self.name
                    ));
                }
                let bad: Vec<String> = penalties
                    .iter()
                    .filter(|l| !non_negative(**l) || !l.is_finite())
                    .map(|l| num_label(*l))
                    .collect();
                if !bad.is_empty() {
                    // A list always: `penalties` takes no single number. The
                    // order is checked only among good values, below.
                    no.refuse(at_least_zero(
                        &format!("spec {:?}", self.name),
                        "penalties",
                        "",
                        &Got::Distinct(bad.clone(), penalties.len() > bad.len()),
                        None,
                        None,
                    ));
                } else if let Some(w) = penalties.windows(2).find(|w| w[0] <= w[1]) {
                    // Strictly: a repeated penalty is two identical slots
                    // with the same field name.
                    let but = if w[0] == w[1] {
                        format!("{} is listed twice", num_label(w[0]))
                    } else {
                        format!("{} comes before {}", num_label(w[0]), num_label(w[1]))
                    };
                    no.refuse(format!(
                        "spec {:?}: penalties must run from the largest to the smallest, each \
                     once, but {but}. List each penalty once, largest first.",
                        self.name,
                    ));
                }
                if let Some(r) = l1_ratio.filter(|r| !(0.0..=1.0).contains(r)) {
                    no.refuse(format!(
                        "spec {:?}: l1_ratio must be from 0 to 1, but it is {}. Set l1_ratio to \
                     1 for the lasso, to 0 for ridge, or to a value between 0 and 1 for an \
                     elastic net.",
                        self.name,
                        num_label(r)
                    ));
                }
                if let Some(h) = select_half_life.as_ref().filter(|h| !positive(h.value())) {
                    no.refuse(format!(
                        "spec {:?}: select_half_life must be above 0, but it is {h}. Set \
                     select_half_life to a positive number of clock units, to inf to rank \
                     the penalties on every row alike, or leave it out to rank them by \
                     their errors over the model's half-life.",
                        self.name
                    ));
                }
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
                if let Some(t) = tol.filter(|t| !positive(*t) || !t.is_finite()) {
                    no.refuse(format!(
                        "spec {:?}: tol must be finite and above 0, but it is {}. Set tol to how \
                     far a coefficient may still move, as a share of the target's spread, \
                     when a solve stops.",
                        self.name,
                        num_label(t)
                    ));
                }
            }
            ModelKind::Rls {
                delta,
                coef_prior,
                constraints,
            } => {
                if let Some(r) = delta.filter(|r| !(r.is_finite() && *r >= 0.0)) {
                    no.refuse(format!(
                        "spec {:?}: delta must be finite and at least 0, but it is {}. Set delta \
                     to 0, the default, for a fit with no prior, or to a positive value: the \
                     larger it is, the longer the coefficients stay near their prior.",
                        self.name,
                        num_label(r)
                    ));
                }
                if *delta == Some(0.0) && coef_prior.is_some() {
                    no.refuse(format!(
                        "spec {:?}: coef_prior is given with delta = 0, which gives it no \
                     weight. Set delta to the rows the prior counts for, such as 1, or leave \
                     out coef_prior.",
                        self.name
                    ));
                }
                let k_total = self.k() + usize::from(self.fit_intercept);
                if let Some(c) = coef_prior
                    && (c.len() != self.m() || c.iter().any(|v| v.len() != k_total))
                {
                    no.refuse(coef_prior_refusal(c, k_total));
                }
                if let Some(con) = constraints {
                    no.take(con.validate("rls", self.k()).map_err(|e| {
                        format!("spec {:?}: {}", self.name, e.trim_start_matches("rls: "))
                    }));
                }
            }
            ModelKind::EwRidge {
                ridge,
                ridge_factor,
                standardize,
                feature_sets,
                ridge_scale,
                coef_prior,
                session_shrink,
                long_half_life,
                solve_every,
                constraints,
                evidence,
                evidence_prior,
                coef_min,
                coef_max,
                coef_sum,
                prior_from,
                prior_weight,
                prior_include_intercept,
                ..
            } => {
                for e in check_ridge_factor(
                    &self.name,
                    *ridge_factor,
                    ridge.is_some(),
                    *standardize,
                    *ridge_scale == RidgeScale::Sum,
                    *evidence,
                ) {
                    no.refuse(e);
                }
                if *evidence {
                    if constraints.is_some() {
                        no.refuse(format!(
                            "spec {:?}: evidence=True cannot be combined with linear constraints: \
                             the evidence's fixed point reads the count of well-determined \
                             parameters, gamma = sum(lambda_i / (lambda_i + alpha)), from the \
                             unconstrained Gram's spectrum, and a constraint takes directions out \
                             of the fit that the spectrum still counts. Leave constraints out, or \
                             set evidence=False.",
                            self.name
                        ));
                    }
                    if coef_min.is_some() || coef_max.is_some() || coef_sum.is_some() {
                        no.refuse(format!(
                            "spec {:?}: evidence=True cannot be combined with coef_min, coef_max \
                             or coef_sum: the evidence's fixed point reads the count of \
                             well-determined parameters from the unconstrained Gram's spectrum, \
                             and a bound or a sum takes directions out of the fit that the \
                             spectrum still counts. Leave out coef_min, coef_max and coef_sum, or \
                             set evidence=False.",
                            self.name
                        ));
                    }
                    if prior_from.is_some() || prior_weight.is_some() || !*prior_include_intercept {
                        no.refuse(format!(
                            "spec {:?}: evidence=True cannot be combined with prior_from, \
                             prior_weight or prior_include_intercept=False: the evidence chooses \
                             the precision of a prior centered on 0, and a hierarchical prior is a \
                             second prior, with its own center and weight, that the evidence's \
                             fixed point does not account for. Leave them out, or set \
                             evidence=False.",
                            self.name
                        ));
                    }
                    if ridge.is_some() {
                        no.refuse(format!(
                            "spec {:?}: evidence=True chooses the ridge automatically, so ridge \
                             cannot also be set. Leave ridge out, or set evidence=False.",
                            self.name
                        ));
                    }
                    if *ridge_scale == RidgeScale::Sum {
                        no.refuse(format!(
                            "spec {:?}: evidence=True cannot be combined with \
                             ridge_scale=\"sum\": the evidence chooses the ridge as the ratio \
                             of its two precisions, in the units of the Gram it maximizes over, \
                             and a second scale on it would put the fit at a ridge the evidence \
                             did not choose. Set ridge_scale=\"mean\", or set evidence=False.",
                            self.name
                        ));
                    }
                    if coef_prior.is_some() {
                        no.refuse(format!(
                            "spec {:?}: evidence=True shrinks toward zero, so coef_prior cannot \
                             also be set. Leave coef_prior out, or set evidence=False.",
                            self.name
                        ));
                    }
                } else if evidence_prior.is_some() {
                    no.refuse(format!(
                        "spec {:?}: evidence_prior applies only under evidence=True, but evidence \
                         is False. Leave evidence_prior out, or set evidence=True.",
                        self.name
                    ));
                }
                if let Some(ep) = evidence_prior {
                    let vals = ep.to_vec();
                    if vals.len() != 1 && vals.len() != 4 {
                        no.refuse(format!(
                            "spec {:?}: evidence_prior must be a single number or a list of 4 \
                             numbers [alpha_1, alpha_2, lambda_1, lambda_2], but it lists {}. \
                             Give 1 or 4 non-negative finite values.",
                            self.name,
                            vals.len()
                        ));
                    }
                    let bad: Vec<String> = vals
                        .iter()
                        .filter(|v| !non_negative(**v) || !v.is_finite())
                        .map(|v| num_label(*v))
                        .collect();
                    if !bad.is_empty() {
                        no.refuse(at_least_zero(
                            &format!("spec {:?}", self.name),
                            "evidence_prior",
                            "",
                            &Got::list(vals.len(), bad, true),
                            Some("for uninformative priors"),
                            None,
                        ));
                    }
                }
                if let Some(r) = ridge {
                    let rs = r.to_vec();
                    // A negative ridge makes the system indefinite and the
                    // coefficients garbage; NaN/inf make them zero. Zero is
                    // legal: plain least squares, rescued by the jitter
                    // fallback when singular.
                    let bad: Vec<String> = rs
                        .iter()
                        .filter(|r| !non_negative(**r) || !r.is_finite())
                        .map(|r| num_label(*r))
                        .collect();
                    if !bad.is_empty() {
                        no.refuse(at_least_zero(
                            &format!("spec {:?}", self.name),
                            "ridge",
                            "",
                            &Got::list(rs.len(), bad, true),
                            Some(NO_SHRINKAGE),
                            None,
                        ));
                    } else if let Some(dup) = first_duplicate(&rs) {
                        no.refuse(format!(
                            "spec {:?}: ridge must list each value once, since each names its \
                         own fields, but it lists {} more than once. Remove the repeats \
                         from ridge.",
                            self.name,
                            num_label(dup)
                        ));
                    }
                }
                no.take(check_solve_every(&self.name, solve_every.as_ref()));
                if let Some(h) = long_half_life.as_ref().filter(|h| !positive(h.value())) {
                    no.refuse(format!(
                        "spec {:?}: long_half_life must be above 0, but it is {h}. Set \
                     long_half_life to a positive number of clock units, or to inf for a \
                     long-run fit of every row.",
                        self.name
                    ));
                }
                if let Some(f) = session_shrink.filter(|f| !(0.0..=1.0).contains(f)) {
                    no.refuse(format!(
                        "spec {:?}: session_shrink must be from 0 to 1, but it is {}. Set \
                     session_shrink to the share of the long-run fit to blend in at each \
                     session change: 0 for none, 1 for all of it.",
                        self.name,
                        num_label(f)
                    ));
                }
                if session_shrink.is_some() && long_half_life.is_none() {
                    no.refuse(format!(
                        "spec {:?}: session_shrink blends in a long-run fit, but long_half_life, \
                     the half-life of that fit, is not set. Set long_half_life, or leave \
                     session_shrink out.",
                        self.name
                    ));
                }
                if session_shrink.is_some() && self.session.is_none() {
                    no.refuse(format!(
                        "spec {:?}: session_shrink blends at each session change, but session \
                     is not set. Set session to the column whose changes mark the \
                     sessions, or leave session_shrink out.",
                        self.name
                    ));
                }
                // Two prescriptions for one row. Under `session_gap = "reset"`
                // the reset wins and the blend never runs; under `group_close
                // = "session"` the stream starts over at the change, so the
                // twin is never read (review 2026-09-12, S22).
                if session_shrink.is_some() {
                    if matches!(&self.session_gap, Some(SessionGapSpec::Word(w)) if w == "reset") {
                        no.refuse(format!(
                            "spec {:?}: session_shrink and session_gap=\"reset\" cannot both be \
                         set: the reset starts the model over at each session change, so \
                         there is no fit to blend. Leave out session_shrink, or set \
                         session_gap to a number of clock units or a duration.",
                            self.name
                        ));
                    }
                    if self.closes_on_session() {
                        no.refuse(format!(
                            "spec {:?}: session_shrink and group_close=\"session\" cannot both \
                         be set: the group closes at each session change and starts over, \
                         so there is no fit to blend. Leave out session_shrink, or replace \
                         group_close=\"session\" with a session_gap in clock units or a \
                         duration.",
                            self.name
                        ));
                    }
                }
                if long_half_life.is_some() && session_shrink.is_none() {
                    no.refuse(format!(
                        "spec {:?}: long_half_life sets the half-life of the long-run fit \
                     session_shrink blends in, but session_shrink is not set. Set \
                     session_shrink, or leave long_half_life out.",
                        self.name
                    ));
                }
                let has_col_prior = matches!(coef_prior, Some(CoefPrior::Column(_)));
                match coef_prior {
                    Some(CoefPrior::Static(c)) => {
                        let k_total = self.k() + usize::from(self.fit_intercept);
                        if c.len() != self.m() || c.iter().any(|v| v.len() != k_total) {
                            no.refuse(coef_prior_refusal(c, k_total));
                        }
                    }
                    Some(CoefPrior::Column(col)) => {
                        if col.is_empty() {
                            no.refuse(format!(
                                "spec {:?}: coef_prior column name must not be empty. Pass the \
                                 name of a List(Float64) column, or pass static coefficient lists.",
                                self.name
                            ));
                        }
                        if prior_from.is_some() {
                            no.refuse(format!(
                                "spec {:?}: coef_prior as a column ({col:?}) and prior_from \
                                 cannot both be set: both supply a dynamic prior mean. Use \
                                 prior_from to shrink toward a parent spec in the same bank, or \
                                 pass a column name to coef_prior.",
                                self.name
                            ));
                        }
                        if prior_weight.is_none() {
                            no.refuse(format!(
                                "spec {:?}: coef_prior as a column ({col:?}) requires \
                                 prior_weight to set the shrinkage strength. Set prior_weight to \
                                 a finite positive number.",
                                self.name
                            ));
                        }
                    }
                    None => {}
                }
                if let Some(parent) = prior_from {
                    if parent.is_empty() {
                        no.refuse(format!(
                            "spec {:?}: prior_from must name a parent spec, not an empty string. \
                             Set prior_from to the name of another spec in the same ModelBank.",
                            self.name
                        ));
                    } else if parent == &self.name {
                        no.refuse(format!(
                            "spec {:?}: prior_from cannot name the spec itself ({parent:?}). \
                             Name a different parent spec in the same ModelBank.",
                            self.name
                        ));
                    }
                    if prior_weight.is_none() {
                        no.refuse(format!(
                            "spec {:?}: prior_from ({parent:?}) requires prior_weight to set the \
                             shrinkage strength. Set prior_weight to a finite positive number.",
                            self.name
                        ));
                    }
                }
                if let Some(pw) = prior_weight {
                    if !(pw.is_finite() && *pw > 0.0) {
                        no.refuse(format!(
                            "spec {:?}: prior_weight must be finite and above 0, but it is {}. \
                             Set prior_weight to a finite positive pseudo-observation count, or \
                             leave it out.",
                            self.name,
                            num_label(*pw)
                        ));
                    }
                    if prior_from.is_none() && !has_col_prior {
                        no.refuse(format!(
                            "spec {:?}: prior_weight applies only with prior_from or a column \
                             name in coef_prior, but neither is set. Set prior_from to a parent \
                             spec name, pass a List(Float64) column name to coef_prior, or leave \
                             prior_weight out.",
                            self.name
                        ));
                    }
                    if feature_sets.as_ref().is_some_and(|s| !s.is_empty()) {
                        no.refuse(format!(
                            "spec {:?}: prior_weight cannot be combined with feature_sets: each \
                             feature set drops a different subset of columns, so one parent \
                             coefficient vector cannot apply to every subset. Leave out \
                             feature_sets, or leave out prior_weight.",
                            self.name
                        ));
                    }
                }
                if !*prior_include_intercept {
                    if prior_weight.is_none() && prior_from.is_none() && !has_col_prior {
                        no.refuse(format!(
                            "spec {:?}: prior_include_intercept=False applies only with \
                             prior_from or a coef_prior column and prior_weight, but none is set. \
                             Leave prior_include_intercept at True, or set prior_from and \
                             prior_weight.",
                            self.name
                        ));
                    }
                    if !self.fit_intercept {
                        no.refuse(format!(
                            "spec {:?}: prior_include_intercept=False requires \
                             fit_intercept=True, because there is no intercept to exclude from \
                             the prior. Leave prior_include_intercept at True, or set \
                             fit_intercept=True.",
                            self.name
                        ));
                    }
                }
                no.take(check_feature_sets(
                    &self.name,
                    &self.features,
                    feature_sets.as_deref(),
                ));
                let equalities =
                    super::ewridge_equalities(self.k(), constraints, coef_min, coef_max, *coef_sum);
                if constraints.is_some()
                    && let Some(con) = &equalities
                {
                    if feature_sets.as_ref().is_some_and(|s| !s.is_empty()) {
                        no.refuse(format!(
                            "spec {:?}: constraints cannot be used with feature_sets: each \
                             feature set drops a different subset of columns, so one slope \
                             constraint matrix cannot apply to every set. Leave out feature_sets \
                             or constraints.",
                            self.name
                        ));
                    } else {
                        // `coef_sum` alone joins the rows as `1ᵀβ = s`, so
                        // their rank is checked with it.
                        no.take(con.validate("ewridge", self.k()).map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("ewridge: ")
                            )
                        }));
                    }
                }
                if let Some(bcon) = super::slope_constraint(self.k(), coef_min, coef_max, *coef_sum)
                {
                    if constraints.is_some()
                        && super::ewridge_bounds(self.k(), coef_min, coef_max, *coef_sum).is_some()
                    {
                        no.refuse(format!(
                            "spec {:?}: coef_min and coef_max cannot be used with constraints: \
                             a bound makes the fit a quadratic program over the bounds and \
                             coef_sum, and that solve takes no other equality rows. Leave out \
                             constraints, or leave out coef_min and coef_max (coef_sum alone \
                             joins constraints as one more row).",
                            self.name
                        ));
                    }
                    if feature_sets.as_ref().is_some_and(|s| !s.is_empty()) {
                        no.refuse(format!(
                            "spec {:?}: coef_min, coef_max and coef_sum cannot be used with \
                             feature_sets: each feature set drops a different subset of columns, \
                             so one slope bound or sum cannot apply to every set. Leave out \
                             feature_sets, or leave out coef_min, coef_max and coef_sum.",
                            self.name
                        ));
                    }
                    no.take(bcon.validate(self.k(), "ewridge").map_err(|e| {
                        format!(
                            "spec {:?}: {}",
                            self.name,
                            e.trim_start_matches("ewridge: ")
                        )
                    }));
                }
            }
            ModelKind::Bandit(b) => {
                super::bandit::validate_bandit(self, b, no);
                if b.arms.len() >= 2 && super::bandit::policy_of(b.policy.as_deref()).is_ok() {
                    let decay = self
                        .decays()
                        .ok()
                        .and_then(|d| d.first().map(|(_, d)| *d))
                        .unwrap_or(rheon_core::Decay::Halflife(1.0));
                    no.take(
                        super::bandit::bandit_cfg(self, decay, 0, 0)
                            .map(|_| ())
                            .map_err(|e| {
                                format!(
                                    "spec {:?}: {}",
                                    self.name,
                                    e.trim_start_matches("Bandit: ")
                                        .trim_start_matches("bandit: ")
                                )
                            }),
                    );
                }
            }
            ModelKind::HalfSpaceTrees(_) => {
                if self.half_life.is_some() || self.lam.is_some() {
                    no.refuse(format!(
                        "spec {:?}: {decay_key} does not apply to half_space_trees, which forgets \
                         by tumbling its reference and latest windows every window_rows learned \
                         rows (or every window_size of the clock). Leave {decay_key} out.",
                        self.name
                    ));
                }
                no.take(
                    super::anomaly::half_space_trees_cfg(self, 0, 0)
                        .map(|_| ())
                        .map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("HalfSpaceTrees: ")
                                    .trim_start_matches("half_space_trees: ")
                            )
                        }),
                );
            }
            ModelKind::RandomCutForest(_) => {
                if self.half_life.is_some() || self.lam.is_some() {
                    no.refuse(format!(
                        "spec {:?}: {decay_key} does not apply to random_cut_forest, which \
                         forgets by evicting the oldest point once a tree holds tree_size points. \
                         Leave {decay_key} out.",
                        self.name
                    ));
                }
                no.take(
                    super::anomaly::random_cut_forest_cfg(self, 0, 0)
                        .map(|_| ())
                        .map_err(|e| {
                            format!(
                                "spec {:?}: {}",
                                self.name,
                                e.trim_start_matches("RandomCutForest: ")
                                    .trim_start_matches("random_cut_forest: ")
                            )
                        }),
                );
            }
        }
    }

    /// Output-switch and coef-cadence checks shared across models.
    pub(super) fn validate_output_switches(
        &self,
        name: &str,
        decays: Option<&[(String, Decay)]>,
        no: &mut rheon_core::Refusals,
    ) {
        // `coef_every` and `max_rows_between_coefs` schedule the `coef`
        // field, which a model with no coefficients does not have (review
        // 2026-09-12, S22). `0` was the default and passed there; since task
        // 178 it is every row, and refused there as any other value is.
        for (key, given) in [
            ("coef_every", self.coef_every.is_some()),
            (
                "max_rows_between_coefs",
                self.max_rows_between_coefs.is_some(),
            ),
        ] {
            if given && !self.model.has_coef() {
                no.refuse(format!(
                    "spec {name:?}: {key} applies only to a model that reports coefficients, but \
                     {} reports none. Leave out {key}.",
                    self.model.kind_name()
                ));
            }
        }
        if let Some(e) = self
            .coef_every
            .as_ref()
            .filter(|e| !(e.value().is_finite() && non_negative(e.value())))
        {
            no.refuse(at_least_zero(
                &format!("spec {name:?}"),
                "coef_every",
                " clock units",
                &Got::One(e.to_string()),
                Some("to fill the coef field on every row"),
                None,
            ));
        }
        // A cap of no rows is no schedule: every row is `coef_every = 0`.
        if self.max_rows_between_coefs == Some(0) {
            no.refuse(format!(
                "spec {name:?}: max_rows_between_coefs must be at least 1, but it is 0. Set \
                 max_rows_between_coefs to 1 or more, or leave it out and set coef_every to 0 \
                 to fill the coef field on every row."
            ));
        }
        // Nothing residual-based applies to a model that predicts no target.
        // Refused rather than ignored: a flag that silently emits nothing
        // looks like a bug in the output, not in the spec.
        let mut health_refused = false;
        let mut ks_refused = false;
        if self.model.predicts_no_target() {
            let asked = [
                ("emit_sigma", self.emit_sigma),
                ("emit_zscore", self.emit_zscore),
                ("emit_metrics", self.emit_metrics.is_any()),
                ("resid_quantiles", self.resid_quantiles.is_some()),
                ("conformal", self.conformal.is_some()),
                ("emit_conformal_p", self.emit_conformal_p),
                ("emit_autocorr", self.emit_autocorr),
                ("emit_drift", self.emit_drift),
                ("emit_calibration", self.emit_calibration),
                ("emit_spiegelhalter", self.emit_spiegelhalter),
                ("emit_breaks", self.emit_breaks),
                ("emit_robust_se", self.emit_robust_se),
                ("emit_specification", self.emit_specification),
                ("emit_arch_lm", self.emit_arch_lm),
                ("emit_white", self.emit_white),
                ("emit_tails", self.emit_tails),
                ("emit_influence", self.emit_influence),
                ("emit_cooks_distance", self.emit_cooks_distance),
                ("emit_dfbetas", self.emit_dfbetas),
                ("emit_averaged", self.emit_averaged),
                ("emit_selected", self.emit_selected),
            ];
            let on: Vec<&str> = asked
                .iter()
                .filter(|(_, on)| *on)
                .map(|(f, _)| *f)
                .collect();
            if let Some((last, rest)) = on.split_last() {
                let listed = if rest.is_empty() {
                    (*last).to_string()
                } else {
                    format!("{} and {last}", rest.join(", "))
                };
                no.refuse(format!(
                    "spec {name:?}: {listed} {} not apply to {}, which predicts no number for a \
                     target, so has no residuals. Leave out {listed}.",
                    if rest.is_empty() { "does" } else { "do" },
                    self.model.kind_name()
                ));
            }
            // Feature health reads no residual: it watches the features
            // a fit's coefficients lean on (task 232 (14); review round
            // 6, F-8).
            if self.emit_feature_health {
                health_refused = true;
                no.refuse(format!(
                    "spec {name:?}: emit_feature_health does not apply to {}, which fits no \
                     coefficients of its features: it watches the features a fit's coefficients \
                     lean on. Leave out emit_feature_health, and use ModelBank.check() or \
                     rheon.spec.audit to watch the features themselves.",
                    self.model.kind_name()
                ));
            }
            if self.feature_ks_window_rows.is_some()
                || self.feature_ks_recent_rows.is_some()
                || self.feature_ks_window_size.is_some()
                || self.feature_ks_recent_span.is_some()
            {
                ks_refused = true;
                no.refuse(format!(
                    "spec {name:?}: feature_ks_window_rows and feature_ks_recent_rows (or \
                     feature_ks_window_size and feature_ks_recent_span) do not apply to {}, which \
                     fits no coefficients of its features: they watch the features a fit's \
                     coefficients lean on. Leave them out.",
                    self.model.kind_name()
                ));
            }
        }
        // Each target's own weight is a target's: a model that learns from
        // none, or writes no row a target's floor could withhold
        // (`marginal`), has none to report (docs/PLAN.md task 568).
        if self.emit_target_weight
            && (self.model.is_unsupervised() || matches!(self.model, ModelKind::Marginal { .. }))
        {
            let why = if self.model.is_unsupervised() {
                "which learns from no target"
            } else {
                "which writes no prediction a target's min_weight could withhold: its pairs are \
                 read from the bank's state"
            };
            no.refuse(format!(
                "spec {name:?}: emit_target_weight reports the weight each target's min_weight \
                 reads, but it does not apply to {}, {why}. Leave out emit_target_weight.",
                self.model.kind_name()
            ));
        }
        // Feature health reads the features alone: a model with none would
        // write no field, so the switch is refused rather than ignored
        // (review round 6, F6).
        if self.emit_feature_health && !health_refused && self.k() == 0 {
            health_refused = true;
            no.refuse(format!(
                "spec {name:?}: emit_feature_health watches each feature's spread and mean, but \
                 {} has no features. Leave out emit_feature_health.",
                self.model.kind_name()
            ));
        }
        // Run once the fast and the slow memory are both the whole stream,
        // and every field would be null: refused rather than written null
        // (task 232 (2); review round 6, B-4).
        if self.emit_feature_health
            && !health_refused
            && let Some(decays) = decays
        {
            let forgets = |d: Decay| match d {
                Decay::Halflife(h) => h.is_finite(),
                Decay::Lam(l) => l < 1.0,
            };
            let memory = self.feature_health_half_life.as_ref();
            if decays
                .iter()
                .any(|(_, d)| !forgets(self.diagnostic_decay_of(memory, *d, 1)))
            {
                let rows_on_a_clock = matches!(
                    self.model,
                    ModelKind::Expectile {
                        window_rows: Some(_),
                        ..
                    } | ModelKind::Krls(KrlsSpec {
                        window_rows: Some(_),
                        ..
                    }) | ModelKind::Isotonic {
                        window_rows: Some(_),
                        ..
                    } | ModelKind::KnnRegressor(crate::spec::KnnRegressorSpec {
                        window_rows: Some(_),
                        ..
                    }) | ModelKind::KnnClassifier(crate::spec::KnnClassifierSpec {
                        window_rows: Some(_),
                        ..
                    })
                ) && self.clock.is_some();
                let why = if memory.is_some() {
                    "feature_health_half_life is inf"
                } else if rows_on_a_clock {
                    "its memory is the fit's, and window_rows counts rows, which are no span \
                     of the clock column, while half_life is inf"
                } else if self.lam.is_some() {
                    "its memory is the fit's, which forgets nothing (lam is 1, with no \
                     window_size)"
                } else {
                    "its memory is the fit's, which forgets nothing (half_life is inf, with no \
                     window_size)"
                };
                no.refuse(format!(
                    "spec {name:?}: emit_feature_health compares each feature at its memory with \
                     four times that memory, but {why}, so both read the whole stream and every \
                     field would be null. Set feature_health_half_life to a finite value."
                ));
            }
        }
        self.check_feature_ks_clock(no, ks_refused);
        let rows_form =
            self.feature_ks_window_rows.is_some() || self.feature_ks_recent_rows.is_some();
        let clock_form =
            self.feature_ks_window_size.is_some() || self.feature_ks_recent_span.is_some();
        if !ks_refused && !(rows_form && clock_form) {
            match (self.feature_ks_window_rows, self.feature_ks_recent_rows) {
                (Some(_), None) => no.refuse(format!(
                    "spec {name:?}: feature_ks_window_rows requires feature_ks_recent_rows to set how many \
                     recent rows are tested against the older part of the window. Set \
                     feature_ks_recent_rows, or leave out feature_ks_window_rows."
                )),
                (None, Some(_)) => no.refuse(format!(
                    "spec {name:?}: feature_ks_recent_rows requires feature_ks_window_rows to set the total \
                     window size. Set feature_ks_window_rows, or leave out feature_ks_recent_rows."
                )),
                (Some(w), Some(r)) => {
                    if self.k() == 0 {
                        no.refuse(format!(
                            "spec {name:?}: feature_ks_window_rows and feature_ks_recent_rows watch each \
                             feature's rolling distribution, but {} has no features. Leave out \
                             feature_ks_window_rows and feature_ks_recent_rows.",
                            self.model.kind_name()
                        ));
                    } else {
                        if r == 0 {
                            no.refuse(format!(
                                "spec {name:?}: feature_ks_recent_rows must be at least 1, but it is \
                                 0. Set feature_ks_recent_rows to a positive row count below \
                                 feature_ks_window_rows."
                            ));
                        }
                        if w <= r {
                            no.refuse(format!(
                                "spec {name:?}: feature_ks_window_rows ({w}) must be greater than \
                                 feature_ks_recent_rows ({r}), leaving at least 1 reference row. \
                                 Raise feature_ks_window_rows or lower feature_ks_recent_rows."
                            ));
                        }
                        let cap = self.state_cap();
                        // Every instance holds its rings (review 584, X3-2).
                        let bytes = self.feature_ks_bytes(w);
                        if bytes > cap {
                            let instances = self.decays().map_or(1, |d| d.len()) as u64;
                            let max_w = cap
                                / (std::mem::size_of::<f64>() as u64
                                    * (self.k() as u64).max(1)
                                    * instances);
                            no.refuse(format!(
                                "spec {name:?}: feature_ks_window_rows ({w}) across {} features holds \
                                 {bytes} bytes per group, above the {cap} byte per-group cap. \
                                 Lower feature_ks_window_rows to {max_w} or below.",
                                self.k(),
                            ));
                        }
                    }
                }
                (None, None) => {}
            }
        }
        // `break_wald`'s twin fits are at the breaks' memory and at four
        // times it. Beside a model that decays nothing, that memory is the
        // fit's unless `breaks_half_life` gives one, so both fits would read
        // the whole stream and the field would be null on every row. One
        // rule for every kind (review 2026-11-29, §3): an infinite memory
        // the spec wrote keeps a null `break_wald` beside CUSUMs run once
        // (Brown, Durbin and Evans' test), as `half_life=inf` does on a kind
        // that decays; an infinite memory that is only the kind's nature is
        // refused, naming `breaks_half_life`, as the feature health is.
        // "Decays nothing" here is the fit's memory: no decay the kind takes,
        // or none written on a kind whose absent half-life is `inf`
        // (`isotonic`, `krls`, ...), and no window either.
        let no_decay_written =
            self.half_life.is_none() && self.lam.is_none() && self.decays().is_ok();
        if self.emit_breaks
            && (self.decays_nothing() || no_decay_written)
            && self.memory_window().is_none()
            && !self.model.predicts_no_target()
            && self.breaks_half_life.is_none()
        {
            no.refuse(format!(
                "spec {name:?}: emit_breaks's break_wald compares a fit of the target at its \
                 memory with one at four times that memory, but {} decays nothing here and \
                 keeps no window, so without breaks_half_life both read the whole stream and break_wald would be null on \
                 every row. Set breaks_half_life to a finite value, or to inf for the CUSUMs \
                 run once over the whole stream with break_wald null.",
                self.model.kind_name()
            ));
        }
        // Both choose across a target's slots, and one slot leaves nothing to
        // choose: `emit_averaged` there was the slot's own prediction under
        // another name, null on the first scored row (task 278).
        // A model that predicts no target has no slots to choose among: its
        // own refusal of the flag speaks.
        if let Some(decays) = decays.filter(|_| !self.model.predicts_no_target()) {
            for (flag, on) in [
                ("emit_selected", self.emit_selected),
                ("emit_averaged", self.emit_averaged),
            ] {
                if !on {
                    continue;
                }
                let n_slots = decays.len() * crate::combo_labels(self).len();
                if n_slots < 2 {
                    // Only the grids this model takes: every model takes a
                    // half_life grid (`combos`, stream.rs).
                    let grids = match self.model {
                        ModelKind::EwRidge { evidence: true, .. } => "half_life or feature_sets",
                        ModelKind::EwRidge { .. } => "half_life, ridge or feature_sets",
                        ModelKind::Huber { .. } => "half_life or feature_sets",
                        ModelKind::Lasso { .. } => "half_life or penalties",
                        _ => "half_life",
                    };
                    no.refuse(format!(
                        "spec {name:?}: {flag} chooses among each target's slots, but this spec \
                         has one slot per target. Give {grids} several values, or leave out \
                         {flag}."
                    ));
                }
            }
        }
    }
}

/// A `TDigest` refusal of a window in the spec's words, as every model
/// that takes no window words its own: "`<key>` does not apply to tdigest,
/// whose digest keeps no window: ...", then the core's reason and the
/// forms that forget.
pub(crate) fn tdigest_words(e: &str) -> String {
    let e = e.trim_start_matches("TDigest: ");
    match e.split_once(" is not allowed. ") {
        Some((key, why)) => {
            let rest = why
                .strip_prefix("The t-digest here keeps no window: ")
                .unwrap_or(why);
            format!("{key} does not apply to tdigest, whose digest keeps no window: {rest}")
        }
        None => e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rls_spec(delta: Option<f64>, coef_prior: Option<Vec<Vec<f64>>>) -> Spec {
        let mut s: Spec = serde_json::from_str(
            r#"{"name": "r", "model": {"type": "rls"}, "targets": ["y"], "features": ["x"], "half_life": 20.0}"#,
        )
        .unwrap();
        s.model = ModelKind::Rls {
            delta,
            coef_prior,
            constraints: None,
        };
        s
    }

    #[test]
    fn rls_delta_and_coef_prior_validation() {
        let prior = Some(vec![vec![0.0, 1.0]]);
        assert_eq!(rls_spec(None, None).validate(), Ok(()));
        assert_eq!(rls_spec(Some(0.0), None).validate(), Ok(()));
        assert_eq!(rls_spec(Some(1.0), prior.clone()).validate(), Ok(()));
        assert_eq!(rls_spec(None, prior.clone()).validate(), Ok(()));

        for bad in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let err = rls_spec(Some(bad), None).validate().unwrap_err();
            assert!(
                err.contains("delta must be finite and at least 0"),
                "{bad}: {err}"
            );
        }

        let err = rls_spec(Some(0.0), prior).validate().unwrap_err();
        assert!(err.contains("coef_prior is given with delta = 0"), "{err}");
    }
}
