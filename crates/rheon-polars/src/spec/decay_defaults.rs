//! The decays a spec names and the `min_weight` it defaults to: methods
//! of [`Spec`] kept apart from `spec.rs` to hold that file under the
//! repository's source-size cap.

use super::*;

impl Spec {
    /// Decay values, one per half-life grid entry (one model instance each).
    pub fn decays(&self) -> Result<Vec<(String, Decay)>, String> {
        // A wrapper's members are its base's model under the spec's decay,
        // and the wrapper's own sums decay by the same factor.
        // A base that does not resolve is refused in its own words; a second
        // refusal here, of a decay it would have read, says nothing more.
        if let Some(base) = self.base_spec() {
            return match base {
                Ok(base) => base.decays(),
                Err(_) => Ok(vec![(String::new(), Decay::Halflife(f64::INFINITY))]),
            };
        }
        // A model that takes no decay has one undecayed instance whatever
        // `half_life` or `lam` hold: its own check refuses either given, and
        // a second refusal here, of their values, would ask the reader to
        // fix a setting the first tells them to leave out.
        if self.decays_nothing() {
            return Ok(vec![(String::new(), Decay::Halflife(f64::INFINITY))]);
        }
        match (&self.half_life, self.lam) {
            (Some(_), Some(_)) => Err(format!(
                "spec {:?}: half_life and lam cannot both be set: each sets the decay. Leave \
                 out half_life, or lam.",
                self.name
            )),
            (None, None) => match &self.model {
                // An e-process does not forget: its validity is the product
                // of every bet made, so there is nothing a decay could apply
                // to. One undecayed instance, and `half_life`/`lam` refused
                // below rather than ignored.
                // A realised covariance is a sum over a block, not a
                // decayed mean: the block boundary is `group_close`'s, and
                // `half_life`/`lam` are refused below rather than ignored.
                // Its spot reading forgets by the kernel, whose half-life
                // is `ln 2` bandwidths; the model refuses a bandwidth that
                // is no length.
                ModelKind::Rcov {
                    spot_bandwidth: Some(h),
                    ..
                } if h.value() > 0.0 => Ok(vec![(
                    String::new(),
                    Decay::Halflife(h.value() * std::f64::consts::LN_2),
                )]),
                ModelKind::SeqTest { .. }
                | ModelKind::Rcov { .. }
                | ModelKind::CorrChange { .. }
                | ModelKind::Bocpd { .. }
                | ModelKind::Audit { .. } => {
                    Ok(vec![(String::new(), Decay::Halflife(f64::INFINITY))])
                }
                // A sketch with no half-life never forgets, or forgets by
                // its window: no decay is the plain form. So is an isotonic
                // fit, scikit-learn's on every row learned, and a SARIMA
                // estimate, statsmodels' on every row. So is a `garch`, whose
                // recursive QML weighs every row learned alike without one,
                // and a nearest-neighbor estimate, scikit-learn's on the
                // window's rows, which its window bounds.
                ModelKind::DdSketch { .. }
                | ModelKind::TDigest { .. }
                | ModelKind::Sarima { .. }
                | ModelKind::DynamicFactor(_)
                | ModelKind::Garch { .. }
                | ModelKind::Isotonic { .. }
                | ModelKind::Krls(_)
                | ModelKind::KnnRegressor(_)
                | ModelKind::KnnClassifier(_)
                | ModelKind::Dependence(_) => {
                    Ok(vec![(String::new(), Decay::Halflife(f64::INFINITY))])
                }
                // A window with no half-life is the common case of a flat
                // window, so it is named: `half_life` "inf" weighs each row
                // in the window alike.
                _ if self.model.keeps_window_ring() => Err(format!(
                    "spec {:?}: a hard window (window_size) needs half_life, but half_life is not \
                     set. Set half_life to \"inf\" (in Python, float(\"inf\")) to weigh every \
                     row in the hard window alike, or to a finite value to decay the older rows \
                     within it.",
                    self.name
                )),
                _ => Err(format!(
                    "spec {:?}: this model needs a half_life, and none is given. Set half_life \
                     to a value in clock units, or to \"inf\" (in Python, float(\"inf\")) for \
                     no decay.",
                    self.name
                )),
            },
            (None, Some(l)) => {
                if !(0.0 < l && l <= 1.0) {
                    return Err(format!(
                        "spec {:?}: lam must be above 0 and at most 1, but it is {l}. Set lam to \
                         a value above 0 and below 1, or to 1 for no decay.",
                        self.name
                    ));
                }
                Ok(vec![(String::new(), Decay::Lam(l))])
            }
            (Some(h), None) => {
                let hs = h.to_vec();
                // An empty grid built no model instance at all, and the
                // output struct had no field (task 160, PB3).
                if hs.is_empty() {
                    return Err(format!(
                        "spec {:?}: half_life must list at least one half-life, but it is empty. \
                         Set half_life to one value, or to a list of them for a grid.",
                        self.name
                    ));
                }
                // `!(h > 0)` rather than `h <= 0` so NaN is refused too: it
                // decays every accumulator to NaN and nothing washes it out.
                let bad: Vec<String> = h
                    .spans()
                    .iter()
                    .filter(|s| !positive(s.value()))
                    .map(Span::label)
                    .collect();
                if !bad.is_empty() {
                    let (is, set) = match (hs.len(), bad.as_slice()) {
                        (1, [one]) => (format!("it is {one}"), "half_life"),
                        (_, [one]) => (format!("one of its values is {one}"), "that value"),
                        (_, [rest @ .., last]) => (
                            format!("its values {} and {last} are not", rest.join(", ")),
                            "each",
                        ),
                        (_, []) => unreachable!("bad is not empty"),
                    };
                    return Err(format!(
                        "spec {:?}: half_life must be above 0, but {is}. Set {set} to a positive \
                         number of clock units, or to \"inf\" (in Python, float(\"inf\")) for \
                         no decay.",
                        self.name
                    ));
                }
                if let Some(dup) = first_duplicate(&hs) {
                    // "5m" and "300s" are one half-life written two ways:
                    // each spelling is named, so the reader finds both.
                    let mut labels: Vec<String> = Vec::new();
                    for s in h.spans().iter().filter(|s| s.value() == dup) {
                        let l = s.label();
                        if !labels.contains(&l) {
                            labels.push(l);
                        }
                    }
                    let lists = match labels.as_slice() {
                        [one] => format!("lists {one} more than once"),
                        [rest @ .., last] => format!(
                            "lists {} and {last}, which are the same half-life",
                            rest.join(", ")
                        ),
                        [] => format!("lists {} more than once", num_label(dup)),
                    };
                    return Err(format!(
                        "spec {:?}: half_life {lists}, and each half-life is one instance (the \
                         part of the model that fits that half-life), so its copies would be one \
                         instance. List each half-life once.",
                        self.name
                    ));
                }
                if hs.len() == 1 {
                    Ok(vec![(String::new(), Decay::Halflife(hs[0]))])
                } else {
                    // A grid names each instance by its half-life as written:
                    // `@h600` for a number, `@h10m` for a duration.
                    Ok(h.spans()
                        .iter()
                        .map(|s| (format!("@h{}", s.label()), Decay::Halflife(s.value())))
                        .collect())
                }
            }
        }
    }

    pub(super) fn default_min_periods(&self) -> f64 {
        // A wrapper holds its base's floor; its members hold none.
        if let Some(Ok(mut base)) = self.base_spec() {
            base.min_weight = None;
            return base.default_min_periods();
        }
        match self.model {
            // An e-value is valid from the first row (it is 1 before it).
            ModelKind::SeqTest { .. } => 0.0,
            // A pair's statistics are over two columns whatever the feature
            // count: two rows give a correlation of ±1, three the first one
            // with any content.
            ModelKind::Marginal { .. } => 3.0,
            // The standardiser needs a variance per feature before the row
            // can be standardised at all; three rows is where it has one.
            ModelKind::Deco { .. } => 3.0,
            // Nothing is gated: a block is one estimate, and a spot reading
            // is withheld by its own variance (`rcov/spot.rs`).
            ModelKind::Rcov { .. } => 0.0,
            // The states are seeded from `warm_rows`, which is the real
            // gate; `min_weight` on top of it would be a second one.
            ModelKind::Hmm { .. } => 0.0,
            // The span or the windows are the gate.
            ModelKind::CorrChange { .. } => 0.0,
            // On row one the run-length posterior has no run older than
            // one, so `P(r <= 1)` is 1 whatever the row: one row of
            // warm-up, and the prior is the gate after it.
            ModelKind::Bocpd { .. } => 1.0,
            // Nothing is gated: `audit` reports nothing per row.
            ModelKind::Audit { .. } => 0.0,
            // The fit is read where its system is definite and well posed
            // and its events are as many as its parameters (the noise
            // gate): no row count says when the events have told its terms
            // apart.
            ModelKind::Hawkes { .. } => 0.0,
            // The start is the gate: nothing is reported before it is fitted.
            ModelKind::Garch { .. } | ModelKind::Dcc { .. } => 0.0,
            // The model withholds a target with no weight or a variance of
            // 0 itself; a `min_weight` given is its floor and the bank's.
            ModelKind::DistFit { .. } => 0.0,
            // Each estimator is defined from its first returns (a sum of
            // none is 0, and a test or a statistic whose sums are 0 is
            // `NaN`): no count of weight is the gate.
            ModelKind::Realized { .. } => 0.0,
            // The components' own gate is the eigengap against the sampling
            // error at Kish's effective rows: no count of rows says when the
            // data has told a component apart from its neighbours.
            ModelKind::Pca { .. } => 0.0,
            // As realized: each term is defined from its first returns.
            ModelKind::PowerVariation { .. } => 0.0,
            // Each level is withheld until its rows identify it, the
            // model's own rule: no count of rows is the gate.
            ModelKind::TDigest { .. } | ModelKind::DdSketch { .. } => 0.0,
            // The fit is identified at a feature once rows lie at or on
            // both sides of it, the model's own rule (`out_of_bounds`): no
            // count of rows is the gate.
            ModelKind::Isotonic { .. }
            | ModelKind::Krls(_)
            // A target with fewer present rows in the window than
            // n_neighbors is withheld, the model's own rule.
            | ModelKind::KnnRegressor(_)
            | ModelKind::KnnClassifier(_)
            | ModelKind::HoeffdingTreeClassifier(_)
            | ModelKind::HoeffdingTreeRegressor(_)
            | ModelKind::AmfClassifier(_)
            | ModelKind::AmfRegressor(_)
            | ModelKind::HatClassifier(_)
            | ModelKind::HatRegressor(_)
            | ModelKind::ArfClassifier(_)
            | ModelKind::ArfRegressor(_)
            | ModelKind::SgtClassifier(_)
            | ModelKind::SgtRegressor(_)
            | ModelKind::AmRules(_) => 0.0,
            // Each term is withheld by its own condition -- no weight, no
            // lagged pair, no spread to standardize by, an unbiased form's
            // denominator that keeps no digit -- not by a count of rows.
            ModelKind::EwmMoments { .. } => 0.0,
            // The fit's definiteness and the noise gate are the gates
            // (`rheon_core::Ar`): a target predicts once its lags and
            // features span every direction and its estimation variance is
            // no larger than the noise, which no count of rows says.
            ModelKind::Ar { .. } | ModelKind::VectorAr(_) => 0.0,
            // A power is defined from the first row; nothing to wait for.
            ModelKind::Spectral(_) => 0.0,
            ModelKind::Dependence(_) => 0.0,
            // Bandits act from the first row under their ridge prior; HST waits
            // for its first tumbling window and RCF for its shingle buffer.
            ModelKind::Bandit(_) | ModelKind::HalfSpaceTrees(_) | ModelKind::RandomCutForest(_) => {
                0.0
            }
            // The start is the gate: nothing is reported before its fit is
            // accepted, which waits on Kish's count and the standard errors.
            ModelKind::Sarima { .. } => 0.0,
            // The start is the gate: nothing is reported before its fit has
            // converged and passed its test against independent series.
            ModelKind::DynamicFactor(_) => 0.0,
            // The start and the noise gate: nothing is reported before its
            // rows identify the likelihood and its Newton passes converge,
            // nor while `max_error_inflation` reads the fit's estimation
            // error above the noise, which reads the rows in hand where a
            // count of weight cannot.
            ModelKind::Tobit(_) => 0.0,
            // The start is the gate: it waits until its buffer identifies,
            // separates and settles its components, which no row count says.
            ModelKind::Gmm(_) => 0.0,
            // The start is the gate: nothing is reported until the rows it
            // holds determine the fit, by its leverages, each class's level
            // and the replay, which no row count says.
            ModelKind::Multinomial(_) => 0.0,
            // The start is the gate: nothing is reported until the rows it
            // holds determine the fit, by its leverages, each threshold's
            // standard error and the replay, which no row count says.
            ModelKind::Ordinal(_) => 0.0,
            // The noise gate is this model's readiness gate
            // (docs/WARMUP-AND-CONVERGENCE.md §2.1): `max_error_inflation`
            // tracks the model where a count of weight cannot, and the
            // `k + 1` rows its first solve needs are the model's own floor
            // (`build_one`), not a setting. An explicit value still floors.
            // A bounded or fixed-sum fit reads the unbounded fit's gate on the
            // same moments, which bounds its own (review 584, M10-7): a count
            // of `k + 1` rows, at which an unpenalized fit interpolates its
            // rows, said nothing of when it was usable.
            ModelKind::EwRidge { .. } => 0.0,
            // Fixed centers are ready from the first row.
            ModelKind::KMeans {
                centers: Some(_), ..
            } => 0.0,
            // No intercept to count: `fit_intercept` has nothing to act on in
            // these, and counted, it moved the first reported row (review
            // 2026-09-12, S22). `k + 1` is what the builders' default gave.
            ModelKind::EwCov { .. }
            | ModelKind::KMeans { centers: None, .. }
            | ModelKind::Micro { .. }
            | ModelKind::EwClass { .. }
            | ModelKind::Holt { .. } => (self.k() + 1) as f64,
            // `kalman`'s floor reads the noise estimate's memory (`half_life`),
            // not the coefficients' (`coef_half_life`), so it says nothing of
            // the fit: at 20 features and a `half_life` of 5 rows it could
            // never be met, while the filter's error was half the noise. Its
            // start gate is the floor. `rls` has one memory, and keeps the
            // floor beside its gate: a start gate stays open once passed, so
            // after a long gap, which leaves the fit a quarter row a
            // coefficient, the floor alone holds the rows back.
            ModelKind::Kalman { .. }
                if self.start_gate() && self.max_error_inflation_or_default().is_finite() =>
            {
                0.0
            }
            _ => (self.k() + usize::from(self.fit_intercept)) as f64,
        }
    }
}
