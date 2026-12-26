//! Configuration and validation for [`Glm`].

use super::*;

/// The step cap a spec without one gets: off where the refit runs, 1 where
/// it does not (the study's cap 1 held all 50 seeds; cap 2 left one Poisson
/// seed 4.2 standard errors off).
pub fn default_glm_max_step(refit_rows: u32) -> f64 {
    if refit_rows > 0 { f64::INFINITY } else { 1.0 }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    pub family: GlmFamily,
    pub link: GlmLink,
    /// The Tweedie family's power `p`, or the negative binomial's `α` in
    /// `V(μ) = μ + α μ²`; read by no other family.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub var_power: f64,
    /// `R`, the penalty `Σ R s_i β_i²/2` on the slopes on the sum scale,
    /// `s_i` each feature's mean square (the module docs): above 0.
    pub ridge: f64,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub min_weight: f64,
    /// Each target's first learned rows fitted to convergence, once; 0 is
    /// off (or delegated to `refit_clock` / `adaptive_refit`).
    pub refit_rows: u32,
    /// The most a learned row may move its own `η`; `inf` is no cap. A state
    /// of before it was renamed holds `step_cap`.
    #[serde(with = "crate::humanfloat::f64_or_tag", alias = "step_cap")]
    pub max_step: f64,
    /// The refit over a span of the clock in place of a count of rows: each
    /// target's rows from its first learned row through the first at least
    /// this many clock units after it (seconds on a temporal clock), once
    /// they hold a row per coefficient. `refit_rows` is 0 beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit_clock: Option<f64>,
    /// The bytes a group's refit buffers may hold, a count's checked as the
    /// model is built and a span's as they fill: `None` is
    /// [`GLM_GROUP_REFIT_CAP`], at most the run's max_total_bytes (docs/PLAN.md task 538).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Adaptive doubling refit gated on leverage (`h_max ≤ 1/16`, or ≥95% of
    /// rows at `h_i ≤ 1/32` whose information alone determines at least half
    /// of `edf`; either with `n_kish ≥ 16 · edf` and no penalty's pseudo-row
    /// holding more than 1/16 of its coefficient, or the rows of the last
    /// check faded under decay to 7.5% of their weight) and bounded strictly
    /// by `max_state_bytes` (the module docs).
    #[serde(default, skip_serializing_if = "is_false")]
    pub adaptive_refit: bool,
    /// What each slope's penalty is measured in (docs/PLAN.md task 607):
    /// `None`, the form of every state written before the setting, the
    /// feature's mean square about 0, `R s_i` (free of the feature's scale,
    /// not of its level); `Some(true)` its spread about its mean beside an
    /// intercept (its mean square without one), `ewridge`'s
    /// `standardize=True`, free of both; `Some(false)` the raw units, `R` on
    /// every slope, `ewridge`'s `standardize=False`. Absent when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standardize: Option<bool>,
    /// The solve cadence in clock units, as `expectile`'s (the `cadence`
    /// module): `None`, or at most 0, steps the fit on every row; above 0
    /// the coefficients are held between solves, which come once that much
    /// clock has passed since the last, `inf` never on the clock. Refused
    /// under the inverse and power links. Absent when not given.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub solve_every: Option<f64>,
    /// The most rows with weight between two solves under a cadence, at
    /// least 1; `None` is no cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_between_solves: Option<u32>,
    /// The one-sided confidence of the upper bound the gate reads the
    /// Gamma's and the Tweedie's dispersion at (the module docs, *The
    /// gate*), strictly between 0 and 1; [`DEFAULT_GLM_DISPERSION_CONFIDENCE`]
    /// by default, absent from the file at it, so a configuration or a
    /// state written before the setting reads the same.
    #[serde(
        default = "default_glm_dispersion_confidence",
        skip_serializing_if = "is_default_glm_dispersion_confidence"
    )]
    pub dispersion_confidence: f64,
    /// The gate's limit on the standard error of the linear predictor at a
    /// row, on `η`'s own scale (the module docs, *The gate*): above 0,
    /// `inf` no limit; [`DEFAULT_GLM_MAX_SE`] by default, absent from the
    /// file at it.
    #[serde(
        default = "default_glm_max_se",
        skip_serializing_if = "is_default_glm_max_se",
        with = "crate::humanfloat::f64_or_tag"
    )]
    pub max_se: f64,
    /// What a row past `max_se` is judged by, under the binomial family's
    /// logit link (the `risk` module): nothing, or the expected error of its
    /// probability. Absent at the default.
    #[serde(default, skip_serializing_if = "GlmSeGate::is_default")]
    pub se_gate: GlmSeGate,
    /// Emit each target's `se_eta`, the standard error of the linear
    /// predictor the gate reads ([`crate::Extra::Glm`]). Absent when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_se_eta: bool,
    /// Each row carries an offset after its features, added to the linear
    /// predictor: `η = x̃'β + o` (the module docs, *The offset*). Absent
    /// when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub offset: bool,
    /// Each row carries an exposure after its features (and after its
    /// offset where there is one), above 0, whose log is added to the
    /// linear predictor: `η = x̃'β + ln u`. Absent when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub exposure: bool,
}

fn default_glm_max_se() -> f64 {
    DEFAULT_GLM_MAX_SE
}

fn is_default_glm_max_se(c: &f64) -> bool {
    c.to_bits() == DEFAULT_GLM_MAX_SE.to_bits()
}

/// The default of [`GlmCfg::dispersion_confidence`]: the level's own 95%.
pub const DEFAULT_GLM_DISPERSION_CONFIDENCE: f64 = 0.95;

fn default_glm_dispersion_confidence() -> f64 {
    DEFAULT_GLM_DISPERSION_CONFIDENCE
}

fn is_default_glm_dispersion_confidence(c: &f64) -> bool {
    c.to_bits() == DEFAULT_GLM_DISPERSION_CONFIDENCE.to_bits()
}

impl GlmCfg {
    /// Whether the fit is solved on a cadence ([`Self::solve_every`] above
    /// 0) rather than stepped on every row.
    pub fn scheduled(&self) -> bool {
        self.solve_every.is_some_and(|e| e > 0.0)
    }

    /// Whether each target keeps its features' means: the spread about
    /// them is the penalty's scale ([`Self::standardize`] true, beside an
    /// intercept).
    pub fn keeps_means(&self) -> bool {
        self.standardize == Some(true) && self.fit_intercept
    }

    /// Whether the penalty is free of each feature's level beside an
    /// intercept (`standardize` `True` or `False`): the fit re-solved at a
    /// moved penalty leaves the intercept unheld while `G₀₀` keeps normal
    /// precision, since a hold of the intercept as it stands is a pull on
    /// the slopes once a feature sits far from 0. Under `False` the penalty
    /// moves only with the rows' mean weight: at weights of 0 and 1 never.
    pub fn penalty_free_of_level(&self) -> bool {
        self.standardize.is_some() && self.fit_intercept
    }

    /// Whether the gate reads the error of the linear predictor: under
    /// `standardize = true` beside an intercept, with the log, logit, probit
    /// or cloglog link.
    pub fn uses_gate(&self) -> bool {
        self.keeps_means() && self.link.defined_at_zero()
    }

    /// Whether each target keeps its decayed count of events, whose
    /// information the gate holds the intercept's to: under the gate, for the
    /// links whose information in the intercept is the counts' own, `Σ w μ`
    /// of the Poisson's log and `Σ w μ(1 − μ)` of the binomial's logit. The
    /// probit's and the complementary log-log's is larger than that
    /// (the probit's `φ(η)² / (μ(1 − μ))` a row is 2.5 times it at a mean of a
    /// half), so held to it their standard error would read too large.
    pub fn counts_events(&self) -> bool {
        self.uses_gate()
            && matches!(
                (self.family, self.link),
                (GlmFamily::Poisson, GlmLink::Log) | (GlmFamily::Binomial, GlmLink::Logit)
            )
    }

    /// Whether each target keeps the sums the probability's gate pulls its
    /// log-odds toward their mean by (the `risk` module): with no limit on
    /// the standard error there is no row past it to judge.
    pub fn keeps_risk(&self) -> bool {
        self.se_gate == GlmSeGate::Probability && self.max_se.is_finite()
    }

    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// Whether each row carries an offset, an exposure or both after its
    /// features (the module docs, *The offset*).
    #[inline]
    pub fn has_offset(&self) -> bool {
        self.offset || self.exposure
    }

    /// The values a row carries after its features: its offset, then its
    /// exposure, each where the spec has one.
    #[inline]
    pub fn row_extras(&self) -> usize {
        usize::from(self.offset) + usize::from(self.exposure)
    }

    /// The numbers a refit buffer keeps a row: its features, its target, its
    /// weight decayed to now, and the values it carries after its features
    /// as it carried them ([`Self::row_extras`]), so the buffer holds what
    /// the row held and no logarithm.
    #[inline]
    pub fn buffer_width(&self) -> usize {
        self.n_features + 2 + self.row_extras()
    }

    /// The offset `o` that the values after a row's features give (its
    /// offset, plus the log of its exposure), added to its linear predictor:
    /// 0 with neither. Not finite where an exposure is not above 0 or a
    /// value is missing.
    #[inline]
    pub fn offset_of(&self, extras: &[f64]) -> f64 {
        let mut o = 0.0;
        let mut i = 0;
        if self.offset {
            o += extras.first().copied().unwrap_or(f64::NAN);
            i = 1;
        }
        if self.exposure {
            o += extras.get(i).copied().unwrap_or(f64::NAN).ln();
        }
        o
    }

    /// A row as the model is handed it split into its features and its
    /// offset ([`Self::offset_of`]; 0 where the spec has none).
    #[inline]
    pub fn split_row<'a>(&self, x: &'a [f64]) -> (&'a [f64], f64) {
        if self.has_offset() {
            let (f, e) = x.split_at(self.n_features.min(x.len()));
            (f, self.offset_of(e))
        } else {
            (x, 0.0)
        }
    }

    /// The linear predictor of a refit buffer's row at `b`: `x̃'b`, plus
    /// the row's offset where it carries one.
    #[inline]
    pub(super) fn eta_buffered(&self, b: &[f64], row: &[f64]) -> f64 {
        let nf = self.n_features;
        let eta = dot_aug(b, &row[..nf], self.fit_intercept);
        if self.has_offset() {
            eta + self.offset_of(&row[nf + 2..])
        } else {
            eta
        }
    }

    /// Whether the first rows are refit, after a count, a span, or adaptively.
    pub fn refits(&self) -> bool {
        self.refit_rows > 0 || self.refit_clock.is_some() || self.adaptive_refit
    }

    /// Maximum rows per target an adaptive refit may buffer within [`Self::cap`].
    pub fn adaptive_cap_rows(&self) -> u32 {
        adaptive_glm_refit_cap_rows(
            self.n_features + self.row_extras(),
            self.n_targets,
            self.cap(),
        )
    }

    /// The bytes a group's refit buffers may hold: `max_state_bytes`, or
    /// [`GLM_GROUP_REFIT_CAP`], 256 KB.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(GLM_GROUP_REFIT_CAP as u64)
    }

    /// The most bytes one group's refit buffers hold: `refit_rows` rows of
    /// `n_features + 2` numbers for each target.
    pub fn refit_bytes(&self) -> usize {
        8usize
            .saturating_mul(self.n_targets)
            .saturating_mul(self.refit_rows as usize)
            .saturating_mul(self.buffer_width())
    }

    /// Whether one group's refit buffers fit [`GLM_GROUP_REFIT_CAP`]: the
    /// refusal names the bytes and the most `refit_rows` that fits.
    pub fn check_refit_cap(&self) -> Result<(), String> {
        let cap = usize::try_from(self.cap()).unwrap_or(usize::MAX);
        if self.refit_bytes() <= cap {
            return Ok(());
        }
        let fits = cap / (8 * self.n_targets.max(1) * self.buffer_width());
        Err(format!(
            "glm: refit_rows = {} holds {} rows of {} numbers for each of {}, {} bytes \
                 a group, past the cap of {cap} bytes a group's refit may hold \
                 (max_state_bytes). Set refit_rows to at most {fits}, to 0 for the step cap \
                 alone, or raise max_state_bytes.",
            self.refit_rows,
            self.refit_rows,
            self.buffer_width(),
            crate::model::count(self.n_targets, "target"),
            self.refit_bytes(),
        ))
    }

    pub fn family(&self) -> Family {
        Family {
            family: self.family,
            link: self.link,
            power: self.var_power,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("glm: {e}")));
        no.take(crate::model::check_dims(
            "glm",
            self.n_features,
            self.n_targets,
        ));
        no.take(self.family().check("glm"));
        no.take(crate::model::check_min_weight("glm", self.min_weight));
        if !(self.ridge > 0.0 && self.ridge.is_finite()) {
            no.refuse(format!(
                "glm: ridge must be above 0 and finite, but it is {}. Set ridge to a positive \
                 number, such as the default 1: it keeps every solve defined before the \
                 coefficients are determined.",
                self.ridge
            ));
        }
        let c = self.dispersion_confidence;
        if !(c > 0.0 && c < 1.0) {
            no.refuse(format!(
                "glm: dispersion_confidence must be strictly between 0 and 1, but it is {c}. \
                 Set it to the confidence of the upper bound on the dispersion that decides \
                 which predictions are withheld, such as the default 0.95."
            ));
        }
        if self.max_se.is_nan() || self.max_se <= 0.0 {
            no.refuse(format!(
                "glm: max_se must be above 0, but it is {}. Set it to the largest standard \
                 error, on the link's scale, at which a prediction is served, such as the \
                 default 1, or to inf for no limit.",
                self.max_se
            ));
        }
        if self.emit_se_eta && !self.uses_gate() {
            no.refuse(
                "glm: emit_se_eta emits the standard error that decides which predictions are \
                 withheld, which is read only under standardize=True beside an intercept with \
                 the log, logit, probit or cloglog link. Set those, or leave emit_se_eta out.",
            );
        }
        if self.se_gate == GlmSeGate::Probability {
            if (self.family, self.link) != (GlmFamily::Binomial, GlmLink::Logit) {
                no.refuse(format!(
                    "glm: se_gate=\"probability\" judges a row by the expected error of its \
                     probability, which is worked out for the binomial family with the logit \
                     link alone, but family is \"{}\" and link is \"{}\". Use family=\"binomial\" \
                     with link=\"logit\", or leave se_gate out.",
                    self.family.name(),
                    self.link.name(),
                ));
            } else if !self.uses_gate() {
                no.refuse(
                    "glm: se_gate=\"probability\" changes which predictions max_se withholds, and \
                     none is withheld by it unless standardize=True beside an intercept. Set \
                     those, or leave se_gate out.",
                );
            }
        }
        if self.max_step.is_nan() || self.max_step <= 0.0 {
            no.refuse(format!(
                "glm: max_step must be above 0, but it is {}. Set it to how far one row may \
                 move its own η, such as 1, or to inf for no cap.",
                self.max_step
            ));
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "glm",
            self.max_state_bytes,
        ));
        no.take(self.check_refit_cap());
        if let Some(d) = self.refit_clock {
            if !(d.is_finite() && d > 0.0) {
                no.refuse(format!(
                    "glm: refit_span must be a finite number of clock units above 0, but it is \
                     {d}. Give the span of clock whose rows the refit fits, or leave it out \
                     for refit_rows."
                ));
            }
            if self.refit_rows > 0 {
                no.refuse(format!(
                    "glm: refit_span and refit_rows = {} are two refits of the first rows, \
                     and a target is refit once. Leave one of them out.",
                    self.refit_rows
                ));
            }
        }
        if self.adaptive_refit {
            if self.refit_rows > 0 || self.refit_clock.is_some() {
                no.refuse(
                    "glm: adaptive_refit cannot be combined with explicit refit_rows or \
                     refit_span. Leave one mode out.",
                );
            }
            let min_rows = self.k_total().max(1) as u32;
            let cap_rows = self.adaptive_cap_rows();
            if self.n_targets > 0 && cap_rows < min_rows {
                no.refuse(format!(
                    "glm: adaptive_refit needs room for at least {min_rows} rows per target, \
                     but {} holds only {cap_rows}. Raise max_state_bytes, \
                     or set refit_rows = 0 for the step cap alone.",
                    crate::cap_words::cap_paren(self.cap())
                ));
            }
        }
        if !self.link.defined_at_zero() && (!self.refits() || !self.fit_intercept) {
            let domain = if self.family == GlmFamily::Binomial && self.link == GlmLink::Identity {
                "0 < η < 1"
            } else {
                "η is above 0"
            };
            no.refuse(format!(
                "glm: the {} link needs a refit of the first rows and fit_intercept, but \
                 {}. Its mean is valid only where {domain}, so the recursion's \
                 own start, every coefficient 0, gives none; the refit starts from the \
                 intercept at the link of the targets' mean. Leave refit_rows out for the \
                 default refit (or give it, or refit_span), keep the intercept, or use the \
                 {} link.",
                self.link.name(),
                if !self.refits() {
                    "no refit runs (refit_rows is 0 and refit_span is not set, or \
                     max_state_bytes holds too few rows for the default refit)"
                } else {
                    "fit_intercept is off"
                },
                self.family.default_link().name(),
            ));
        }
        if let Some(e) = self.solve_every {
            no.take(crate::model::check_solve_every("glm", e));
        }
        if self.max_rows_between_solves == Some(0) {
            no.refuse(
                "glm: max_rows_between_solves must be at least 1, but it is 0. Set it to the most \
                 rows between two solves, 1 for every row, or leave it out for no cap.",
            );
        }
        if self.scheduled() && !self.link.defined_at_zero() {
            no.refuse(format!(
                "glm: solve_every holds the coefficients between solves, but the {} link \
                 steps each row exactly to keep the fit where it gives a mean, and \
                 a fit held past that edge gives none for a whole period. Leave solve_every \
                 out, or use the {} link.",
                self.link.name(),
                self.family.default_link().name(),
            ));
        }
        no.finish()
    }
}

#[cfg(test)]
mod settings_tests;
