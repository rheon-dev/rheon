//! Whether a row at a clock would be withheld by a gate that reads no
//! feature ([`Stream::ready_at`]): a read of the group at a clock, with no
//! row to read.

use super::*;

/// Whether the reason a row's predictions were withheld, as
/// [`WITHHELD_REASONS`] numbers it, is one that reads the row's own feature
/// values, which a read with no row cannot judge (but for a noise gate whose
/// ratio is infinite, [`Stream::inflation_unsolved`]). `bound` says the noise
/// gate reads a statistic of the state alone ([`Spec::gate_reads_fit`]): the
/// bound, or `rls`'s in-sample form.
fn reads_the_row(code: u8, bound: bool) -> bool {
    match code {
        // The noise gate withholds a row whose error inflation reaches the
        // ceiling: under the bound statistic that reads the weight and the
        // degrees of freedom behind the fit, as `rls`'s in-sample form does;
        // the others' in-sample form, and `kalman`'s per-row one, read the
        // row's own leverage.
        REASON_INFLATION => !bound,
        // `feature_negative`, `outside_link_range` and
        // `feature_not_a_category` are the models' reasons that name the
        // row's features.
        c if c == code_of(rheon_core::Reason::FeatureNegative)
            || c == code_of(rheon_core::Reason::OutsideLinkRange)
            || c == code_of(rheon_core::Reason::FeatureNotACategory) =>
        {
            true
        }
        _ => false,
    }
}

impl Stream {
    /// Whether a row of this group at clock `at` -- the group's own last
    /// clock where `at` is `None` -- would reach the model with every
    /// readiness gate that reads no feature open: `min_settled_frac`,
    /// `min_weight` and the models' own waits (a warm-up, a start that has
    /// not converged, a fit not yet identified). It is read by scoring such
    /// a row against the state as it stands, as `predict` scores one, with
    /// every feature 0 and no target, so a gate that reads the row's
    /// features -- the noise gate under the in-sample form and `kalman`'s
    /// per-row one, a GARCH-X input below 0, a link's range -- is not
    /// judged: a row it alone would withhold is ready here.
    ///
    /// The weight a gate reads is the one the model holds: not decayed to
    /// `at` (hard rule 8: the row's own decay comes after its read), and cut
    /// at `at` where the fit is a window of clock units, which the row's
    /// stamp decides. Nothing in the stream moves.
    pub(crate) fn ready_at(
        &self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        at: Option<ClockValue>,
    ) -> bool {
        let zeros = vec![0.0; 1];
        let columns: Vec<&[f64]> = (0..spec.k()).map(|_| zeros.as_slice()).collect();
        let features = FeatureRows::from_columns(&columns, 1, None, false);
        // A scoring call may leave a target out: a null one.
        let targets: Vec<Vec<f64>> = if spec.model.compares().is_some() {
            Vec::new()
        } else {
            spec.targets.defs().iter().map(|_| vec![f64::NAN]).collect()
        };
        let clock = at.map(|c| match c {
            ClockValue::F64(x) => ClockCol::F64(vec![x]),
            ClockValue::I64(v) => ClockCol::I64(vec![v]),
            ClockValue::Ns(n) => ClockCol::Ns(vec![n]),
        });
        let mut out = ChunkOut::new(spec, self.n_models(), self.n_slots(), 1);
        self.predict_chunk(
            spec,
            cfg,
            &features,
            &targets,
            clock.as_ref(),
            None,
            &[0],
            0,
            &mut out,
        );
        // The probe has no parent beside it, so the gate read a fit that
        // 2.2.0 solved within bounds under one as unsolved: a row with its
        // parent's prior is served until the next solve.
        let unjudged = spec.model.prior_from().is_some() && self.inflation_unjudged(spec);
        let bound = spec.gate_reads_fit(self.persisted.bound_warmup);
        out.reason.iter().all(|&code| {
            code == 0
                || (unjudged && code == REASON_INFLATION)
                || (reads_the_row(code, bound)
                    && !(code == REASON_INFLATION && self.inflation_unsolved(spec)))
        })
    }

    /// Whether every slot the noise gate would withhold is one it serves
    /// until its next solve ([`rheon_core::EwRidge::unjudged_slots`]). None
    /// is below the model's own weight floor, which gives no reason.
    fn inflation_unjudged(&self, spec: &Spec) -> bool {
        let xs = vec![0.0; spec.k()];
        let limit = spec.max_error_inflation_or_default();
        let mut infl = Vec::new();
        self.models.iter().all(|(_, m)| {
            let unjudged = m.unjudged_slots();
            let floored = matches!(m, AnyModel::EwRidge(m) if m.below_in_sample_floor());
            !unjudged.is_empty()
                && !floored
                && m.error_inflation_gate_with_prior_into(&xs, (0.0, 1.0), None, &mut infl, limit)
                && (0..infl.len()).all(|s| infl[s] < limit || unjudged.contains(&s))
        })
    }

    /// Whether the noise gate's ratio is infinite at the probe row: a fit
    /// with nothing to read (nothing learned, or no solve), whose rows the
    /// gate withholds whatever their features. The ratio is read as the
    /// probe reads it, at a row of zeros and with no prior.
    fn inflation_unsolved(&self, spec: &Spec) -> bool {
        let xs = vec![0.0; spec.k()];
        let limit = spec.max_error_inflation_or_default();
        let mut infl = Vec::new();
        self.models.iter().any(|(_, m)| {
            m.error_inflation_gate_with_prior_into(&xs, (0.0, 1.0), None, &mut infl, limit)
                && infl.iter().any(|r| r.is_infinite())
        })
    }
}
