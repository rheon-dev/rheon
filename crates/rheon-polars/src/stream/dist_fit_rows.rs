//! A `dist_fit` as the bank steps it: the model's slots per target, then
//! one more, the reason the target reports nothing, or a value of its
//! report is past the float range, on the row
//! ([`rheon_core::DistFit::step_reasons_into`]), read with the row's report
//! before the row is learned. The
//! bank lays a target's slots out together, so the reason sits last in each
//! target's group, where the per-target `min_weight` gate reaches it with
//! the rest.

use rheon_core::{DistFit, DistFitCfg, DistWithheld, OnlineModel, State, StateError, Step};

/// The reasons a `withheld_reason_<t>` field takes under a family fitted
/// by likelihood (the t, the skewed t, the GED, Johnson's SU, the normal
/// inverse Gaussian), in the order of the codes the slot carries. A reason
/// added later takes the next code, so each earlier one keeps its own.
pub const DIST_WITHHELD: [&str; 7] = [
    "no_weight",
    "min_weight",
    "degenerate_variance",
    "not_converged",
    "shape_unidentified",
    "infinite",
    "level_not_converged",
];

/// The normal's reasons: [`DIST_WITHHELD`]'s first three, which every
/// family has, and `infinite`, which it has too; the two a fit by
/// likelihood adds are not its.
pub const NORMAL_WITHHELD: [&str; 4] =
    ["no_weight", "min_weight", "degenerate_variance", "infinite"];

/// The reasons a family's `withheld_reason_<t>` takes, in the order of
/// their codes: [`NORMAL_WITHHELD`] for exact one-pass families without
/// `resolution` (`normal`, `lognormal`, `gamma`), and [`DIST_WITHHELD`]
/// whenever the fit runs by likelihood (`weibull`, the tail/skew families,
/// or any family with `resolution` set).
pub fn dist_withheld(
    family: rheon_core::DistFamily,
    has_resolution: bool,
) -> &'static [&'static str] {
    if family.fitted_by_likelihood() || has_resolution {
        &DIST_WITHHELD
    } else {
        &NORMAL_WITHHELD
    }
}

/// The reason's code in its family's list ([`dist_withheld`]), as the slot
/// carries it; NaN, a null, while the target reports its fit whole. A
/// reason the family's list lacks is a defect of this list, not a null: it
/// stops the run rather than write a withheld row with no reason.
fn code(names: &[&str], reason: Option<DistWithheld>) -> f64 {
    match reason {
        None => f64::NAN,
        Some(r) => match names.iter().position(|n| *n == r.name()) {
            Some(i) => i as f64,
            None => panic!(
                "dist_fit: the reason {:?} is not in its family's list {names:?}",
                r.name()
            ),
        },
    }
}

/// [`DistFit`] with its reason slots: the state is the model's own, and it
/// serializes as the model alone.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct DistFitRows {
    model: DistFit,
    /// The reasons read with the row's report, one a target: scratch kept
    /// so a row allocates nothing, never state.
    #[serde(skip)]
    reasons: Vec<Option<DistWithheld>>,
}

impl PartialEq for DistFitRows {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model
    }
}

impl DistFitRows {
    pub fn new(model: DistFit) -> Self {
        Self {
            reasons: Vec::with_capacity(model.cfg().n_targets),
            model,
        }
    }

    pub fn cfg(&self) -> &DistFitCfg {
        self.model.cfg()
    }

    pub fn n_eff(&self) -> f64 {
        self.model.n_eff()
    }

    /// Widen the model's `pred`, `per` slots a target, to `per + 1`, each
    /// target's reason last in its group, coded in `names`. A refused
    /// step's empty `pred` is left empty.
    fn interleave(pred: &mut Vec<f64>, reasons: &[Option<DistWithheld>], names: &[&str]) {
        let t = reasons.len();
        if t == 0 || pred.is_empty() || !pred.len().is_multiple_of(t) {
            return;
        }
        let per = pred.len() / t;
        pred.resize(t * (per + 1), f64::NAN);
        // From the last target back, so no slot is overwritten before it
        // moves.
        for j in (0..t).rev() {
            pred.copy_within(j * per..(j + 1) * per, j * (per + 1));
            pred[j * (per + 1) + per] = code(names, reasons[j]);
        }
    }
}

impl OnlineModel for DistFitRows {
    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.model.set_state_cap(cap);
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.model.held_state()
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        self.model.target_n_eff_into(out)
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        self.model
            .step_reasons_into(x, y, d_clock, weight, out, &mut self.reasons);
        let cfg = self.model.cfg();
        let names = dist_withheld(cfg.family, cfg.resolution.is_some());
        Self::interleave(&mut out.pred, &self.reasons, names);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        self.predict_with(x, &[], d_clock)
    }

    fn predict_with(&self, _x: &[f64], y: &[Option<f64>], _d_clock: f64) -> Step {
        let mut reasons = Vec::with_capacity(self.model.cfg().n_targets);
        let mut out = self.model.predict_reasons(y, &mut reasons);
        let cfg = self.model.cfg();
        let names = dist_withheld(cfg.family, cfg.resolution.is_some());
        Self::interleave(&mut out.pred, &reasons, names);
        out
    }

    fn state(&self) -> State {
        self.model.state()
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        DistFit::restore(s).map(Self::new)
    }

    fn n_targets(&self) -> usize {
        self.model.n_targets()
    }

    fn n_features(&self) -> usize {
        self.model.n_features()
    }

    fn n_outputs(&self) -> usize {
        self.model.n_outputs() + self.model.n_targets()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_target_carries_its_reason_last_in_its_group() {
        let mut pred = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let reasons = [
            Some(DistWithheld::NoWeight),
            Some(DistWithheld::DegenerateVariance),
        ];
        DistFitRows::interleave(&mut pred, &reasons, &DIST_WITHHELD);
        assert_eq!(pred, vec![1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 2.0]);
    }

    #[test]
    fn the_codes_name_the_core_reasons_in_order() {
        let all = [
            DistWithheld::NoWeight,
            DistWithheld::MinWeight,
            DistWithheld::DegenerateVariance,
            DistWithheld::NotConverged,
            DistWithheld::ShapeUnidentified,
            DistWithheld::Infinite,
            DistWithheld::LevelNotConverged,
        ];
        for (i, r) in all.into_iter().enumerate() {
            assert_eq!(code(&DIST_WITHHELD, Some(r)), i as f64);
            assert_eq!(DIST_WITHHELD[i], r.name());
        }
        assert!(code(&DIST_WITHHELD, None).is_nan());
        // The normal's codes are its own list's: `infinite` follows its
        // three. A reason the list lacks is a defect of the list, which
        // stops the run (the test below).
        assert_eq!(code(&NORMAL_WITHHELD, Some(DistWithheld::Infinite)), 3.0);
        for (i, n) in NORMAL_WITHHELD.iter().enumerate() {
            assert_eq!(
                code(&NORMAL_WITHHELD, all.into_iter().find(|r| r.name() == *n)),
                i as f64
            );
        }
        // Each family's list is the one `dist_withheld` gives it, with and without resolution.
        for f in rheon_core::DistFamily::ALL {
            let want_cont: &[&str] = if f.fitted_by_likelihood() {
                &DIST_WITHHELD
            } else {
                &NORMAL_WITHHELD
            };
            assert_eq!(dist_withheld(f, false), want_cont, "{f:?} cont");
            assert_eq!(dist_withheld(f, true), &DIST_WITHHELD, "{f:?} res");
        }
    }

    #[test]
    #[should_panic(expected = "is not in its family's list")]
    fn a_reason_the_list_lacks_stops_the_run() {
        code(&NORMAL_WITHHELD, Some(DistWithheld::NotConverged));
    }
}
