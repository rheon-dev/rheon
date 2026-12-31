//! `outlier_threshold` applied to a stream: the ranges each model instance
//! keeps, and the weight each row it learns is learned at.
//!
//! [`rheon_core::outlier`] has the equations. Here a row about to be learned
//! is judged against the ranges of the rows learned before it, its targets
//! by the model's own prediction of it, and then taught to them at the
//! weight it was given. The model, and every sum kept beside it, learns the
//! row at that weight times the row's least factor. The value a prediction
//! is made of, and the prediction, are never changed.

use super::*;
use crate::spec::{OutlierRule, RangeDecay};
use rheon_core::outlier::{FeatureRanges, SlotScore, TargetScale, leader, reduced_weight};

/// What the option needs of a spec: the rule, and per model instance how its
/// ranges age.
#[derive(Debug)]
pub(super) struct OutlierCfg {
    rule: OutlierRule,
    decays: Vec<RangeDecay>,
}

impl OutlierCfg {
    /// `spec`'s, for instances at `decays`; `None` with the option off.
    pub(super) fn of(spec: &Spec, decays: &[Decay]) -> Option<Self> {
        spec.outlier_rule().map(|rule| OutlierCfg {
            rule,
            decays: decays.iter().map(|&d| spec.outlier_decay(d)).collect(),
        })
    }
}

/// What one part of the option has taken out: the rows it gave less weight,
/// and the weight it took from them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Reduced {
    pub rows: u64,
    pub weight: f64,
}

impl Reduced {
    fn add(&mut self, w: f64, factor: f64) {
        if factor < 1.0 {
            self.rows = self.rows.saturating_add(1);
            self.weight = (self.weight + w * (1.0 - factor)).min(f64::MAX);
        }
    }

    fn plus(self, other: Reduced) -> Reduced {
        Reduced {
            rows: self.rows.saturating_add(other.rows),
            weight: (self.weight + other.weight).min(f64::MAX),
        }
    }
}

/// One model instance's ranges, and what each part has taken out since the
/// stream began. A restart of the instance drops the ranges with the fit and
/// keeps the counts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Ranges {
    /// The features' ranges; of none where the features are not judged.
    pub features: FeatureRanges,
    /// One a target; empty where the targets are not judged.
    pub targets: Vec<TargetScale>,
    /// Where a judged target has several predictions, a score for each, in
    /// the order the model writes them (target, then slot); empty elsewhere.
    pub scores: Vec<SlotScore>,
    pub by_feature: Reduced,
    pub by_target: Reduced,
}

impl Ranges {
    fn restart(&mut self) {
        self.features.restart();
        self.targets.fill(TargetScale::default());
        self.scores.fill(SlotScore::default());
    }

    /// The predictions a target has.
    fn slots(&self) -> usize {
        (self.scores.len() / self.targets.len().max(1)).max(1)
    }
}

/// A new stream's ranges, one set an instance; `None` with the option off.
#[allow(clippy::box_collection)]
pub(super) fn fresh(spec: &Spec, cfg: Option<&OutlierCfg>) -> Option<Box<Vec<Ranges>>> {
    let cfg = cfg?;
    let of = |on: bool, n: usize| if on { n } else { 0 };
    let slots = combos(spec).len();
    let one = Ranges {
        features: FeatureRanges::new(of(cfg.rule.features, spec.k())),
        targets: vec![TargetScale::default(); of(cfg.rule.target, spec.m())],
        scores: vec![SlotScore::default(); of(cfg.rule.target && slots > 1, spec.m() * slots)],
        ..Ranges::default()
    };
    Some(Box::new(vec![one; cfg.decays.len()]))
}

/// A loaded stream's ranges, `fresh` being a new one's: the state's own, or
/// where the spec it was written under and this one differ by the option
/// ([`Stream::restore`]; a bank refuses the pair), new ones or none. A state
/// whose ranges are not of this spec's shape, or not numbers a range can
/// hold, is damaged. A model whose targets were not judged when the state was
/// saved ([`crate::spec::ModelKind::target_part_since_78`]) keeps its
/// features' ranges and starts on its targets'.
#[allow(clippy::box_collection)]
pub(super) fn restored(
    spec: &Spec,
    saved: Option<Box<Vec<Ranges>>>,
    fresh: Option<Box<Vec<Ranges>>>,
) -> Result<Option<Box<Vec<Ranges>>>, String> {
    let (mut saved, fresh) = match (saved, fresh) {
        (Some(saved), Some(fresh)) => (saved, fresh),
        (_, fresh) => return Ok(fresh),
    };
    if spec.model.target_part_since_78() {
        for (r, new) in saved.iter_mut().zip(fresh.iter()) {
            if r.targets.is_empty() && r.scores.is_empty() {
                r.targets.clone_from(&new.targets);
                r.scores.clone_from(&new.scores);
            }
        }
    }
    let shapes = |r: &[Ranges]| -> Vec<(usize, usize, usize)> {
        r.iter()
            .map(|r| (r.features.features(), r.targets.len(), r.scores.len()))
            .collect()
    };
    let what = if shapes(&saved) != shapes(&fresh) {
        "the ranges it judges outliers by are not of this spec's features and targets"
    } else if !saved.iter().all(|r| {
        r.features.is_valid()
            && r.targets.iter().all(TargetScale::is_valid)
            && r.scores.iter().all(SlotScore::is_valid)
            && [r.by_feature, r.by_target]
                .iter()
                .all(|c| c.weight >= 0.0 && c.weight.is_finite())
    }) {
        "the ranges it judges outliers by hold a number no range can have"
    } else {
        return Ok(Some(saved));
    };
    Err(format!(
        "it is damaged, since {what}. Load an undamaged copy of the state file, or rebuild it \
         from its input."
    ))
}

impl Stream {
    /// What the feature part and the target part of `outlier_threshold` have
    /// each taken out since the stream began, over its instances; `None` for
    /// a part the spec does not apply.
    pub(crate) fn outliers_reduced(&self) -> (Option<Reduced>, Option<Reduced>) {
        let (Some(cfg), Some(ranges)) = (&self.shared.outliers, &self.persisted.outliers) else {
            return (None, None);
        };
        let total = |of: fn(&Ranges) -> Reduced| {
            ranges
                .iter()
                .map(of)
                .fold(Reduced::default(), Reduced::plus)
        };
        (
            cfg.rule.features.then(|| total(|r| r.by_feature)),
            cfg.rule.target.then(|| total(|r| r.by_target)),
        )
    }
}

/// The ranges a run lends its instances, one [`Judge`] each in turn; none
/// with the option off, or to a run that learns nothing.
#[derive(Default)]
pub(super) struct Judges<'a> {
    ranges: std::slice::IterMut<'a, Ranges>,
    cfg: Option<&'a OutlierCfg>,
    at: usize,
}

#[allow(clippy::box_collection)]
pub(super) fn judges<'a>(
    ranges: &'a mut Option<Box<Vec<Ranges>>>,
    cfg: Option<&'a OutlierCfg>,
) -> Judges<'a> {
    Judges {
        ranges: ranges
            .as_deref_mut()
            .map(Vec::as_mut_slice)
            .unwrap_or_default()
            .iter_mut(),
        cfg,
        at: 0,
    }
}

impl<'a> Iterator for Judges<'a> {
    type Item = Judge<'a>;

    fn next(&mut self) -> Option<Judge<'a>> {
        let (cfg, ranges) = (self.cfg?, self.ranges.next()?);
        let decay = *cfg.decays.get(self.at)?;
        self.at += 1;
        Some(Judge {
            ranges,
            rule: cfg.rule,
            decay,
        })
    }
}

/// One instance's ranges and the rule it judges a row by.
pub(super) struct Judge<'a> {
    ranges: &'a mut Ranges,
    rule: OutlierRule,
    decay: RangeDecay,
}

/// A row about to be learned, as its instance reads it.
///
/// A row released from its hold is judged as the state stands, at the row's
/// own stamp: the row that releases it cuts the window after this one is
/// learned, so neither its place nor how long the stream was silent before it
/// changes what this row is worth, and an `embargo` and a `label_clock` of one
/// delay judge alike. The window is then as the last read cut it, no earlier
/// than the row's own stamp, with the rows learned since: each was held at
/// that read and so is under `window_size` old at this row, an `embargo` being
/// shorter than the window and a `label_clock` learning no older row.
///
/// A row already outside the window under a `label_clock` is judged and
/// teaches the ranges too, though the fit never takes it: its target is known
/// by now, and an `embargo` learns it. Left out, the ranges after a silence
/// longer than the window parted from the `embargo`'s, and a far row was
/// learned whole.
pub(super) struct ToJudge<'a> {
    /// The row as the model takes it, its features first, and its targets.
    pub(super) xs: &'a [f64],
    pub(super) ys: &'a [Option<f64>],
    /// The weight the row was given, its age where it is learned after a
    /// later row, and the clock from the row learned before it.
    pub(super) w: f64,
    pub(super) age: Option<f64>,
    pub(super) d_clock: f64,
    /// What the model's read of the row takes.
    pub(super) stamp: Option<Stamp>,
    pub(super) raw_clock: Option<rheon_core::ClockValue>,
    pub(super) prior: Option<&'a [f64]>,
    /// Whether the fit's window has emptied by the row: it predicts nothing.
    pub(super) emptied: bool,
    pub(super) floor: Option<Floor>,
}

/// The highest `min_weight` floor, under which the model withholds its
/// prediction, and how it is read below it.
pub(super) struct Floor {
    pub(super) top: f64,
    pub(super) read: f64,
    pub(super) kish: bool,
    /// Whether the rows the read is of are settled at the row's stamp, so
    /// that the weight before it does not say whether the floor withholds.
    pub(super) at_stamp: bool,
}

/// The factors of a row about to be learned: its features against their
/// ranges, and its targets by the prediction the model makes of the row now,
/// which `min_weight` and the noise gate do not withhold here. `ungated` is
/// that prediction where the row's pass has read it already.
#[inline(never)]
pub(super) fn judge_row(
    spec: &Spec,
    model: &mut ModelRef<'_>,
    judge: Option<&mut Judge<'_>>,
    (ahead, kish, tn): (&mut rheon_core::Step, &mut Vec<f64>, &mut Vec<f64>),
    ungated: Option<&[f64]>,
    row: ToJudge<'_>,
) -> Factors {
    let Some(judge) = judge else {
        return Factors::NONE;
    };
    let judged = |preds| Judged {
        xs: spec.features_of(row.xs),
        ys: row.ys,
        preds,
        w: row.w,
        d_clock: row.d_clock,
        age: row.age,
    };
    if !judge.rule.target || row.emptied || row.ys.iter().all(Option::is_none) {
        return judge.judge(&judged(&[]));
    }
    if let Some(p) = ungated {
        return judge.judge(&judged(p));
    }
    let (xs, ys, d) = (row.xs, row.ys, row.d_clock);
    if let Some(floor) = row.floor
        && (floor.at_stamp || read_below_floor(model.get(), floor.kish, floor.top, kish, tn))
    {
        let read = model
            .get_mut()
            .predict_with_floor_at(xs, ys, d, row.stamp, floor.read);
        return judge.judge(&judged(&read.pred));
    }
    if row.raw_clock.is_some() {
        model
            .get()
            .predict_at_clock_into(xs, ys, d, row.raw_clock, ahead);
    } else {
        model
            .get()
            .predict_at_with_prior_into(xs, ys, d, row.stamp, row.prior, ahead);
    }
    judge.judge(&judged(&ahead.pred))
}

/// The row a judge is handed.
struct Judged<'a> {
    /// The features alone, and the targets.
    xs: &'a [f64],
    ys: &'a [Option<f64>],
    /// The model's predictions, before the row is learned, a target's
    /// together; NaN, or missing, where it makes none.
    preds: &'a [f64],
    /// The weight the row was given.
    w: f64,
    /// The clock from the row learned before it, and the row's age where it
    /// is learned after a later one.
    d_clock: f64,
    age: Option<f64>,
}

impl Judge<'_> {
    /// Judge the row, then teach it to the ranges: its least factor among
    /// the features, and among the targets.
    fn judge(&mut self, row: &Judged<'_>) -> Factors {
        let c = self.rule.threshold;
        let (lam, w) = match self.decay {
            RangeDecay::Clock(d) => (
                d.factor(row.d_clock),
                row.age.map_or(row.w, |a| row.w * d.factor(a)),
            ),
            RangeDecay::PerRow(lam) => (lam, row.w),
        };
        let mut f = Factors::NONE;
        if self.rule.features {
            f.feature = self.ranges.features.learn(c, row.xs, w, lam);
        }
        let slots = self.ranges.slots();
        let scores = &mut self.ranges.scores;
        let target = |t: usize| t * slots..(t + 1) * slots;
        for (t, (r, y)) in self.ranges.targets.iter_mut().zip(row.ys).enumerate() {
            let preds = row.preds.get(target(t)).unwrap_or(&[]);
            let at = match scores.get(target(t)) {
                Some(scores) => leader(scores, preds),
                None => Some(0),
            };
            let p = at.and_then(|s| preds.get(s)).copied().unwrap_or(f64::NAN);
            f.target = f.target.min(r.learn(c, y.unwrap_or(f64::NAN), p, w, lam));
        }
        if !scores.is_empty() {
            let learned = reduced_weight(w, f.feature, f.target);
            for (i, s) in scores.iter_mut().enumerate() {
                let y = row.ys.get(i / slots).copied().flatten().unwrap_or(f64::NAN);
                let p = row.preds.get(i).copied().unwrap_or(f64::NAN);
                s.learn(y, p, learned, lam);
            }
        }
        self.ranges.by_feature.add(row.w, f.feature);
        self.ranges.by_target.add(row.w * f.feature, f.target);
        f
    }

    /// The instance starts again: its ranges with it.
    pub(super) fn restart(&mut self) {
        self.ranges.restart();
    }

    /// The row the fit started again on, as a new stream's first: it teaches
    /// the ranges it cannot be judged by, and has no prediction.
    pub(super) fn first(&mut self, xs: &[f64], ys: &[Option<f64>], w: f64) {
        let c = self.rule.threshold;
        if self.rule.features {
            self.ranges.features.learn(c, xs, w, 1.0);
        }
        for (r, y) in self.ranges.targets.iter_mut().zip(ys) {
            r.learn(c, y.unwrap_or(f64::NAN), f64::NAN, w, 1.0);
        }
    }

    /// The ranges, set aside while a fresh instance scores a row.
    pub(super) fn ranges(&self) -> &Ranges {
        self.ranges
    }

    pub(super) fn put_back(&mut self, kept: Ranges) {
        *self.ranges = kept;
    }
}

/// A row's factors: the least of its features', and of its targets'.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Factors {
    feature: f64,
    target: f64,
}

impl Factors {
    pub(super) const NONE: Factors = Factors {
        feature: 1.0,
        target: 1.0,
    };

    /// The weight `w` is learned at.
    pub(super) fn of(self, w: f64) -> f64 {
        if self == Self::NONE {
            return w;
        }
        reduced_weight(w, self.feature, self.target)
    }
}

#[cfg(test)]
#[path = "outliers_tests.rs"]
mod tests;
