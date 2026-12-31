//! The rows an `embargo` or a formula target holds, and how a chunk's plan
//! list holds and releases them (moved out of `stream.rs` under the 250 KB
//! cap a source file is held to).

#[allow(unused_imports)]
use super::*;

/// One accepted row waiting for its label to mature (`embargo`,
/// docs/ENHANCEMENTS.md E47).
///
/// It carries everything the models need to be stepped with later: the row
/// itself, the clock delta it arrived with -- so replaying the buffer in
/// order gives the models exactly the gap sequence they would have seen
/// without the delay -- its place on the elapsed clock, which its release
/// is measured from, and the break it arrived after, whose events run when
/// it is learned (docs/PLAN.md task 153).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingRow {
    /// The row's place on the elapsed clock, held exactly
    /// ([`rheon_core::ClockAdvance::elapsed_stamp`]): it is learned from
    /// once an accepted row's place is at least `embargo` past it. The
    /// elapsed clock counts the clock column's own steps rather than the
    /// capped delta, so a break never releases a row before its delay has
    /// passed (task 153), and two places compare exactly -- in integer
    /// nanoseconds on a temporal clock, by one subtraction of raw values on
    /// a number clock -- where an embargo counted down in doubles released
    /// rows a row late or early (task 176). `None` only in a damaged state,
    /// which [`Stream::restore`] refuses.
    #[serde(default)]
    pub arrived: Option<Stamp>,
    /// The delta the row arrived with, replayed when it is released.
    pub d_clock: f64,
    /// The step the row reads as a fresh stream's first accepted row,
    /// that stream begun right after the accepted row before it
    /// (`RowPlan::d_fresh`): what an instance a drift reset restarted
    /// learns the row with when it is the first held row after the one
    /// that fired. Nonzero only for a row after skipped rows under
    /// `drift_action = "reset"`, and written only then, so no other
    /// state's bytes move. Schema 64.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub d_fresh: f64,
    /// The row's stamp, its decayed clock held exactly, which a window keys
    /// the row's snapshot by when it is released (docs/PLAN.md task 175).
    #[serde(default)]
    pub stamp: Option<Stamp>,
    pub w: f64,
    /// The row's features, then, under a column `coef_prior`, the row's own
    /// prior ([`Spec::held_prior_width`] floats, NaN where the column was
    /// null), which the row is learned with at its release (task 626,
    /// schema 73): in the row's one allocation, so a held row costs
    /// `8 x width` bytes more under a column prior and nothing more
    /// without one. Learned with the releasing row's value, as before 73,
    /// a row's target reached the releasing row's own prediction.
    pub xs: Vec<f64>,
    /// `None` for a target that was null on the row.
    pub ys: Vec<Option<f64>>,
    /// The break before this row -- a session change (with the long-run
    /// blend `session_shrink` asks for) or a gap past `gap_cap`, on this
    /// row or on rows skipped since the last accepted one -- applied to the
    /// models when the row is learned, after every row before the break.
    /// Applied when the row arrived, it forced every held row out first.
    #[serde(default)]
    pub session_changed: bool,
    #[serde(default)]
    pub blend: bool,
    #[serde(default)]
    pub capped: bool,
    /// The row's clock as the fields show it (task 152).
    #[serde(default)]
    pub clock: Option<ClockValue>,
    /// The row's number in the stream the spec's window core was fed
    /// (docs/PLAN.md task 104): what a resolution names. 0 for a spec
    /// without a formula target, where nothing reads it.
    #[serde(default)]
    pub seq: u64,
    /// Whether every formula target of the row is known: true from the
    /// start for a spec without one, and once the window core has resolved
    /// the row otherwise. A row is released only when it is.
    #[serde(default = "yes")]
    pub resolved: bool,
    /// Under `label_clock`, the row's label time: the buffer is ordered by
    /// it, ties in arrival order, and the row is released at the first
    /// accepted row whose clock is at or past it, to be learned at it
    /// (task 341, schema 67). `None` under `embargo`, whose release is
    /// decided on the elapsed clock by the delay, as before, and not
    /// written, so an `embargo` state's bytes do not move: a stored
    /// `clock + delay` would be compared as a sum where the delay is
    /// compared as a difference, and on a number clock the two round
    /// apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<ClockValue>,
    /// Under `label_clock` and a column `coef_prior`, whether a row before
    /// this one in the bank had a later label time when this row arrived
    /// (review 2026-12-11, GAP-01; schema 74). Its own value may then hold
    /// that row's target, which is not known when this row is learned, so
    /// the row is learned with the prior already in place and its own is
    /// applied nowhere ([`PriorRows::stale`]). Written only when set, so no
    /// other state's bytes move.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stale_prior: bool,
}

impl PendingRow {
    /// The row's features, `prior` being [`Spec::held_prior_width`].
    #[inline]
    pub fn features(&self, prior: usize) -> &[f64] {
        &self.xs[..self.xs.len() - prior]
    }

    /// The row's own column `coef_prior`, `prior` floats wide: what it is
    /// learned with at its release. `None` for a row whose value may hold
    /// a label not yet known when it is learned ([`Self::stale_prior`]),
    /// which is learned with the prior already in place.
    #[inline]
    pub fn own_prior(&self, prior: usize) -> Option<&[f64]> {
        (!self.stale_prior).then(|| &self.xs[self.xs.len() - prior..])
    }
}

/// The schema from which a held row keeps its own column `coef_prior`
/// (task 626).
pub const HELD_PRIOR_FROM_SCHEMA: u32 = 73;

/// The schema from which a window under `label_clock` keys each row by its
/// own time (PLAN 670); a file before it keyed it by label time
/// ([`Stream::inherit_label_window`]).
pub const ROW_TIME_WINDOW_FROM_SCHEMA: u32 = 73;

/// The loader of a stream saved before [`HELD_PRIOR_FROM_SCHEMA`] under a
/// column `coef_prior` (rule 5; the user's U3, 2026-12-05): each row it
/// holds is given no prior of its own, NaN, what a null in the column
/// gives, so it is learned as a row whose column was null. The build that
/// saved it kept no row's own value, and the value it would have applied,
/// the releasing row's, may hold that row's target: applied before the row
/// is scored, it is the leak the layout change ends. A row whose features
/// are not the spec's is left for [`Stream::restore`] to refuse as damage.
pub fn give_old_held_rows_no_prior(spec: &Spec, p: &mut Persisted) {
    let (nf, width) = (spec.k(), spec.held_prior_width());
    if width == 0 {
        return;
    }
    for at in 0..p.pending.len() {
        let r = &mut p.pending[at];
        if r.xs.len() == nf {
            r.xs.reserve_exact(width);
            r.xs.resize(nf + width, f64::NAN);
        }
    }
    p.pending.recount();
}

/// The source of each held row's own column `coef_prior`: the chunk's
/// column, read at the row's `ri`, and the floats a row keeps of it
/// ([`Spec::held_prior_width`]). `None` for a spec without a column prior.
#[derive(Clone, Copy)]
pub(super) struct HeldPrior<'a> {
    pub(super) view: Option<PriorView<'a>>,
    pub(super) width: usize,
}

impl<'a> HeldPrior<'a> {
    /// For `spec`, read from `view`: `None` where the spec keeps no prior a
    /// row.
    pub(super) fn of(spec: &Spec, view: Option<PriorView<'a>>) -> Option<Self> {
        let width = spec.held_prior_width();
        (width > 0).then_some(HeldPrior { view, width })
    }
}

/// A held row's values: its features, then its own prior where the spec
/// keeps one (NaN where the chunk gives none), in one allocation of
/// exactly their length, a released row's where `pending` keeps one
/// (task 659).
fn held_xs(
    pending: &mut HeldRows,
    features: &FeatureRows,
    i: usize,
    prior: Option<HeldPrior<'_>>,
    ri: usize,
) -> Vec<f64> {
    let row = features.row(i);
    let width = prior.map_or(0, |p| p.width);
    let mut xs = pending.take_xs(row.len() + width);
    xs.extend_from_slice(row);
    if let Some(p) = prior {
        match p.view.and_then(|v| v.post_at(ri)) {
            Some(own) if own.len() == p.width => xs.extend_from_slice(own),
            _ => xs.resize(row.len() + p.width, f64::NAN),
        }
    }
    xs
}

/// A held row's targets, `None` where one is not usable, in a released
/// row's allocation where `pending` keeps one (task 659).
fn held_ys(pending: &mut HeldRows, targets: &[Vec<f64>], i: usize) -> Vec<Option<f64>> {
    let mut ys = pending.take_ys(targets.len());
    ys.extend(targets.iter().map(|t| Some(t[i]).filter(|v| usable(*v))));
    ys
}

/// What `label_clock` hands the release (task 341): each row's label time,
/// the clock the models have learned the released rows at, the bound on
/// the rows held, and the counts of labels that never arrive or are
/// dropped.
pub(super) struct LabelRun<'a> {
    times: &'a LabelTimes,
    cfg: rheon_core::ClockCfg,
    caps: ExactCaps,
    learned: &'a mut ClockState,
    /// The models' own clock: the newest learned row's stamp
    /// ([`super::Persisted::label_newest`]).
    newest: &'a mut Option<(Stamp, f64)>,
    max_held: Option<u64>,
    drop_oldest: bool,
    missing: &'a mut u64,
    dropped: &'a mut u64,
    /// The rows learned too late for the window (PLAN 670).
    outside: &'a mut u64,
    /// The rows' own time rules the window, as it does every other
    /// window (PLAN 670): a released row is keyed by its own stamp and a
    /// read cut at the predicted row's, and a row already outside the
    /// window when its label arrives never enters the fit. `None` for a
    /// spec whose model keys nothing by a stamp.
    by_row: Option<RowTime>,
    /// For each row held, by its `ri`: where it went into the buffer, and
    /// the row a full buffer dropped after it ([`u32::MAX`] for none),
    /// which `run_instance` keeps each instance's records in step with.
    places: &'a mut Vec<(u32, u32)>,
    /// Whether the spec's model decides a window's edge from the row's
    /// stamp: scored rows are then stamped on `learned`, not the arrival
    /// clock.
    reads_at_stamp: bool,
}

impl<'a> LabelRun<'a> {
    /// The run for `spec`, `None` for a spec without `label_clock` or a
    /// chunk that carries no label column (which the bank never hands one).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn of(
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        caps: ExactCaps,
        times: Option<&'a LabelTimes>,
        (learned, newest): (
            &'a mut Option<Box<ClockState>>,
            &'a mut Option<(Stamp, f64)>,
        ),
        missing: &'a mut u64,
        (dropped, outside): (&'a mut u64, &'a mut u64),
        places: &'a mut Vec<(u32, u32)>,
    ) -> Option<Self> {
        spec.label_clock.as_ref()?;
        Some(LabelRun {
            times: times?,
            cfg: *cfg,
            caps,
            learned: learned.get_or_insert_with(Box::default),
            newest,
            max_held: spec.max_held_rows,
            drop_oldest: spec.drops_oldest_held(),
            missing,
            dropped,
            outside,
            by_row: RowTime::of(spec),
            places,
            reads_at_stamp: spec.reads_at_stamp(),
        })
    }
}

/// Under `label_clock`, how a model that keys its rows by a stamp reads
/// them (PLAN 670; TIME-RULES rule 4): each learned row by its own stamp,
/// each read at the predicted row's, and the window, if the fit has one,
/// that a row too old at its learning never enters.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowTime {
    /// The fit's `window_size` in clock units and its edge.
    pub(super) window: Option<(f64, rheon_core::WindowClosed)>,
}

impl RowTime {
    /// `None` for a spec whose model reads nothing at a stamp.
    pub(super) fn of(spec: &Spec) -> Option<Self> {
        spec.reads_at_stamp().then(|| RowTime {
            window: spec
                .model
                .fit_window_reach()
                .map(|w| (w, spec.model.fit_window_edge())),
        })
    }

    /// Whether a row stamped `row` is outside the window at the read
    /// stamped `now`, the prediction it would be learned before.
    pub(super) fn outside(&self, now: Option<Stamp>, row: Option<Stamp>) -> bool {
        match (self.window, now, row) {
            (Some((w, edge)), Some(now), Some(row)) => edge.has_left(now, row, w),
            _ => false,
        }
    }
}

/// Under `label_clock` and a window, a state of an earlier version (schema
/// 72 or older), which keyed the window by each learned row's label time:
/// the newest such stamp, and the window's reach and edge (PLAN 670's
/// transition, the user, 2026-12-10). Those entries cannot be re-keyed (a
/// snapshot holds sums, not its rows' times), so while the newest is inside
/// the window at a read, the outputs that read the window are withheld; once
/// it has left, every inherited entry has, and the state is this build's
/// own. The condition itself decides it, never a count of rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Inherited {
    pub(super) newest: Stamp,
    pub(super) window: f64,
    pub(super) edge: rheon_core::WindowClosed,
    /// [`Persisted::label_inherited_served`]: under a spec whose residual
    /// spread is cut where the window is, the newest row the earlier
    /// version served.
    pub(super) served: Option<Stamp>,
}

impl Inherited {
    /// Whether the window read at `now` still holds an inherited entry, by
    /// the comparison the window trims by.
    pub(super) fn holds_at(&self, now: Option<Stamp>) -> bool {
        now.is_some_and(|now| !self.edge.has_left(now, self.newest, self.window))
    }

    /// Whether the residual spread's window read at `now` can still hold a
    /// residual served off an inherited fit (Fable 2026-12-10, Q3; the user,
    /// 2026-12-11): one the earlier version served, at or before `served`,
    /// or one served while the fit's window held an inherited entry
    /// ([`Self::holds_at`] at its own read), less than a window past
    /// `newest`, so less than two windows before `now`. False under a spec
    /// with no such spread. The condition itself, never a count of rows.
    pub(super) fn holds_spread_at(&self, now: Option<Stamp>) -> bool {
        let (Some(served), Some(now)) = (self.served, now) else {
            return false;
        };
        !self.edge.has_left(now, self.newest, 2.0 * self.window)
            || !self.edge.has_left(now, served, self.window)
    }
}

/// A window a file of an earlier version keyed by label time, still inside
/// it at `stamp` (PLAN 670's transition): withhold the row's predictions
/// before residuals read them, keeping the ungated copy where requested.
/// Cold: only a transition reaches it.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
pub(super) fn withhold_inherited_pred(
    inh: &Inherited,
    stamp: Option<Stamp>,
    keep: bool,
    kept: &mut bool,
    ungated: &mut Vec<f64>,
    step: &mut rheon_core::Step,
    is_kalman: bool,
    reason: &mut u8,
) {
    if !inh.holds_at(stamp) {
        return;
    }
    super::keep_ungated(keep, kept, ungated, &step.pred);
    step.pred.fill(f64::NAN);
    if is_kalman {
        super::run_parts::withhold_kalman_all(&mut step.extra);
    }
    *reason = super::REASON_INHERITED;
}

/// Withhold the emitted outputs of a row inside an inherited label-time
/// window or its spread transition (PLAN 670; Fable 2026-12-10, Q3):
/// `sigma`, `resid_z`, conformal intervals, `conformal_p`, `se_coef`,
/// `withheld_reason`, and (while the fit itself holds inherited entries)
/// `weight_sum` and `target_weight`. Cold: only a transition reaches it.
#[cold]
#[inline(never)]
pub(super) fn withhold_inherited_emit(
    inh: &Inherited,
    stamp: Option<Stamp>,
    inst: &mut Instance<'_>,
    ri: usize,
    n_rows: usize,
    block: usize,
) {
    let fit_hold = inh.holds_at(stamp);
    let spread_hold = fit_hold || inh.holds_spread_at(stamp);
    if !spread_hold {
        return;
    }
    if !inst.o_sigma.is_empty() {
        for slot in 0..inst.n_slots {
            let at = slot * n_rows + ri;
            inst.o_sigma[at] = f64::NAN;
            inst.o_resid_z[at] = f64::NAN;
        }
    }
    withhold_spread_reads(inst.o_conformal, inst.o_conformal_p, ri, n_rows, block);
    if fit_hold {
        inst.o_n_eff[ri] = f64::NAN;
        for o in inst.o_target_weight.chunks_exact_mut(n_rows.max(1)) {
            o[ri] = f64::NAN;
        }
    }
    inst.o_reason[ri] = super::REASON_INHERITED;
    if let Some(slot) = inst.o_se_coef.get_mut(ri) {
        *slot = None;
    }
}

/// A row whose residual spread's window still holds an inherited entry
/// ([`Inherited::holds_spread_at`]): its conformal interval
/// (`pred ± m · sigma`, every level's bounds, `block` rows of slots each,
/// three blocks a level) and its `conformal_p` (`|resid| / sigma` ranked)
/// null at row `ri` of `n_rows`, as `sigma` is. Their coverage and scores
/// are of past intervals and stand. Cold: only a transition reaches it.
#[cold]
#[inline(never)]
pub(super) fn withhold_spread_reads(
    conformal: &mut [f64],
    conformal_p: &mut [f64],
    ri: usize,
    n_rows: usize,
    block: usize,
) {
    if block > 0 {
        for level in conformal.chunks_exact_mut(3 * block) {
            for slot in 0..block / n_rows.max(1) {
                let at = slot * n_rows + ri;
                level[at] = f64::NAN;
                level[block + at] = f64::NAN;
            }
        }
    }
    for slot in 0..conformal_p.len() / n_rows.max(1) {
        conformal_p[slot * n_rows + ri] = f64::NAN;
    }
}

impl Stream {
    /// The stream's inherited window ([`Inherited`]), if it is in its
    /// transition.
    pub(super) fn inherited(&self, spec: &Spec) -> Option<Inherited> {
        let newest = self.persisted.label_inherited?;
        let (window, edge) = RowTime::of(spec)?.window?;
        Some(Inherited {
            newest,
            window,
            edge,
            served: self.persisted.label_inherited_served.as_deref().copied(),
        })
    }

    /// A stream restored from a file of schema 72 or older: under
    /// `label_clock` and a window, its models' windows were keyed by label
    /// time, the newest the stamp of the clock of labels learned at the
    /// save. A fresh run keys the same rows by their own time, the newest at
    /// most the newest learned row's arrival stamp (the stream's own clock
    /// where the file kept none). The later of the two is kept
    /// ([`Persisted::label_inherited`]): once it has left the window, so has
    /// every row learned before the save, by either key, and the window
    /// holds what a fresh run's does.
    pub fn inherit_label_window(&mut self, spec: &Spec) -> Result<(), String> {
        if spec.label_clock.is_none() || RowTime::of(spec).and_then(|r| r.window).is_none() {
            return Ok(());
        }
        let Some(learned) = self.persisted.label_learned.as_ref() else {
            return Ok(());
        };
        let cfg = spec.clock_cfg()?;
        // A step of nothing from a clock's last value: its own stamp.
        let here = |c: &ClockState| {
            c.clone()
                .advance_stamped(&cfg, &self.shared.exact_caps, c.last_clock(), None, true)
                .stamp
        };
        let by_label = here(learned);
        let by_row = match self.persisted.label_newest {
            Some((at, _)) => Some(at),
            None => here(&self.persisted.clock),
        };
        // The residual spread's window keyed residuals by when they were
        // learned in such a file too, and holds the errors of the
        // predictions that version served, up to the stream's clock at the
        // save.
        let served = self
            .persisted
            .resid_win
            .iter()
            .any(Option::is_some)
            .then(|| here(&self.persisted.clock))
            .flatten();
        self.persisted.label_inherited = match (by_label, by_row) {
            (Some(a), Some(b)) => Some(if a.cmp_span(b, 0.0) == std::cmp::Ordering::Less {
                b
            } else {
                a
            }),
            (a, b) => a.or(b),
        };
        self.persisted.label_inherited_served = self
            .persisted
            .label_inherited
            .and_then(|newest| served.or(Some(newest)))
            .filter(|_| self.persisted.resid_win.iter().any(Option::is_some))
            .map(Box::new);
        Ok(())
    }

    /// After a fitted chunk whose last read stamp was `last`: the
    /// transition ends once the newest inherited entry has left the window
    /// there.
    pub(super) fn settle_inherited(&mut self, spec: &Spec, last: Option<Stamp>) {
        if let Some(i) = self.inherited(spec)
            && last.is_some()
            && !i.holds_at(last)
            && !i.holds_spread_at(last)
        {
            self.persisted.label_inherited = None;
            self.persisted.label_inherited_served = None;
        }
    }
}

/// The step a row only scored under `label_clock` is read over: its
/// distance on the stream's capped clock from the newest row the models
/// have learned (`newest`, its stamp), capped as the gap it spans would be,
/// as under an `embargo` (review 584, P4a-2). `at` is the row's stamp, `d`
/// the step it arrives with. Before any row is learned `newest` is the
/// first held row's stamp and arrival step, the place the stream began. A
/// running difference of the arrival steps held and the label steps
/// released carried the first label's delay for the rest of the stream and,
/// under `gap_cap`, went below 0.
pub(super) fn scored_step(
    newest: Option<(Stamp, f64)>,
    at: Option<Stamp>,
    d: f64,
    cfg: &rheon_core::ClockCfg,
) -> f64 {
    let step = match (newest, at) {
        (Some((n, before)), Some(at)) => at.since(n) + before,
        (None, _) | (_, None) => d,
    };
    step.max(0.0).min(cfg.gap_cap)
}

/// A place in the buffer as a plan carries it: four bytes, which a group's
/// held rows never outgrow -- each is a row of features held in memory.
/// Raise `max_age` to the age of a row stamped `then` learned before the
/// row stamped `now` is predicted: the capped clock between the two
/// ([`Stamp::since`]). A stamp missing on either side, which only a skipped
/// row has, counts nothing.
#[inline]
fn note_age(max_age: &mut Option<f64>, now: Option<Stamp>, then: Option<Stamp>) {
    if let (Some(now), Some(then)) = (now, then) {
        let age = now.since(then);
        if max_age.is_none_or(|m| age > m) {
            *max_age = Some(age);
        }
    }
}

fn held_index(at: usize) -> u32 {
    u32::try_from(at).expect("fewer than 2^32 rows held in one group")
}

/// Where a run's rows are on the elapsed clock, by their position, for a
/// stream that may hold rows; and the place a drain goes to, where no row is.
#[derive(Clone, Copy)]
pub(super) struct Places<'a> {
    rows: &'a [Option<Stamp>],
    drained: Option<Stamp>,
}

impl<'a> Places<'a> {
    /// Of a stream that holds none, or a run that learns none.
    pub(super) const NONE: Self = Self {
        rows: &[],
        drained: None,
    };

    /// Of a run's rows, empty where the stream holds none.
    pub(super) fn of(rows: &'a [Option<Stamp>]) -> Self {
        Self {
            rows,
            drained: None,
        }
    }

    /// Of a drain, whose rows are all learned at the place it goes to.
    pub(super) fn drained_to(place: Option<Stamp>) -> Self {
        Self {
            rows: &[],
            drained: place,
        }
    }

    pub(super) fn is_none(&self) -> bool {
        self.rows.is_empty() && self.drained.is_none()
    }

    /// Where the row of `plan` was predicted and where it is learned: at the
    /// row that released it, or at its own place
    /// ([`rheon_core::OnlineModel::hold_places`]).
    pub(super) fn of_row(&self, plan: &RowPlan, released: &[PendingRow]) -> Option<(Stamp, Stamp)> {
        let learned = self.drained.or_else(|| *self.rows.get(plan.drift_ri)?)?;
        let at = if plan.direct() {
            learned
        } else {
            released[plan.pending].arrived?
        };
        Some((at, learned))
    }
}

/// The held row that arrived first: the earliest clock, the first in
/// buffer order among rows that arrived at one clock.
fn oldest(pending: &HeldRows) -> usize {
    let mut at = 0;
    for (i, r) in pending.iter().enumerate().skip(1) {
        if let (Some(c), Some(o)) = (r.clock, pending[at].clock)
            && c.is_before(o)
        {
            at = i;
        }
    }
    at
}

impl LabelRefusal {
    /// The row it refuses, by its place in the chunk.
    pub fn row(&self) -> usize {
        match *self {
            LabelRefusal::Before { row, .. } | LabelRefusal::Full { row, .. } => row,
        }
    }

    /// The refusal as the bank says it, naming the spec, the column and the
    /// row of the frame.
    pub fn message(&self, spec: &Spec, rows: &crate::arrow::InputRows) -> String {
        let label = spec.label_clock.as_ref().map_or("", |l| l.column());
        match *self {
            LabelRefusal::Before {
                row,
                label: l,
                clock,
            } => {
                let by = match (l, clock) {
                    (ClockValue::Ns(a), ClockValue::Ns(b)) => {
                        crate::span::format_duration(b.saturating_sub(a))
                    }
                    (ClockValue::I64(a), ClockValue::I64(b)) => {
                        (i128::from(b) - i128::from(a)).to_string()
                    }
                    _ => crate::figures::three_figures(
                        clock.seconds() - l.seconds(),
                        crate::figures::Round::Down,
                    ),
                };
                format!(
                    "spec {:?}: label_clock column {label:?} is {by} before clock column {:?} at \
                     row {} (counting from 0), but a row's target is never known before the \
                     row, so the bank refused the chunk. Give each row a label time at or after \
                     its clock.",
                    spec.name,
                    spec.clock.as_deref().unwrap_or(""),
                    rows.at(row)
                )
            }
            LabelRefusal::Full { row, held } => format!(
                "spec {:?}: row {} (counting from 0) would put {} rows{} waiting for their label \
                 times, above max_held_rows = {held}, so the bank refused the chunk. Increase \
                 max_held_rows, or set held_overflow=\"drop_oldest\" to drop the row that \
                 arrived first.",
                spec.name,
                rows.at(row),
                held + 1,
                if spec.group.is_some() {
                    " of its group"
                } else {
                    ""
                }
            ),
        }
    }
}

/// Why a chunk is refused under `label_clock` before any stream is touched
/// ([`Stream::check_labels`]): the row, by its place in the chunk, and
/// what is wrong with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LabelRefusal {
    /// The row's label time is before its own clock.
    Before {
        row: usize,
        label: ClockValue,
        clock: ClockValue,
    },
    /// Holding the row puts the group past `max_held_rows`.
    Full { row: usize, held: u64 },
}

/// The most rows held at once over a run whose plans
/// [`Stream::apply_label_delay`] wrote, from the `before` held as it began:
/// a reset empties the buffer, each replay takes a row out, and each
/// buffered row puts one in, after the rows its arrival released.
pub(super) fn held_peak(before: usize, plans: &[RowPlan]) -> usize {
    let (mut held, mut peak) = (before, before);
    for plan in plans {
        if plan.reset {
            held = 0;
        }
        if !plan.direct() {
            held = held.saturating_sub(1);
        }
        if plan.buffered {
            held += 1;
            peak = peak.max(held);
        }
    }
    peak
}

fn yes() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl Stream {
    /// Rewrite a chunk's plan list so each accepted row is *scored* where it
    /// sits and *learned from* only once `embargo` has passed
    /// (docs/ENHANCEMENTS.md E47). A no-op, and one `Option` test, for a
    /// spec without a delay.
    ///
    /// The rule is one line: at each accepted row, every buffered row whose
    /// wait has run out is released -- in arrival order, each replaying the
    /// clock delta it arrived with, so the models see exactly the sequence of
    /// gaps they would have seen without the delay -- and then the row itself
    /// is scored and buffered. The wait counts the time that passed, the
    /// clock column's own steps ([`rheon_core::ClockAdvance::elapsed`]), not
    /// the capped delta: `gap_cap` and `session_gap` say how much a model
    /// forgets across a break, not how long it lasted. Release therefore
    /// depends on the rows alone, which is what makes it chunk-invariant.
    ///
    /// A row's wait has run out when the accepted row's place on the
    /// elapsed clock is at least the embargo past the row's own
    /// ([`rheon_core::ClockAdvance::elapsed_stamp`], docs/PLAN.md task
    /// 176): two integers of nanoseconds on a temporal clock, one
    /// subtraction of raw values on a number clock, two row counts without a
    /// clock. Each held row counted its embargo down in doubles until then,
    /// and the rounded steps drifted: on rows 1 ms apart under `"2s"` every
    /// row was learned a row late.
    ///
    /// A break releases nothing early (docs/PLAN.md task 153). Its events --
    /// the lag rings' clear at a gap past `gap_cap` or a session change,
    /// and `session_shrink`'s blend -- wait in the buffer with the row that
    /// raised them, or with the next accepted row when a skipped row raised
    /// them, and run when that row is learned: after every row before the
    /// break, before every row after it, so no ring pairs rows across it.
    /// Applied when the row arrived, they had
    /// forced every held row out first, and a label shorter-lived than the
    /// delay was learned before it was known. The models run one delay
    /// behind, events included. Only a clock **reset** acts on arrival: it
    /// drops the buffer, since the state those rows would teach is gone. A
    /// drift a released row trips is flagged on the row releasing it
    /// ([`RowPlan::drift_ri`]), and a drift reset restarts the models there,
    /// keeping the buffer: the rows it holds arrived after the one that
    /// tripped it.
    ///
    /// A formula target (docs/PLAN.md task 104) is not known at its row:
    /// the row waits, with no embargo as well, until the spec's window core
    /// has resolved it -- at the row that closed, cut or discarded its
    /// windows, which `formulas` carries by sequence number -- and its wait
    /// has run out, whichever is later. Resolutions are applied in row
    /// order, at the row that made them, so a coarse chunking releases
    /// nothing a fine one holds (the review under task 104: with an embargo
    /// equal to the window, a row exactly one window later has the wait run
    /// out while the window is still open).
    ///
    /// Returns the released rows' values, indexed by `RowPlan::pending`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_label_delay(
        embargo: Option<Embargo>,
        pending: &mut HeldRows,
        held_break: &mut HeldBreak,
        plans: &mut Vec<RowPlan>,
        // Each plan's place on the elapsed clock, by its `ri`: every plan
        // handed here is one [`Stream::schedule`] made, one per row, so it
        // is indexed rather than looked up -- a plan without its stamp
        // fails loudly instead of reading as no place at all.
        elapsed: &[Option<Stamp>],
        features: &FeatureRows,
        targets: &[Vec<f64>],
        formulas: Option<FormulaTargets<'_>>,
        // Where to keep each input row's `Stream::front_cut`, by its `ri`,
        // for a stream whose drift resets restart instances it may score
        // for; `None` elsewhere.
        mut front_cuts: Option<&mut Vec<Option<f64>>>,
        // Under `label_clock`, each row's label time and what the release
        // keeps with it (task 341); `None` elsewhere.
        mut labels: Option<&mut LabelRun<'_>>,
        // Under a column `coef_prior`, each row's own value, kept with the
        // row it is held with (task 626); `None` elsewhere.
        prior: Option<HeldPrior<'_>>,
        // The largest age at which a held row has been learned, on the
        // capped clock, from its own stamp to the stamp of the row whose
        // prediction it is learned before (task 672, `label_max_age`).
        max_age: &mut Option<f64>,
    ) -> Vec<PendingRow> {
        if embargo.is_none() && formulas.is_none() && labels.is_none() {
            return Vec::new();
        }
        if let Some(cuts) = front_cuts.as_deref_mut() {
            cuts.clear();
            cuts.resize(plans.len(), None);
        }
        if let Some(lr) = labels.as_deref_mut() {
            lr.places.clear();
            lr.places.resize(plans.len(), (u32::MAX, u32::MAX));
        }
        let mut released: Vec<PendingRow> = Vec::new();
        let mut out: Vec<RowPlan> = Vec::with_capacity(plans.len());
        // The resolved rows are a prefix of the buffer (below): its length,
        // found by bisection once a chunk and kept as rows resolve, leave
        // and join, where a pass over it and a `Vec` shifted at each release
        // cost O(rows held) a row (task 270, M-3).
        let mut resolved = pending.partition_point(|r| r.resolved);
        let mut res_cursor = 0usize;
        // One template for every replayed row: only `pending` and the
        // break's events differ, and a replay never emits, never wants
        // coefficients and never counts as a row of the frame. A drift it
        // detects is flagged on `at`, the row releasing it (task 160, PB1).
        let replay = |slot: usize, row: &PendingRow, at: usize| RowPlan {
            ri: usize::MAX,
            i: usize::MAX,
            pending: slot,
            d_clock: row.d_clock,
            d_fresh: row.d_fresh,
            elapsed_step: row.d_clock,
            stamp: row.stamp,
            elapsed: row.arrived,
            clock: row.clock,
            reset: false,
            blend: row.blend,
            session_changed: row.session_changed,
            backwards: false,
            stale: false,
            behind: false,
            capped: row.capped,
            accept: true,
            want_coef: false,
            emit: false,
            drift_ri: at,
            learn: true,
            buffered: false,
            parks: false,
            w: row.w,
            zero: Weightless::No,
            outside: false,
            label: f64::NAN,
        };
        // The events of rows skipped since the last accepted one fall before
        // the next accepted row, so they wait with it, across a chunk
        // boundary too (`held_break` is the stream's).
        for mut plan in plans.drain(..) {
            if plan.reset {
                // The models restart at this row -- and the reset is applied
                // here, not a delay later, because the point of it is that
                // the state is no longer about this stream. The rows waiting
                // to teach that state go with it.
                // Under `label_clock` they are counted, and the clock of the
                // labels learned starts over with the models.
                if let Some(lr) = labels.as_deref_mut() {
                    *lr.dropped = lr.dropped.saturating_add(pending.len() as u64);
                    *lr.learned = ClockState::new();
                    *lr.newest = None;
                }
                pending.clear();
                resolved = 0;
                *held_break = HeldBreak::default();
            }
            // The break's events run when its row is learned, not here.
            let quiet = RowPlan {
                session_changed: false,
                blend: false,
                capped: false,
                ..plan
            };
            // The resolutions made at or before this row, in order, at
            // every row of the group -- a skipped row resolves windows as
            // any row does, and the next accepted row may be chunks away.
            // The resolved rows are a prefix of the buffer (windows close in
            // clock order, a cut or a discard takes every open one), so the
            // first unresolved row still waiting ends the pass. A resolution
            // is made by a row of this group in this chunk, so it is never
            // left for a later one.
            if !plan.reset
                && !plan.stale
                && let Some(res) = formulas.and_then(|f| f.resolved)
            {
                let f = formulas.expect("checked");
                let now = f.seqs[plan.i];
                let from = resolved;
                for at in from..pending.len() {
                    let row = &mut pending[at];
                    match res.find_from(row.seq, &mut res_cursor) {
                        Some((at, ys)) if at <= now => {
                            for (&slot, &y) in f.slots.iter().zip(ys) {
                                row.ys[slot] = Some(y).filter(|v| usable(*v));
                            }
                            row.resolved = true;
                            resolved += 1;
                        }
                        _ => break,
                    }
                }
            }
            // A row of weight 0 is held for nothing: it teaches nothing and
            // its step joins no clock, the held rows' included (hard rule
            // 9). It is scored as `predict` scores a row, from the state as
            // it stands: it releases nothing, so the live models, the held
            // rows and the saved state are what the stream without it holds
            // (the user, 2026-11-23: "Score as predict"). Releasing the rows
            // its clock had seen out let a later row of positive weight at an
            // earlier clock be scored by a model that had learned a label
            // the embargo still held there, and a stream that ended on such
            // a row saved what the stream without it held back (review
            // 2026-11-23, STRM-1). The cost: such a row does not see the
            // labels matured at its own clock. What a restarted instance
            // takes out of the held clock is kept for it, as for a held row.
            if plan.weightless() {
                if let Some(cuts) = front_cuts.as_deref_mut() {
                    cuts[plan.ri] = pending.front().map(|r| r.d_clock - r.d_fresh);
                }
                if let Some(lr) = labels.as_deref() {
                    // Counted in no clock (hard rule 9): its place is the
                    // one its step would take, read on a copy.
                    plan.label = scored_step(*lr.newest, plan.stamp, plan.d_clock, &lr.cfg);
                    if lr.reads_at_stamp && lr.by_row.is_none() {
                        plan.stamp =
                            weightless::read_stamp(lr.learned, &lr.cfg, &lr.caps, plan.clock, None);
                    }
                }
                out.push(plan);
                continue;
            }
            if plan.stale {
                // A stale step-back row leaves all state, label buffers, and
                // held breaks completely untouched.
                out.push(quiet);
                continue;
            }
            if !plan.accept {
                // A skipped row teaches nothing and waits for nothing; its
                // time passes on the elapsed clock, which the next accepted
                // row's place carries, and its events wait with that row.
                if let Some(lr) = labels.as_deref_mut() {
                    Self::seed_labels(lr, pending, &plan);
                }
                held_break.session_changed |= plan.session_changed;
                held_break.blend |= plan.blend;
                held_break.capped |= plan.capped;
                // What it hands a child counts the held rows' clock too.
                if let Some(cuts) = front_cuts.as_deref_mut() {
                    cuts[plan.ri] = pending.front().map(|r| r.d_clock - r.d_fresh);
                }
                out.push(quiet);
                continue;
            }
            if let Some(lr) = labels.as_deref_mut() {
                let before = released.len();
                let now = plan.stamp;
                Self::hold_for_label(
                    lr,
                    pending,
                    held_break,
                    (&plan, quiet),
                    elapsed,
                    (features, prior),
                    targets,
                    (&mut released, &mut out),
                );
                for row in &released[before..] {
                    note_age(max_age, now, row.stamp);
                }
                continue;
            }
            if !plan.reset {
                // With no embargo a formula row waits for its window alone.
                let now = elapsed[plan.ri];
                while let Some(row) = pending.pop_front_if(|r| {
                    r.resolved && embargo.is_none_or(|e| e.passed(now, r.arrived))
                }) {
                    resolved = resolved.saturating_sub(1);
                    note_age(max_age, plan.stamp, row.stamp);
                    released.push(row);
                    out.push(replay(
                        released.len() - 1,
                        released.last().unwrap(),
                        plan.ri,
                    ));
                }
            }
            // The row itself: scored from the state as it now stands, and
            // buffered with the delta it arrived with, its place on the
            // elapsed clock and the break before it.
            let i = plan.i;
            resolved += usize::from(formulas.is_none());
            // What a restarted instance's fresh bank does not count of the
            // rows held ahead of this one (`Stream::front_cut`).
            if let Some(cuts) = front_cuts.as_deref_mut() {
                cuts[plan.ri] = pending.front().map(|r| r.d_clock - r.d_fresh);
            }
            let (xs, ys) = (
                held_xs(pending, features, i, prior, plan.ri),
                held_ys(pending, targets, i),
            );
            pending.push_back(PendingRow {
                arrived: elapsed[plan.ri],
                d_clock: plan.d_clock,
                d_fresh: plan.d_fresh,
                stamp: plan.stamp,
                w: plan.w,
                xs,
                ys,
                session_changed: held_break.session_changed || plan.session_changed,
                blend: held_break.blend || plan.blend,
                capped: held_break.capped || plan.capped,
                clock: plan.clock,
                seq: formulas.map_or(0, |f| f.seqs[i]),
                resolved: formulas.is_none(),
                label: None,
                stale_prior: false,
            });
            *held_break = HeldBreak::default();
            out.push(RowPlan {
                learn: false,
                buffered: true,
                ..quiet
            });
        }
        *plans = out;
        released
    }
}

/// The held rows' clock as an instance restarted since the first of them
/// arrived reads it: `held`, their summed steps, less `cut`, what a fresh
/// bank does not see of the first one's ([`Stream::front_cut`]); 0 where no
/// row is held.
pub(super) fn held_since_restart(held: f64, cut: Option<f64>) -> f64 {
    cut.map_or(0.0, |cut| held - cut)
}

/// The held rows' clock `held` as an instance reads it at a row it hands
/// coefficients down on: whole, or, once `restarted`, since the restart. The
/// cut is the row's own (`front_cuts`), kept only where a detection restarts
/// the models, or `own`, the row's, where it is the first held.
pub(super) fn held_as_read(
    held: f64,
    restarted: bool,
    cut: Option<&Option<f64>>,
    own: Option<f64>,
) -> f64 {
    match cut {
        Some(cut) if restarted => held_since_restart(held, cut.or(own)),
        _ => held,
    }
}

impl Stream {
    /// Rows currently held waiting for their labels (`embargo`, `label_clock`,
    /// or unresolved formula targets).
    pub fn held_count(&self) -> u64 {
        self.persisted.pending.len() as u64
    }

    /// The part of the clock of the rows held under `embargo` that a fresh
    /// bank fed the rows after a drift reset's row never sees: the first
    /// held row's `d_clock`, its step from the row that fired, less its
    /// `d_fresh`, the step it reads as that fresh bank's first accepted
    /// row. What an instance restarted since that row arrived takes out of
    /// the held clock for a row it scores after every row held now; `None`
    /// where no row is held, so that the row scored is the first such an
    /// instance will learn.
    pub(super) fn front_cut(&self) -> Option<f64> {
        self.persisted
            .pending
            .front()
            .map(|r| r.d_clock - r.d_fresh)
    }

    /// The clock the rows held under `embargo` have covered, as instance
    /// `i`'s next row reads it: the held rows' summed steps, or, for an
    /// instance restarted since the first of them arrived, those a fresh
    /// bank fed the rows after the restart reads -- the first held row's
    /// step from the row that fired taken out ([`Self::front_cut`]),
    /// none while no row is held.
    pub(super) fn held_clock(&self, i: usize) -> f64 {
        let held = self.persisted.pending_clock.get(i).copied().unwrap_or(0.0);
        if self.persisted.pending_clock.is_empty()
            || !self.persisted.restarted.get(i).copied().unwrap_or(false)
        {
            return held;
        }
        held_since_restart(held, self.front_cut())
    }

    /// Whether pass 1 keeps each row's place on the elapsed clock: where a
    /// buffer reads it -- an `embargo`'s release, a formula target's, and
    /// every held row's `arrived`, which a saved state carries.
    pub(super) fn keeps_elapsed(&self, formulas: bool) -> bool {
        self.shared.embargo.is_some() || formulas || self.persisted.label_learned.is_some()
    }

    /// One accepted row of [`Self::apply_label_delay`] under `label_clock`
    /// (task 341): the held rows whose label time the row's clock has
    /// reached are released, in order of label time and then arrival, each
    /// learned at its label time -- its step the one from the label time
    /// before it, on the clock of labels learned, capped as any step is --
    /// and then the row is scored and held, in label-time order, unless its
    /// label time is null, which is counted. A row of weight 0 never comes
    /// here: it counts in no clock (hard rule 9, which supersedes review
    /// P1's holding of it), so the steps either side of it are one step of
    /// the stream's clock, capped once, under `embargo` and `label_clock`
    /// alike. A full buffer drops the row that arrived first, under
    /// `held_overflow = "drop_oldest"`; under `"refuse"` the bank refused
    /// the chunk before any stream ran ([`Self::check_labels`]).
    ///
    /// The held rows' clock (`Instance::pending_clock`) counts each scored
    /// row's own step, held or not, and gives back each released row's
    /// step, so that `settled_frac` reads the clock since the stream's
    /// first row as it does under `embargo`, and `embargo = d` and a label
    /// time of `clock + d` give the same numbers wherever the clock adds
    /// up exactly.
    #[allow(clippy::too_many_arguments)]
    fn hold_for_label(
        lr: &mut LabelRun<'_>,
        pending: &mut HeldRows,
        held_break: &mut HeldBreak,
        (plan, mut quiet): (&RowPlan, RowPlan),
        elapsed: &[Option<Stamp>],
        features: (&FeatureRows, Option<HeldPrior<'_>>),
        targets: &[Vec<f64>],
        (released, out): (&mut Vec<PendingRow>, &mut Vec<RowPlan>),
    ) {
        if !plan.reset {
            Self::release_labels(lr, pending, plan, (released, out));
        }
        if lr.newest.is_none()
            && let Some(at) = plan.stamp
        {
            // The place the stream began, before any row is learned.
            *lr.newest = Some((at, plan.d_clock));
        }
        quiet.label = scored_step(*lr.newest, plan.stamp, plan.d_clock, &lr.cfg);
        if lr.reads_at_stamp && lr.by_row.is_none() {
            quiet.stamp = weightless::read_stamp(lr.learned, &lr.cfg, &lr.caps, plan.clock, None);
        }
        *held_break = HeldBreak::default();
        let i = plan.i;
        let label = lr.times.at(i);
        if label.is_none() {
            *lr.missing = lr.missing.saturating_add(1);
        }
        let Some(label) = label else {
            out.push(RowPlan {
                learn: false,
                parks: true,
                ..quiet
            });
            return;
        };
        let now = plan.clock.expect("a label_clock spec reads a clock column");
        debug_assert!(!label.is_before(now), "refused by check_labels");
        Self::hold_row(
            lr,
            pending,
            (plan, quiet),
            label,
            elapsed,
            features,
            targets,
            out,
        );
    }

    /// Under `label_clock`, the held rows whose label time the clock of
    /// `plan`, an accepted row, has reached: released in order of label time
    /// and then arrival, each to be learned at its label time.
    fn release_labels(
        lr: &mut LabelRun<'_>,
        pending: &mut HeldRows,
        plan: &RowPlan,
        (released, out): (&mut Vec<PendingRow>, &mut Vec<RowPlan>),
    ) {
        let now = plan.clock.expect("a label_clock spec reads a clock column");
        Self::release_labels_at(
            now,
            plan.ri,
            &lr.cfg,
            &lr.caps,
            lr.learned,
            lr.newest,
            (lr.by_row, (plan.stamp, plan.elapsed), lr.outside),
            pending,
            released,
            out,
        );
    }

    /// Release every held `label_clock` row whose label time `<= now`, in
    /// label-time then arrival order, advancing `learned` and `newest`.
    /// Shared by [`Self::hold_for_label`] and [`Self::drain_to`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn release_labels_at(
        now: ClockValue,
        drift_ri: usize,
        cfg: &rheon_core::ClockCfg,
        caps: &ExactCaps,
        learned: &mut ClockState,
        newest: &mut Option<(Stamp, f64)>,
        // Under a model keyed by stamps, the row time rule (PLAN 670), the
        // stamp of the row whose prediction the released rows are learned
        // before, and the count of rows too old to enter its window.
        (by_row, (read_at, read_elapsed), outside): (
            Option<RowTime>,
            (Option<Stamp>, Option<Stamp>),
            &mut u64,
        ),
        pending: &mut HeldRows,
        released: &mut Vec<PendingRow>,
        out: &mut Vec<RowPlan>,
    ) {
        while pending
            .front()
            .and_then(|r| r.label)
            .is_some_and(|l| !now.is_before(l))
        {
            let row = pending.pop_front().expect("checked");
            // Labels are released in time order, so one before the last
            // is before a skipped first row's label time alone
            // ([`Self::seed_labels`]): the clock starts over at it, a
            // step of 0, not a step back.
            if learned
                .last_clock()
                .zip(row.label)
                .is_some_and(|(last, l)| l.is_before(last))
            {
                *learned = ClockState::new();
            }
            let adv = learned.advance_stamped(cfg, caps, row.label, None, true);
            // A row already `window_size` old at the read it would be
            // learned before: the window cut at each row's own time never
            // holds it, so the fit never takes it (PLAN 670). Its served
            // prediction is still scored, at its own weight and age; the
            // models take no step for it, and the newest row learned stays.
            let late = by_row.is_some_and(|r| r.outside(read_at, row.stamp));
            if late {
                *outside = outside.saturating_add(1);
            }
            // Dated by its arrival, not its label (review 584, P4a-11, as X1-3
            // revised it): a row newer than the newest learned steps the
            // models by the capped clock of arrivals between the two, which
            // is `embargo`'s step where every delay is one; an older row is
            // learned with no step at its weight discounted by how much
            // older it is, so only the differences in delay discount, and
            // the delay every row shares does not shrink the weight the
            // models report and gate on.
            let (d_clock, age) = match (*newest, row.stamp) {
                (Some((n, before)), Some(at)) => {
                    let ahead = at.since(n) + before;
                    if late {
                        (0.0, (-ahead).max(0.0))
                    } else if ahead >= 0.0 {
                        *newest = Some((at, 0.0));
                        (ahead, 0.0)
                    } else {
                        (0.0, -ahead)
                    }
                }
                (_, _) if late => (0.0, 0.0),
                (_, at) => {
                    if let Some(at) = at {
                        *newest = Some((at, 0.0));
                    }
                    (row.d_clock, 0.0)
                }
            };
            released.push(row);
            let row = released.last().expect("pushed");
            out.push(RowPlan {
                ri: usize::MAX,
                i: usize::MAX,
                pending: released.len() - 1,
                d_clock,
                d_fresh: 0.0,
                elapsed_step: d_clock,
                // Under a model that keys rows by a stamp (PLAN 670), the
                // stamp of the row it is learned before: the diagnostics'
                // rings take its residual then, in learn order, as every
                // read is stamped on the stream's clock; the model takes the
                // row at its own stamp (`run_instance`). Its label time's
                // elsewhere.
                stamp: if by_row.is_some() {
                    read_at.or(row.stamp)
                } else {
                    adv.stamp
                },
                // The same place on the elapsed clock.
                elapsed: if by_row.is_none() {
                    adv.elapsed_stamp
                } else if read_at.is_some() {
                    read_elapsed
                } else {
                    row.arrived
                },
                clock: row.clock,
                reset: false,
                blend: false,
                session_changed: false,
                backwards: false,
                stale: false,
                behind: false,
                capped: adv.capped,
                accept: true,
                want_coef: false,
                emit: false,
                drift_ri,
                learn: true,
                buffered: false,
                parks: false,
                w: row.w,
                zero: Weightless::No,
                label: age,
                outside: late,
            });
        }
    }

    /// Under `label_clock`, hold `plan`'s row until `label`, in label-time
    /// order, and score it.
    #[allow(clippy::too_many_arguments)]
    fn hold_row(
        lr: &mut LabelRun<'_>,
        pending: &mut HeldRows,
        (plan, quiet): (&RowPlan, RowPlan),
        label: ClockValue,
        elapsed: &[Option<Stamp>],
        (features, prior): (&FeatureRows, Option<HeldPrior<'_>>),
        targets: &[Vec<f64>],
        out: &mut Vec<RowPlan>,
    ) {
        let i = plan.i;
        let at = pending.partition_point(|r| r.label.is_some_and(|l| !label.is_before(l)));
        let (xs, ys) = (
            held_xs(pending, features, i, prior, plan.ri),
            held_ys(pending, targets, i),
        );
        pending.insert(
            at,
            PendingRow {
                arrived: elapsed[plan.ri],
                d_clock: plan.d_clock,
                d_fresh: 0.0,
                stamp: plan.stamp,
                w: plan.w,
                xs,
                ys,
                session_changed: false,
                blend: false,
                capped: false,
                clock: plan.clock,
                seq: 0,
                resolved: true,
                label: Some(label),
                stale_prior: prior
                    .and_then(|p| p.view)
                    .is_some_and(|v| v.is_stale(plan.ri)),
            },
        );
        let mut drop_at = u32::MAX;
        if lr.max_held.is_some_and(|m| pending.len() as u64 > m) {
            debug_assert!(lr.drop_oldest, "refused by check_labels");
            let oldest = oldest(pending);
            pending.remove(oldest);
            drop_at = held_index(oldest);
            *lr.dropped = lr.dropped.saturating_add(1);
        }
        lr.places[plan.ri] = (held_index(at), drop_at);
        out.push(RowPlan {
            learn: false,
            buffered: true,
            ..quiet
        });
    }

    /// Under `label_clock`, a skipped row that is the first the clock of the
    /// labels learned sees (review P1b): nothing is held and no label has
    /// been learned, so its label time starts that clock, as its clock
    /// starts the stream's, and the first label learned steps from it, as
    /// the first row learned under `embargo` steps from the skipped row's
    /// clock. A null label time, or one before its row's clock, starts
    /// nothing. A label released before it (a shorter delay overtaking)
    /// starts the clock over at its own time ([`Self::hold_for_label`]).
    fn seed_labels(lr: &mut LabelRun<'_>, pending: &HeldRows, plan: &RowPlan) {
        if !pending.is_empty() || lr.learned.started() {
            return;
        }
        let (Some(now), Some(label)) = (plan.clock, lr.times.at(plan.i)) else {
            return;
        };
        if !label.is_before(now) {
            lr.learned
                .advance_stamped(&lr.cfg, &lr.caps, Some(label), None, false);
        }
    }

    /// Under `label_clock`, whether the chunk's rows of this stream can be
    /// held (task 341): a label time before its row's clock is refused, as a
    /// column that is not the label times, and so is a row that would put
    /// the group past `max_held_rows` under `held_overflow = "refuse"`.
    /// Run over every stream before any learns, on pass 1's schedule, so a
    /// refusal leaves the bank as it was. A no-op for a spec without
    /// `label_clock`.
    #[allow(clippy::too_many_arguments)]
    pub fn check_labels(
        &self,
        spec: &Spec,
        cfg: &rheon_core::ClockCfg,
        features: &crate::rows::FeatureCols,
        clock: Option<&ClockCol>,
        label: Option<&LabelTimes>,
        session: Option<&[u64]>,
        weight: Option<&[f64]>,
        rows: &[usize],
        base: usize,
    ) -> Result<(), LabelRefusal> {
        let Some(times) = label.filter(|_| spec.label_clock.is_some()) else {
            return Ok(());
        };
        let features = &features.rows(base, rows.len());
        // A clock the policy refuses is `check_clock`'s to name.
        let Ok(Scheduled { plans, .. }) = self.schedule(
            spec,
            cfg,
            features,
            clock,
            session,
            weight,
            rows,
            base,
            None,
            false,
            &mut self.persisted.restart_fold.clone(),
            Vec::new(),
        ) else {
            return Ok(());
        };
        let bound = spec.max_held_rows.filter(|_| !spec.drops_oldest_held());
        let mut held: VecDeque<ClockValue> = self
            .persisted
            .pending
            .iter()
            .filter_map(|r| r.label)
            .collect();
        for plan in &plans {
            if plan.reset {
                held.clear();
            }
            if !plan.accept {
                continue;
            }
            // A row of weight 0 releases nothing and is held for nothing
            // (hard rule 9; review 2026-11-23, STRM-1).
            if plan.weightless() {
                continue;
            }
            let Some(now) = plan.clock else { continue };
            while held.front().is_some_and(|&l| !now.is_before(l)) {
                held.pop_front();
            }
            let Some(l) = times.at(plan.i) else { continue };
            if l.is_before(now) {
                return Err(LabelRefusal::Before {
                    row: rows[plan.ri],
                    label: l,
                    clock: now,
                });
            }
            let Some(max) = bound else { continue };
            let at = held.partition_point(|&h| !l.is_before(h));
            held.insert(at, l);
            if held.len() as u64 > max {
                return Err(LabelRefusal::Full {
                    row: rows[plan.ri],
                    held: max,
                });
            }
        }
        Ok(())
    }
}

/// A saved stream's held rows against `spec` on load (task 341): rows held
/// for their label times are released by them, and rows held under
/// `embargo` by the delay, so each spec reads its own kind; a stream under
/// `label_clock` keeps the clock of the labels it has learned.
pub(super) fn held_kind(spec: &Spec, p: &mut Persisted) -> Result<(), String> {
    let by_label = spec.label_clock.is_some();
    if p.pending.iter().any(|r| r.label.is_some() != by_label)
        || (p.label_learned.is_some() && !by_label)
    {
        // The specs were compared at load, so a kind of held row the spec
        // does not release is damage, not another spec.
        return Err(if by_label {
            "it is damaged, since it holds rows to learn after an embargo, but this spec sets \
             label_clock. Load an undamaged copy of the state file, or rebuild it from its input."
        } else {
            "it is damaged, since it holds rows to learn at their label_clock times, or keeps a \
             label_clock position, but this spec sets no label_clock. Load an undamaged copy of \
             the state file, or rebuild it from its input."
        }
        .into());
    }
    if by_label && p.label_learned.is_none() {
        p.label_learned = Some(Box::default());
    }
    Ok(())
}

#[cfg(test)]
mod prior_tests {
    use super::*;

    /// A held row keeps its features, then its own prior from the row's place
    /// in the chunk's column where there is one of the width the spec keeps,
    /// else NaNs of that width; one allocation of exactly their length.
    #[test]
    fn a_held_row_keeps_its_features_then_its_own_prior_or_nans() {
        let x0 = [1.0, 2.0, 3.0];
        let x1 = [10.0, 20.0, 30.0];
        let features = FeatureRows::from_columns(&[&x0, &x1], 3, None, false);
        let post: Vec<f64> = (0..12).map(|v| 100.0 + f64::from(v)).collect();
        let mut pending = HeldRows::default();
        // Run-local row 1 of a run starting at 1: the third row of the
        // column, at floats 6 to 9.
        // The run's rows in the chunk: run-local row `ri` is chunk row
        // `ri + 1`.
        let view = PriorView {
            width: 3,
            rows: &[1, 2, 3],
            pre: &[],
            post: &post,
            stale: &[],
        };
        let prior = Some(HeldPrior {
            view: Some(view),
            width: 3,
        });
        let xs = held_xs(&mut pending, &features, 2, prior, 1);
        assert_eq!(xs, vec![3.0, 30.0, 106.0, 107.0, 108.0]);
        assert_eq!(xs.capacity(), 5);
        // A column of another width than the spec keeps: NaNs.
        let narrow = PriorView { width: 2, ..view };
        let prior = Some(HeldPrior {
            view: Some(narrow),
            width: 3,
        });
        let xs = held_xs(&mut pending, &features, 2, prior, 1);
        assert_eq!(xs.len(), 5);
        assert_eq!(xs[..2], [3.0, 30.0]);
        assert!(xs[2..].iter().all(|v| v.is_nan()), "{xs:?}");
        // No column in the chunk, or a row past it: NaNs.
        for view in [None, Some(view)] {
            let prior = Some(HeldPrior { view, width: 3 });
            let ri = if view.is_some() { 40 } else { 1 };
            let xs = held_xs(&mut pending, &features, 0, prior, ri);
            assert_eq!(xs.len(), 5);
            assert_eq!(xs[..2], [1.0, 10.0]);
            assert!(xs[2..].iter().all(|v| v.is_nan()), "{xs:?}");
        }
        // No prior kept: the features alone.
        assert_eq!(
            held_xs(&mut pending, &features, 1, None, 0),
            vec![2.0, 20.0]
        );
    }

    /// The held prior exists where the spec keeps one and not otherwise.
    #[test]
    fn a_spec_keeps_a_held_prior_only_with_a_column_prior() {
        let make = |model: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "s", "model": {model}, "targets": ["y"],
                    "features": ["x0", "x1"], "clock": "t", "half_life": 20.0,
                    "gap_cap": 50.0, "embargo": 3.0}}"#
            ))
            .unwrap()
        };
        let plain = make(r#"{"type": "ewridge"}"#);
        assert!(HeldPrior::of(&plain, None).is_none());
        let prior = make(r#"{"type": "ewridge", "coef_prior": "pc", "prior_weight": 3.0}"#);
        let held = HeldPrior::of(&prior, None).unwrap();
        assert_eq!(held.width, 3);
        assert!(held.view.is_none());
    }
}

#[cfg(test)]
#[path = "label_delay_held_tests.rs"]
mod held_tests;

#[cfg(test)]
#[path = "label_delay_break_tests.rs"]
mod break_tests;
