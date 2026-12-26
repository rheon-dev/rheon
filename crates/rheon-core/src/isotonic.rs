//! `Isotonic`: isotonic regression of each target on one feature, kept
//! online. The bank's `isotonic` kind: the monotone calibrator.
//!
//! For target `t`, the rows learned so far `(x_i, y_i, w_i)` (the window's,
//! under a window), each weight times its decay `d_i` (1 without a decay):
//!
//! ```text
//! f_t = argmin_f  sum_i w_i d_i (y_i - f(x_i))^2   subject to  f non-decreasing
//!                                                  (non-increasing if not increasing)
//! f_t <- clip(f_t, y_min, y_max)
//! pred_t(x) = f_t interpolated linearly between the distinct x it was fitted at,
//!             read before the row is learned (out of sample)
//! ```
//!
//! The fit is scikit-learn's `IsotonicRegression` with `sample_weight = w_i
//! d_i` on the same rows, within the rounding of its sums: ties in `x`
//! pooled as scikit-learn pools them (`W = sum w`, `S = sum w y`, value
//! `S / W`), pool-adjacent-violators over the distinct `x`, the clip, and
//! `numpy.interp`'s rules between the two neighbours of the row's `x`
//! ([`fit`]). A block of the fit is valued `(sum S) / (sum W)` over its
//! points, where scipy sums each merge's value times its weight: the two
//! part by a few ulps where blocks merge. Outside the range of the learned
//! `x` the prediction is NaN under [`OutOfBounds::Nan`] and the end value
//! under [`OutOfBounds::Clip`]; one distinct `x` predicts its value
//! everywhere; before any row, NaN. A row of weight 0 is no row.
//!
//! **The state.** Without a window, a target keeps its distinct `x`, each
//! with its pooled weight `W` and sum `S = sum w y`, ties added as they
//! arrive. Under a window (`window_rows`, the last rows of positive weight,
//! or `window_clock`, the rows of the last span of the clock under
//! `closed`) each row is held, sorted by `(x, y)` with the older first
//! among equals, and a row leaving takes itself out; the distinct `x` are
//! pooled from their rows in scikit-learn's order.
//!
//! **The fit is repaired, not refitted** ([`blocks`]). Pool-adjacent-
//! violators merges only blocks whose own points are out of order, so a
//! change at one `x` leaves every other block of the fit a block of the new
//! one: a row added, or leaving, runs pool-adjacent-violators again over
//! the points of the block holding its `x`, and merges the pieces outward
//! with the blocks beside them while they are out of order. A row costs
//! the points of the blocks it touches, a binary search and the move of
//! the sorted rows past its `x`, where a refit costs every point. A block's
//! sums are formed from its points whenever it is formed, so the fit a
//! restore forms in full is the fit the rows were repaired to.
//!
//! **A decay** (`Halflife` or `Lam`, with or without a window) weighs a row
//! learned at clock `T_i` by `d_i = decay.factor(T - T_i)` at clock `T`. The
//! fit does not move when every weight is scaled alike, so a row is kept
//! at `w_i / decay.factor(T_i - T0)`, from an origin `T0` that moves to the
//! row's clock (every kept weight scaled down with it) once that factor
//! passes `2^128`; a kept weight that falls below the smallest normal
//! double, a thousand half-lives on, is no weight. The factor is `libm`'s
//! `exp2` or `pow` ([`Decay::portable_factor`]), because block weights feed
//! discrete pool-adjacent-violators (`<=`) block merges and rebase thresholds
//! whose knot count must agree across platforms.
//!
//! **`n_eff`** (hard rule 8) is the weight before the row's update and its
//! decay, `w_sum <- f w_sum + w`, the window's under a window; each target
//! keeps its own over the rows it was present on.
//!
//! **The bound.** The distinct `x` without a window, and the rows inside a
//! `window_clock`, are the data's to number, so the bytes are checked as
//! the rows go in: the first row to take the state past half of
//! `max_state_bytes` is said, and a row that would take it past the cap is
//! not learned, nor any after it. A `window_rows` window's bytes are fixed
//! by the settings and checked at the call.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place, check_max_state_bytes};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, WindowClosed};

mod blocks;
mod exact;
pub(crate) mod fit;

use blocks::{Blocks, Piece, Rows};

/// What the fit reads at an `x` beyond the range of the learned `x`:
/// scikit-learn's `out_of_bounds`, less `"raise"`, which a stream cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutOfBounds {
    /// NaN, scikit-learn's default: the rows do not reach the row's `x`.
    #[default]
    Nan,
    /// The value at the nearer end of the range.
    Clip,
}

/// The kept weight's scale past which the origin moves: `2^128`.
const REBASE_AT: f64 = 3.402_823_669_209_385e38;

/// The bytes a distinct `x` takes a target without a window: its `x`, its
/// weight and its sum, and its place in the fit (`x` and value).
pub const ISOTONIC_POINT_BYTES: u64 = 40;

/// The bytes a held row takes a target present under a window: its `x`,
/// `y` and weight, and its place in the fit.
pub const ISOTONIC_ROW_BYTES: u64 = 40;

/// The settings of an [`Isotonic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotonicCfg {
    /// One fit per target column, each on the one feature.
    pub n_targets: usize,
    /// Non-decreasing (`true`, scikit-learn's default) or non-increasing.
    pub increasing: bool,
    /// The fit is clipped below at this value.
    pub y_min: Option<f64>,
    /// The fit is clipped above at this value.
    pub y_max: Option<f64>,
    /// What the fit reads beyond the learned `x`.
    pub out_of_bounds: OutOfBounds,
    /// A target's prediction is withheld while its weight is below this.
    pub min_weight: f64,
    /// Keep the last this many rows of positive weight alone.
    pub window_rows: Option<usize>,
    /// Keep the rows of the last this many clock units alone.
    pub window_clock: Option<f64>,
    /// Which edge of `window_clock` holds a row exactly that old.
    pub closed: WindowClosed,
    /// The decay on the model's clock: `Halflife(inf)` (none) by default.
    pub decay: Decay,
    /// The bytes a group's state may hold; `None` is 256 KB.
    pub max_state_bytes: Option<u64>,
}

impl IsotonicCfg {
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    fn windowed(&self) -> bool {
        self.window_rows.is_some() || self.window_clock.is_some()
    }

    /// Whether the decay forgets at all: a finite half-life, or `lam`
    /// below 1.
    pub fn decays(&self) -> bool {
        match self.decay {
            Decay::Halflife(h) => h.is_finite(),
            Decay::Lam(l) => l < 1.0,
        }
    }

    /// The lower and upper clip, `-inf` and `inf` where none is given.
    fn clip(&self) -> (f64, f64) {
        (
            self.y_min.unwrap_or(f64::NEG_INFINITY),
            self.y_max.unwrap_or(f64::INFINITY),
        )
    }

    /// The bytes a ring row takes: its `x`, its weight, a `y` a target, and
    /// a stamp under a clock window.
    fn ring_row_bytes(&self) -> u64 {
        let stamp = if self.window_clock.is_some() {
            std::mem::size_of::<Stamp>() as u64
        } else {
            0
        };
        16 + 8 * self.n_targets as u64 + stamp
    }

    /// The bytes a held row takes at most: its ring row and an entry in
    /// every target.
    fn held_row_bytes(&self) -> u64 {
        self.ring_row_bytes() + self.n_targets as u64 * ISOTONIC_ROW_BYTES
    }

    /// The bytes the settings fix: the header, a target's own, and a row
    /// window at its fullest.
    pub fn fixed_bytes(&self) -> u64 {
        // Saturating: a row count whose bytes pass `u64` is past every cap
        // (review 584, X3-4), where a wrap read it as a few bytes.
        (std::mem::size_of::<Isotonic>() as u64)
            .saturating_add(
                (self.n_targets as u64).saturating_mul(std::mem::size_of::<Target>() as u64),
            )
            .saturating_add(
                self.window_rows
                    .map_or(0, |n| (n as u64).saturating_mul(self.held_row_bytes())),
            )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_targets == 0 {
            return Err(
                "isotonic: it needs at least one target, a column it fits as a monotone \
                 function of the feature. Name the column in targets."
                    .into(),
            );
        }
        for (name, v) in [("y_min", self.y_min), ("y_max", self.y_max)] {
            if let Some(v) = v
                && !crate::model::usable(v)
            {
                return Err(format!(
                    "isotonic: {name} must be a finite number, but it is {v}. Give the bound \
                     the fit is clipped to, or leave it out for none."
                ));
            }
        }
        if let (Some(lo), Some(hi)) = (self.y_min, self.y_max)
            && lo > hi
        {
            return Err(format!(
                "isotonic: y_min ({lo}) is above y_max ({hi}), so no value lies between them. \
                 Give y_min at most y_max."
            ));
        }
        crate::model::check_min_weight("isotonic", self.min_weight)?;
        self.decay.check().map_err(|e| format!("isotonic: {e}"))?;
        if self.window_rows.is_some() && self.window_clock.is_some() {
            return Err(
                "isotonic: window_rows and window_size are each a window, and only one can \
                 decide which rows are fitted. Give window_rows or window_size, not both."
                    .into(),
            );
        }
        if self.closed == WindowClosed::Both && self.window_clock.is_none() {
            return Err(
                "isotonic: closed = \"both\" names the edge of window_size, which is not \
                 given. Give window_size, or leave closed out."
                    .into(),
            );
        }
        if self.window_rows == Some(0) {
            return Err(
                "isotonic: window_rows must be at least 1, but it is 0. Give the number of \
                 rows the window keeps."
                    .into(),
            );
        }
        if let Some(d) = self.window_clock
            && !(d > 0.0 && d.is_finite())
        {
            return Err(format!(
                "isotonic: window_size must be above 0 and finite, but it is {d}. Give the \
                 span of the clock the window keeps."
            ));
        }
        check_max_state_bytes("isotonic", self.max_state_bytes)?;
        let (most, cap) = (self.fixed_bytes(), self.cap());
        if most > cap {
            let raise = format!(", or {}", crate::cap_words::raise_at_least_clause(most));
            return Err(format!(
                "isotonic: a group's {} fits and their window may hold {most} bytes, past \
                 {cap_w0}. Shorten window_rows, or fit fewer targets in this \
                 spec{raise}.",
                self.n_targets,
                cap_w0 = crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }
}

/// One target's rows and its fit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Target {
    /// Without a window, the distinct `x` in increasing order; under a
    /// window, each held row's `x`, the rows sorted by `(x, y)`, the older
    /// first among equals.
    x: Vec<f64>,
    /// Each one's kept weight (scaled from the origin under a decay).
    w: Vec<f64>,
    /// Without a window, each distinct `x`'s sum `S = sum w y` of kept
    /// weights; under a window, each row's `y`.
    v: Vec<f64>,
    /// The target's weight, `n_eff` over the rows it was present on.
    weight: f64,
    /// The fit as its blocks over the rows, repaired where a row changes
    /// it ([`blocks`]). Never state: formed from the rows on a restore.
    #[serde(skip)]
    blocks: Blocks,
    /// Under a window that holds a row whose kept weight has fallen to 0
    /// (a row scikit-learn drops): the fit formed in full, its distinct
    /// `x` and its values there, read in place of the blocks. Never state.
    #[serde(skip)]
    full: Option<(Vec<f64>, Vec<f64>)>,
}

/// What a target's fit is formed under: rows or points, the direction,
/// the clip.
#[derive(Debug, Clone, Copy)]
struct Form {
    windowed: bool,
    increasing: bool,
    lo: f64,
    hi: f64,
}

/// A change to a target's rows, at a row.
#[derive(Debug, Clone, Copy)]
enum Edit {
    Inserted(usize),
    Removed(usize),
    Changed(usize),
}

impl Target {
    /// The fit formed in full from the rows.
    fn rebuild(&mut self, f: Form, s: &mut Scratch) {
        if f.windowed && self.w.iter().any(|&w| w <= 0.0) {
            let (mut fx, mut fy) = (Vec::new(), Vec::new());
            s.w.clear();
            fit::pool_rows(&self.x, &self.v, &self.w, &mut fx, &mut fy, &mut s.w);
            fit::isotonic(&mut fy, &mut s.w, &mut s.r, f.increasing, f.lo, f.hi);
            s.w.clear();
            s.r.clear();
            self.blocks.clear();
            self.full = Some((fx, fy));
            return;
        }
        self.full = None;
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: f.windowed,
        };
        self.blocks.rebuild(&rows, f.increasing, &mut s.stack);
    }

    /// The fit repaired after `edit` to the rows.
    fn edited(&mut self, edit: Edit, f: Form, s: &mut Scratch) {
        if self.full.is_some() {
            return self.rebuild(f, s);
        }
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: f.windowed,
        };
        let b = &mut self.blocks;
        match edit {
            Edit::Inserted(i) => b.inserted(&rows, f.increasing, i, &mut s.stack),
            Edit::Removed(i) => b.removed(&rows, f.increasing, i, &mut s.stack),
            Edit::Changed(i) => b.changed(&rows, f.increasing, i, &mut s.stack),
        }
    }

    /// The fit read at `x`.
    fn read(&self, x: f64, oob: OutOfBounds, f: Form) -> f64 {
        match &self.full {
            Some((fx, fy)) => fit::interp(fx, fy, x, oob),
            None => self.blocks.read(&self.x, x, oob, f.lo, f.hi),
        }
    }

    /// The first and last distinct `x` the fit holds; `None` before any.
    fn span(&self) -> Option<(f64, f64)> {
        let xs = self.full.as_ref().map_or(&self.x, |(fx, _)| fx);
        Some((*xs.first()?, *xs.last()?))
    }
}

/// A window's rows, oldest first: each row's `x`, its kept weight, a `y` a
/// target (NaN where the target was absent), and under a clock window its
/// stamp.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Ring {
    x: VecDeque<f64>,
    w: VecDeque<f64>,
    y: VecDeque<f64>,
    stamp: VecDeque<Stamp>,
}

impl Ring {
    /// Target `j`'s rows, of `m`, as `(x, y, w)`: sorted by `(x, y)` with
    /// the older first among equals.
    fn sorted(&self, m: usize, j: usize) -> Vec<(f64, f64, f64)> {
        let mut rows: Vec<(f64, f64, f64)> = (0..self.x.len())
            .filter(|&i| !self.y[i * m + j].is_nan())
            .map(|i| (self.x[i], self.y[i * m + j], self.w[i]))
            .collect();
        rows.sort_by(|a, b| {
            (a.0, a.1)
                .partial_cmp(&(b.0, b.1))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows
    }
}

/// Where the clock stands: the one span clock ([`Place`]), whose summed
/// clock is the decay's, and the decay's origin on it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Clock {
    /// The place a clock window keys its rows by; its summed clock `own`
    /// is the decay's.
    place: Place,
    /// The decay's origin on `own`: a row is kept at its weight over
    /// `decay.factor(own - origin)`.
    origin: f64,
}

impl Clock {
    fn own(&self) -> f64 {
        self.place.own()
    }
}

/// Scratch for a fit: the blocks a repair forms, and a fit in full's
/// weights and scipy's block bounds.
#[derive(Debug, Clone, Default)]
struct Scratch {
    stack: Vec<Piece>,
    w: Vec<f64>,
    r: Vec<usize>,
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Isotonic regression of each target on one feature (the module's
/// equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Isotonic {
    pub(crate) cfg: IsotonicCfg,
    targets: Vec<Target>,
    /// Every learned row's weight (the window's under a window): `n_eff`.
    w_sum: f64,
    ring: Option<Ring>,
    clock: Clock,
    /// The bytes a row would have taken the state to, past the cap: from
    /// then on no row is learned.
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    warned: bool,
    /// A warning raised and not yet taken; scratch. Never state.
    #[serde(skip)]
    warning: Option<u64>,
    #[serde(skip)]
    scratch: Scratch,
}

impl Isotonic {
    pub fn new(cfg: IsotonicCfg) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            targets: vec![Target::default(); cfg.n_targets],
            w_sum: 0.0,
            ring: cfg.windowed().then(Ring::default),
            clock: Clock::default(),
            over: None,
            warned: false,
            warning: None,
            scratch: Scratch::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &IsotonicCfg {
        &self.cfg
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn merge_parts(&self) -> Result<(f64, Vec<(&[f64], &[f64], &[f64], f64)>), String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "isotonic: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        if self.cfg.windowed() || self.ring.is_some() {
            return Err(
                "isotonic: cannot shard-merge windowed states. Leave out window_size and \
                 window_rows."
                    .into(),
            );
        }
        if self.over.is_some() {
            return Err(
                "isotonic: cannot shard-merge a state already over its state cap. Raise \
                 max_state_bytes before fitting."
                    .into(),
            );
        }
        let targets = self
            .targets
            .iter()
            .map(|t| (t.x.as_slice(), t.w.as_slice(), t.v.as_slice(), t.weight))
            .collect();
        Ok((self.w_sum, targets))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn from_merged(
        template: &Self,
        w_sum: f64,
        targets: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>,
    ) -> Result<Self, String> {
        let mut out = Self::new(template.cfg.clone()).expect("template cfg is valid");
        let total_pts: u64 = targets.iter().map(|t| t.0.len() as u64).sum();
        let bytes = total_pts.saturating_mul(ISOTONIC_POINT_BYTES);
        let cap = out.cfg.cap();
        if bytes > cap {
            return Err(format!(
                "isotonic: merged distinct feature values hold {bytes} bytes, past \
                 max_state_bytes {cap}. Raise max_state_bytes or round features upstream."
            ));
        }
        out.w_sum = w_sum;
        for (dst, (x, w, v, weight)) in out.targets.iter_mut().zip(targets) {
            dst.x = x;
            dst.w = w;
            dst.v = v;
            dst.weight = weight;
        }
        out.rebuild_all();
        Ok(out)
    }

    /// Every learned row's weight (the window's under a window): `n_eff`.
    pub fn n_eff(&self) -> f64 {
        self.at_handed().map_or(self.w_sum, |at| at.w_sum)
    }

    /// The window as it stands at the stamp handed for the next row, where
    /// rows have left it by then: what an accessor read between the hand
    /// and the step reads (hard rule 8: the weight a row reports is the
    /// weight of the rows its read sees). `None` where nothing has left.
    fn at_handed(&self) -> Option<Self> {
        let s = self
            .clock
            .place
            .handed()
            .filter(|&s| self.oldest_has_left(s))?;
        #[cfg(test)]
        TRIMMED_COPIES.with(|c| c.set(c.get() + 1));
        let mut at = self.clone();
        at.trim(s);
        Some(at)
    }

    /// Target `j`'s weight over the rows it was present on.
    pub fn target_weight(&self, j: usize) -> f64 {
        self.targets[j].weight
    }

    /// Target `j`'s fit: its distinct `x` and the fitted values there.
    pub fn fit(&self, j: usize) -> (Vec<f64>, Vec<f64>) {
        let t = &self.targets[j];
        match &t.full {
            Some((fx, fy)) => (fx.clone(), fy.clone()),
            None => {
                let f = self.form();
                t.blocks.points(&t.x, f.lo, f.hi)
            }
        }
    }

    /// What the fits are formed under.
    fn form(&self) -> Form {
        let (lo, hi) = self.cfg.clip();
        Form {
            windowed: self.ring.is_some(),
            increasing: self.cfg.increasing,
            lo,
            hi,
        }
    }

    /// Every target's fit formed in full.
    fn rebuild_all(&mut self) {
        let f = self.form();
        for t in &mut self.targets {
            t.rebuild(f, &mut self.scratch);
        }
    }

    /// The distinct `x` (no window) or the rows (a window) target `j`
    /// holds.
    pub fn held(&self, j: usize) -> usize {
        self.targets[j].x.len()
    }

    /// The rows a window holds now; 0 without one.
    pub fn window_len(&self) -> usize {
        self.ring.as_ref().map_or(0, |r| r.x.len())
    }

    /// Whether the next row at `x` reads some target as beyond the rows
    /// that identify its fit: no row yet, or `x` outside the learned range
    /// under [`OutOfBounds::Nan`].
    pub fn beyond_sample(&self, x: f64) -> bool {
        self.targets.iter().any(|t| match t.span() {
            None => true,
            Some((a, b)) if a == b => false,
            Some((a, b)) => self.cfg.out_of_bounds == OutOfBounds::Nan && (x < a || x > b),
        })
    }

    /// The bytes the state holds now.
    pub fn bytes(&self) -> u64 {
        self.cfg.fixed_bytes() + self.held_bytes()
    }

    /// The bytes the data sizes: the distinct `x` without a window, the
    /// rows of a clock window. A row window's are fixed.
    fn held_bytes(&self) -> u64 {
        if self.cfg.window_rows.is_some() {
            return 0;
        }
        let entries: u64 = self.targets.iter().map(|t| t.x.len() as u64).sum();
        match &self.ring {
            Some(r) => r.x.len() as u64 * self.cfg.ring_row_bytes() + entries * ISOTONIC_ROW_BYTES,
            None => entries * ISOTONIC_POINT_BYTES,
        }
    }

    /// The bytes the state would hold with a row at `x` of targets `y`
    /// added.
    fn bytes_with(&self, x: f64, y: &[Option<f64>]) -> u64 {
        let present = || self.targets.iter().zip(y).filter(|(_, v)| v.is_some());
        let grow = match (&self.ring, self.cfg.window_rows) {
            (_, Some(_)) => 0,
            (Some(_), None) => {
                self.cfg.ring_row_bytes() + present().count() as u64 * ISOTONIC_ROW_BYTES
            }
            (None, None) => {
                present().filter(|(t, _)| !holds(&t.x, x)).count() as u64 * ISOTONIC_POINT_BYTES
            }
        };
        self.bytes() + grow
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Each target's fit read at `x`, withheld where its weight is short of
    /// `min_weight`.
    fn read_into(&self, x: f64, out: &mut Step) {
        self.read_into_at(x, self.cfg.min_weight, out);
    }

    /// Each target's fit read at `x`, withheld where its weight is short of
    /// `floor`.
    fn read_into_at(&self, x: f64, floor: f64, out: &mut Step) {
        out.pred.clear();
        let f = self.form();
        out.pred.extend(self.targets.iter().map(|t| {
            if t.weight >= floor {
                t.read(x, self.cfg.out_of_bounds, f)
            } else {
                f64::NAN
            }
        }));
        out.n_eff = self.w_sum;
        out.extra = None;
        // The weights the read gated on: a clock window's at the row's
        // stamp, the rows that have left by then out (hard rule 8).
        out.target_n_eff.clear();
        out.target_n_eff
            .extend(self.targets.iter().map(|t| t.weight));
    }

    /// The row's own step of `d_clock`: the weights decay by its factor and
    /// the clock moves on, to the row's place ([`Place::step`]). Nothing but
    /// the clock without a decay.
    fn advance(&mut self, d_clock: f64) {
        self.clock.place.step(d_clock);
        if !self.cfg.decays() {
            return;
        }
        let f = self.cfg.decay.portable_factor(d_clock);
        self.w_sum *= f;
        for t in &mut self.targets {
            t.weight *= f;
        }
    }

    /// The scale a row learned now is kept at: `1 / decay.factor(own -
    /// origin)`, after moving the origin to now where it would pass
    /// [`REBASE_AT`]; 1 without a decay.
    fn scale_now(&mut self) -> f64 {
        if !self.cfg.decays() {
            return 1.0;
        }
        let scale = self
            .cfg
            .decay
            .portable_factor(self.clock.origin - self.clock.own());
        if scale <= REBASE_AT {
            return scale;
        }
        let down = self
            .cfg
            .decay
            .portable_factor(self.clock.own() - self.clock.origin);
        self.clock.origin = self.clock.own();
        let windowed = self.ring.is_some();
        for t in &mut self.targets {
            for w in &mut t.w {
                *w *= down;
            }
            if !windowed {
                for s in &mut t.v {
                    *s *= down;
                }
                // A weight past the smallest normal double is no weight.
                let mut i = 0;
                while i < t.x.len() {
                    if t.w[i] < f64::MIN_POSITIVE {
                        t.x.remove(i);
                        t.w.remove(i);
                        t.v.remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
        }
        if let Some(r) = self.ring.as_mut() {
            for w in &mut r.w {
                *w *= down;
            }
        }
        // Every weight scaled alike moves no fit but its last bits: each
        // is formed again, as a restore would form it.
        self.rebuild_all();
        1.0
    }

    /// Whether the oldest row of a clock window has left at `now`.
    fn oldest_has_left(&self, now: Stamp) -> bool {
        let Some(span) = self.cfg.window_clock else {
            return false;
        };
        self.ring
            .as_ref()
            .and_then(|r| r.stamp.front())
            .is_some_and(|&s| self.cfg.closed.has_left(now, s, span))
    }

    /// Take the oldest row out of the window and its targets, the weights
    /// read at the clock as it stands, each target's fit repaired.
    fn pop_oldest(&mut self) {
        let m = self.cfg.n_targets;
        let f = self.form();
        let ring = self.ring.as_mut().expect("windowed");
        let Some(x) = ring.x.pop_front() else {
            return;
        };
        let kept = ring.w.pop_front().expect("a weight a row");
        ring.stamp.pop_front();
        let empty = ring.x.is_empty();
        let w = if self.cfg.decays() {
            kept * self
                .cfg
                .decay
                .portable_factor(self.clock.own() - self.clock.origin)
        } else {
            kept
        };
        for (t, &y) in self.targets.iter_mut().zip(&ring.y) {
            if y.is_nan() {
                continue;
            }
            // The oldest of the rows equal to it in `(x, y)` is the first.
            let i = lower_bound(&t.x, &t.v, x, y);
            assert!(
                t.x.get(i) == Some(&x) && t.v.get(i) == Some(&y),
                "a held row is in its target's rows"
            );
            t.x.remove(i);
            t.w.remove(i);
            t.v.remove(i);
            t.edited(Edit::Removed(i), f, &mut self.scratch);
            t.weight = if t.x.is_empty() {
                0.0
            } else {
                (t.weight - w).max(0.0)
            };
        }
        ring.y.drain(..m);
        self.w_sum = if empty {
            0.0
        } else {
            (self.w_sum - w).max(0.0)
        };
    }

    /// Drop a clock window's rows that have left at `now`.
    fn trim(&mut self, now: Stamp) {
        while self.oldest_has_left(now) {
            self.pop_oldest();
        }
    }

    /// The read for a row at `key` that learns nothing: from the window as
    /// it would stand at the row, gated on `floor`.
    fn read_ahead(&self, key: Stamp, x: f64, floor: f64, out: &mut Step) {
        if self.oldest_has_left(key) {
            let mut at = self.clone();
            at.trim(key);
            at.read_into_at(x, floor, out);
            return;
        }
        self.read_into_at(x, floor, out);
    }

    /// [`OnlineModel::predict`] for a row whose place on the clock the
    /// caller knows, `stamp`, as [`OnlineModel::stamp_next`] hands a
    /// step's, on every clock (the row clock's stamp is the stream's row
    /// number). Without a clock window the stamp is not read.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        self.predict_with_floor_at(x, d_clock, stamp, self.cfg.min_weight)
    }

    /// [`OnlineModel::predict_with_floor`] for a row whose place on the
    /// clock the caller knows, `stamp`.
    pub fn predict_with_floor_at(&self, x: &[f64], d_clock: f64, stamp: Stamp, floor: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_ahead(stamp, x[0], floor, &mut out);
        out
    }

    /// Each target's weights under a clock window read again from the
    /// ring, where its rows are the ring's. 2.2.0 and earlier put a late row
    /// after the younger rows equal to it in `(x, y)`, and so took a younger
    /// row's weight out when the older left; the ring has each row's own.
    fn weights_from_ring(&mut self) {
        let m = self.cfg.n_targets;
        let Some(r) = self
            .ring
            .as_ref()
            .filter(|_| self.cfg.window_clock.is_some())
        else {
            return;
        };
        if r.w.len() != r.x.len() || r.y.len() != r.x.len() * m {
            return;
        }
        for (j, t) in self.targets.iter_mut().enumerate().take(m) {
            let rows = r.sorted(m, j);
            let same = rows.len() == t.x.len()
                && t.x.len() == t.v.len()
                && t.x.len() == t.w.len()
                && rows
                    .iter()
                    .zip(t.x.iter().zip(&t.v))
                    .all(|(row, (x, v))| row.0 == *x && row.1 == *v);
            if same {
                for (i, (x, y, w)) in rows.into_iter().enumerate() {
                    (t.x[i], t.v[i], t.w[i]) = (x, y, w);
                }
            }
        }
    }

    /// Whether a restored state has the shape [`Self::new`] gives it.
    fn has_shape(&self) -> bool {
        let m = self.cfg.n_targets;
        let windowed = self.cfg.windowed();
        let finite_pos = |w: &f64| w.is_finite() && *w >= 0.0;
        let targets = self.targets.len() == m
            && self.targets.iter().all(|t| {
                let n = t.x.len();
                t.w.len() == n
                    && t.v.len() == n
                    && finite_pos(&t.weight)
                    && t.w.iter().all(finite_pos)
                    && t.x.iter().chain(&t.v).all(|v| v.is_finite())
                    && if windowed {
                        (1..n).all(|i| (t.x[i - 1], t.v[i - 1]) <= (t.x[i], t.v[i]))
                    } else {
                        (1..n).all(|i| t.x[i - 1] < t.x[i])
                    }
            });
        let ring = match &self.ring {
            None => !windowed,
            Some(r) => {
                let n = r.x.len();
                let held = |j: usize| (0..n).filter(|&i| !r.y[i * m + j].is_nan()).count();
                windowed
                    && self.targets.len() == m
                    && r.w.len() == n
                    && r.y.len() == n * m
                    && r.stamp.len()
                        == if self.cfg.window_clock.is_some() {
                            n
                        } else {
                            0
                        }
                    && self.cfg.window_rows.is_none_or(|cap| n <= cap)
                    && r.x.iter().all(|v| v.is_finite())
                    && r.w.iter().all(finite_pos)
                    && r.y.iter().all(|v| v.is_nan() || v.is_finite())
                    && (0..m).all(|j| held(j) == self.targets[j].x.len())
                    && (0..m).all(|j| {
                        // Each target's rows are the ring's.
                        let rows = r.sorted(m, j);
                        let t = &self.targets[j];
                        rows.iter().enumerate().all(|(i, &(x, y, w))| {
                            t.x[i].to_bits() == x.to_bits()
                                && t.v[i].to_bits() == y.to_bits()
                                && t.w[i].to_bits() == w.to_bits()
                        })
                    })
            }
        };
        targets
            && ring
            && finite_pos(&self.w_sum)
            && self.clock.own().is_finite()
            && self.clock.origin.is_finite()
    }
}

/// Whether the distinct `x` (increasing) hold one equal to `x`.
fn holds(xs: &[f64], x: f64) -> bool {
    xs.get(xs.partition_point(|p| *p < x)) == Some(&x)
}

/// The first place in rows sorted by `(x, y)` that is not below `(x, y)`.
fn lower_bound(xs: &[f64], ys: &[f64], x: f64, y: f64) -> usize {
    let (mut lo, mut hi) = (0, xs.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (xs[mid], ys[mid]) < (x, y) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The first place in rows sorted by `(x, y)` that is above `(x, y)`: a
/// new row goes after the rows equal to it and older, so the older stays
/// first.
fn upper_bound(xs: &[f64], ys: &[f64], x: f64, y: f64) -> usize {
    let (mut lo, mut hi) = (0, xs.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (xs[mid], ys[mid]) <= (x, y) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

impl OnlineModel for Isotonic {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a fit read outside the range of the rows learned, or before any, the only null it writes past its floor.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::NotIdentified);
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A value or a weight that is not usable, by the rule every model
        // keeps: such a target is absent, and such a feature or weight
        // learns nothing.
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let x0 = x[0];
        let key = self.clock.place.peek(d_clock);
        if self.over.is_some() {
            self.clock.place.discard_next();
            self.read_ahead(key, x0, self.cfg.min_weight, out);
            return;
        }
        // A weight below the smallest normal double is a weight of 0: what
        // it would teach is below a double's resolution beside any normal
        // weight, and its `y w` would round in the subnormal range.
        if weight < f64::MIN_POSITIVE {
            // Counts in no clock (hard rule 9): read from the window as it
            // would stand at the row, and nothing kept but where it stood.
            // Handed to the model directly, under a decay it decays the
            // weights, which advances its clock and learns nothing.
            self.read_ahead(key, x0, self.cfg.min_weight, out);
            self.advance(d_clock);
            return;
        }
        let m = self.cfg.n_targets;
        let cap = self.cfg.cap();
        if self.cfg.window_rows.is_none() {
            let drop_bytes = match (&self.ring, self.cfg.window_clock) {
                (Some(r), Some(span)) => {
                    let drop_rows = r
                        .stamp
                        .iter()
                        .take_while(|&&s| self.cfg.closed.has_left(key, s, span))
                        .count();
                    let drop_entries =
                        r.y.iter()
                            .take(drop_rows * m)
                            .filter(|v| !v.is_nan())
                            .count();
                    drop_rows as u64 * self.cfg.ring_row_bytes()
                        + drop_entries as u64 * ISOTONIC_ROW_BYTES
                }
                _ => 0,
            };
            let bytes = self.bytes_with(x0, y) - drop_bytes;
            if !self.held_cap().admit(bytes, cap) {
                self.clock.place.discard_next();
                self.read_ahead(key, x0, self.cfg.min_weight, out);
                return;
            }
        }
        // The rows out of a clock window by now leave before the row is
        // read, and `n_eff` is the weight of the rows it reads (hard rule 8).
        self.trim(key);
        self.read_into(x0, out);
        // The row's own decay, after its read (hard rule 8: `n_eff` before
        // it), then the row.
        self.advance(d_clock);
        let scale = self.scale_now();
        let kept = weight * scale;
        let f = self.form();
        // Where the row goes in the ring. In stamp order: a row learned
        // after younger ones (PLAN 670) goes among them, and leaves the
        // window by its own time.
        let at = self.ring.as_ref().map_or(0, |r| {
            if self.cfg.window_clock.is_some() {
                crate::window::stamp_slot(&r.stamp, key)
            } else {
                r.x.len()
            }
        });
        for (j, yj) in y.iter().enumerate().take(m) {
            let Some(yj) = *yj else { continue };
            let t = &mut self.targets[j];
            let edit = if let Some(r) = &self.ring {
                // Before the younger rows equal to it: the window takes the
                // first of the equal ones out as its oldest.
                let younger = (at..r.x.len())
                    .filter(|&i| r.x[i] == x0 && r.y[i * m + j] == yj)
                    .count();
                let i = upper_bound(&t.x, &t.v, x0, yj) - younger;
                t.x.insert(i, x0);
                t.w.insert(i, kept);
                t.v.insert(i, yj);
                Edit::Inserted(i)
            } else {
                let i = t.x.partition_point(|p| *p < x0);
                match t.x.get(i) {
                    Some(&p) if p == x0 => {
                        t.w[i] += kept;
                        t.v[i] += yj * kept;
                        Edit::Changed(i)
                    }
                    _ => {
                        t.x.insert(i, x0);
                        t.w.insert(i, 0.0 + kept);
                        t.v.insert(i, 0.0 + yj * kept);
                        Edit::Inserted(i)
                    }
                }
            };
            t.edited(edit, f, &mut self.scratch);
            t.weight += weight;
        }
        self.w_sum += weight;
        if let Some(ring) = self.ring.as_mut() {
            crate::window::insert_run(&mut ring.x, at, [x0]);
            crate::window::insert_run(&mut ring.w, at, [kept]);
            let ys = (0..m).map(|j| y.get(j).copied().flatten().unwrap_or(f64::NAN));
            crate::window::insert_run(&mut ring.y, at * m, ys);
            if self.cfg.window_clock.is_some() {
                crate::window::insert_run(&mut ring.stamp, at, [key]);
            }
            if self.cfg.window_rows.is_some_and(|cap| ring.x.len() > cap) {
                self.pop_oldest();
            }
        }
        if self.cfg.window_rows.is_none() {
            let bytes = self.bytes();
            self.held_cap().note(bytes, cap);
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        let key = self.clock.place.peek(d_clock);
        self.read_ahead(key, x[0], self.cfg.min_weight, &mut out);
        out
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    /// A clock window keys its rows by the stamp handed, on every clock.
    fn stamp_next(&mut self, stamp: Stamp) {
        if self.cfg.window_clock.is_some() {
            self.clock.place.hand(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg
            .window_rows
            .is_none()
            .then(|| (self.bytes(), self.cfg.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        // A row adds a ring row, or a distinct point a target present.
        self.cfg.window_rows.is_none().then(|| match &self.ring {
            Some(_) => self.cfg.held_row_bytes(),
            None => self.cfg.n_targets as u64 * ISOTONIC_POINT_BYTES,
        })
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        self.ring.as_ref()?;
        self.cfg.window_clock.map(|span| crate::ClockSpanBound {
            span,
            span_ns: None,
            inclusive: self.cfg.closed == WindowClosed::Both,
            clears_on_gap: false,
        })
    }

    /// Every path of a row writes the weights its read gated on
    /// ([`Isotonic::read_into_at`]), or a refusal writes the whole `Step`,
    /// so the weights before the row, which a clock window's read of the
    /// handed stamp forms from a trimmed copy of the model, are never read.
    #[inline]
    fn row_writes_weights(&self) -> bool {
        true
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        let at = self.at_handed();
        out.extend(at.as_ref().unwrap_or(self).targets.iter().map(|t| t.weight));
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::Isotonic(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Isotonic(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("isotonic", m.cfg.validate())?;
                if s.schema_version < 76 {
                    m.weights_from_ring();
                }
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "isotonic",
                        "its rows have the wrong shape",
                    ));
                }
                m.rebuild_all();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "isotonic",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The one feature each target is fitted on.
    fn n_features(&self) -> usize {
        1
    }
}

#[cfg(test)]
thread_local! {
    /// The trimmed copies of a model this thread made to read its accessors
    /// ([`Isotonic::at_handed`]): a cost no output shows.
    static TRIMMED_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "isotonic/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "isotonic/accessor_tests.rs"]
mod accessor_tests;

#[cfg(test)]
#[path = "isotonic/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
#[path = "isotonic/ac_tests.rs"]
mod ac_tests;

#[cfg(test)]
#[path = "isotonic/late_rows_tests.rs"]
mod late_rows_tests;
