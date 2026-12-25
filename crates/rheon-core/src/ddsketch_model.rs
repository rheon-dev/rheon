//! `DdSketchModel`: one DDSketch ([`crate::DdSketch`]) per target column,
//! read at a list of quantile levels before each row is added, each with the
//! mean of its tail. The bank's `ddsketch` kind.
//!
//! For target `t` with sketch `D_t`, level `p` and the row's value `y`:
//!
//! ```text
//! q_p,t  = D_t.quantile(p)        read before the row (out of sample)
//! es_p,t = D_t.tail_mean(p)       the lower tail below 0.5, the upper at and above
//! D_t   <- D_t + (y, w)           a row of weight w > 0 with y present
//! W_t   <- W_t + w,   S_t <- S_t + w^2
//! ```
//!
//! The quantile at `p` is the representative of the first bucket, in value
//! order, whose cumulative weight reaches `p W_t`: the exact quantile's
//! bucket (numpy's `inverted_cdf` over the rows and their weights), so
//! within `relative_accuracy` of it, relatively. The tail's mean is the
//! partial-mass rule over the buckets ([`crate::DdSketch::reads`]): each
//! bucket wholly in the tail at its representative, the bucket the tail
//! ends in at only the weight the tail still needs, so the mean is within
//! `relative_accuracy` times the mean magnitude of the tail of the exact tail mean.
//!
//! **A window.** `window_rows = N` keeps the last `N` rows of positive
//! weight; `window_clock = D` the rows of the last `D` clock units, decided
//! on the rows' exact stamps ([`crate::Stamp::cmp_span`]) under `closed`:
//! `Right`, the default, drops a row exactly `D` old, `Both` keeps it. A
//! ring keeps each row's weight and, per target, its bucket (32 bits: the
//! key and a tag, [`crate::ddsketch::Slot::code`]); a row leaving takes its
//! weight out of its bucket, and a bucket whose rows have all left is
//! exactly 0, so the sketch is the one built from the rows left, within the
//! rounding of each add and subtract since a bucket was last empty. Where a
//! row leaving outweighs what stays of a sum by `2^20` the sums are taken
//! again from the ring ([`DdSketchModel::pop_oldest`]). A clock
//! window's rows leave at the first row at or after the one they age out
//! on, before that row's read. Under a window `n_eff`, `W_t` and `S_t` are
//! the window's, the rows the row reads (hard rule 8), and a target's sums
//! are exactly 0 once its rows have all left.
//!
//! **A decay** (`Halflife` or `Lam`, refused beside a window) is the rounded
//! form. Each row, after its read, multiplies every bucket's weight, the zero
//! count, `n_eff` and `W_t` by the factor `f = decay.factor(d_clock)` (and
//! `S_t` by `f^2`), then adds the row:
//!
//! ```text
//! c_k <- f c_k (+ w where the row lands),   W_t <- f W_t + w,   S_t <- f^2 S_t + w^2
//! ```
//!
//! Each multiply and each add rounds once, so a bucket formed `k` rows ago
//! holds its exact decayed sum `sum_i w_i prod f` (with the factors as
//! computed) within a relative `2 k u / (1 - 2 k u)`, `u = 2^-53`: 2.2e-12
//! after 10,000 rows. A row can never be taken out of such a weight
//! exactly, which is why the window is the form that does. A bucket whose
//! weight underflows to 0 is removed. `n_eff` is read before the row's own
//! decay (hard rule 8); the factor is the platform's `exp2` or `powf`, so the
//! decayed weights agree across platforms within their last bits, not to
//! the bit.
//!
//! **When a level is withheld.** As `tdigest`'s
//! ([`crate::tdigest_model::level_identified`]): with Kish's effective size
//! `n_t = W_t^2 / S_t`, a level is reported where `p (n_t + 1) >= 1` and
//! `p (n_t + 1) <= n_t`, else it and its tail mean are NaN and the stream
//! names the reason. A row window too short to identify a level ever is
//! refused at the call. The median's tail is the upper one, by convention.
//!
//! **A row of weight 0** learns nothing and counts in no clock (hard rule
//! 9): it is read as any row is, from the window as it would stand at the
//! row, and changes nothing.
//!
//! **State.** Per target its live buckets in two stores, a 32-bit key and
//! an `f64` weight each (and a `u32` row count under a window), and the
//! `f64` representative a read takes, 20 or 24 bytes held a bucket, and
//! three numbers; a row window `N (8 + 4 m)` bytes for `m`
//! targets, checked at the call; a clock window a stamp more a row. The
//! buckets are the data's distinct ones, so the bytes are
//! checked as the rows go in: the first row to take the state past half of
//! `max_state_bytes` is said.
//!
//! **At the cap the sketch collapses**, as its paper's bounded form does
//! ([`crate::ddsketch`], "At a cap"): a row whose buckets would take the
//! state past `max_state_bytes` is learned, and to make room the sketch with
//! the most buckets merges its lowest two (the smallest magnitudes of its
//! larger store) until the row fits. A sketch's size is its accuracy, so it
//! gives up accuracy where the values are smallest and keeps it everywhere
//! else: every level read from a bucket above the collapsed one keeps its
//! relative accuracy, and a level whose quantile is read from the collapsed
//! bucket, or whose tail takes in any of its weight, is withheld as
//! `level_collapsed`. A window's rows are its answer, so a clock window's
//! rows that pass the cap with every sketch collapsed as far as it can are
//! the one thing refused: that row is not learned, nor any after it.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place, check_max_state_bytes};
use crate::ddsketch::{DdSketch, Mapping, Slot};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::tdigest_model::level_identified;
use crate::{Decay, WindowClosed};

/// How far a row leaving a window may outweigh what stays of a sum before
/// the sum is taken again from the ring: `2^20`, past which the
/// subtraction leaves fewer than `52 - 20` of the remainder's bits.
const CANCELS: f64 = 1_048_576.0;

/// Whether taking `part` out of the running sum `whole` cancels past
/// [`CANCELS`]: the remainder is that much smaller than what left, or the
/// subtraction leaves nothing at all of a sum that still holds rows.
fn cancels(part: f64, whole: f64) -> bool {
    matches!(
        part.partial_cmp(&(CANCELS * (whole - part))),
        Some(std::cmp::Ordering::Greater) | None
    )
}

#[cfg(test)]
thread_local! {
    /// The times a target's sums were taken again from a window's ring.
    static RESUMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The settings of a [`DdSketchModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DdSketchModelCfg {
    /// One sketch per target column.
    pub n_targets: usize,
    /// The relative accuracy, in [`crate::ddsketch::DDSKETCH_MIN_RELATIVE_ACCURACY`], 1).
    pub relative_accuracy: f64,
    /// The levels read, each in (0, 1), no two alike; per target, one
    /// quantile a level, then one tail mean a level, in this order.
    pub levels: Vec<f64>,
    /// Keep the last this many rows of positive weight alone.
    pub window_rows: Option<usize>,
    /// Keep the rows of the last this many clock units alone.
    pub window_clock: Option<f64>,
    /// Which edge of `window_clock` holds a row exactly that old.
    pub closed: WindowClosed,
    /// The decay on the model's clock: `Halflife(inf)` (none) by default,
    /// refused beside a window.
    pub decay: Decay,
    /// The bytes a group's state may hold; `None` is 256 KB.
    pub max_state_bytes: Option<u64>,
}

impl DdSketchModelCfg {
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

    /// The bytes a ring row takes: its weight, a 32-bit slot a target, and
    /// a stamp under a clock window.
    fn ring_row_bytes(&self) -> u64 {
        let stamp = if self.window_clock.is_some() {
            std::mem::size_of::<Stamp>() as u64
        } else {
            0
        };
        (self.n_targets as u64)
            .saturating_mul(4)
            .saturating_add(8 + stamp)
    }

    /// The bytes the settings fix: the header, three numbers a target, the
    /// levels, and a row window's ring at its fullest.
    pub fn fixed_bytes(&self) -> u64 {
        // Saturating: a `window_rows` of `2^60` over two targets wrapped the
        // ring to 0 bytes and passed the cap (review 584, M21-5).
        (std::mem::size_of::<DdSketchModel>() as u64)
            .saturating_add(
                (self.n_targets as u64).saturating_mul(std::mem::size_of::<DdSketch>() as u64 + 32),
            )
            .saturating_add((self.levels.len() as u64).saturating_mul(8))
            .saturating_add(
                self.window_rows
                    .map_or(0, |n| (n as u64).saturating_mul(self.ring_row_bytes())),
            )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_targets == 0 {
            return Err(
                "ddsketch: it needs at least one target, a column whose quantiles it \
                 reads. Name the column in targets."
                    .into(),
            );
        }
        Mapping::new(self.relative_accuracy).map_err(|e| e.replace("DdSketch:", "ddsketch:"))?;
        if self.levels.is_empty() {
            return Err(
                "ddsketch: quantiles must list at least one level, but it is empty. \
                 Give the levels to read, such as [0.05, 0.5, 0.95]."
                    .into(),
            );
        }
        if let Some(p) = self.levels.iter().find(|p| !(**p > 0.0 && **p < 1.0)) {
            return Err(format!(
                "ddsketch: each of quantiles must be above 0 and below 1, but one is {p}. A \
                 level of 0 or 1 is the smallest or largest row, which no sample identifies \
                 as a quantile. Give levels strictly between 0 and 1."
            ));
        }
        for (i, p) in self.levels.iter().enumerate() {
            if self.levels[..i].iter().any(|q| q.to_bits() == p.to_bits()) {
                return Err(format!(
                    "ddsketch: quantiles lists {p} twice, and each level names an output. \
                     List each level once."
                ));
            }
        }
        self.decay.check().map_err(|e| format!("ddsketch: {e}"))?;
        if self.decays() && self.windowed() {
            return Err(
                "ddsketch: a window and a decay are each a way to forget, and a window takes \
                 each row out exactly where a decay rounds every bucket on every row. Give \
                 the window, or the half_life or lam, not both."
                    .into(),
            );
        }
        if self.window_rows.is_some() && self.window_clock.is_some() {
            return Err(
                "ddsketch: window_rows and window_size are each a window, and only one can \
                 decide which rows are read. Give window_rows or window_size, not both."
                    .into(),
            );
        }
        if self.closed == WindowClosed::Both && self.window_clock.is_none() {
            return Err(
                "ddsketch: closed = \"both\" names the edge of window_size, which is not \
                 given. Give window_size, or leave closed out."
                    .into(),
            );
        }
        if self.window_rows == Some(0) {
            return Err(
                "ddsketch: window_rows must be at least 1, but it is 0. Give the number of \
                 rows the window keeps."
                    .into(),
            );
        }
        // Kish's size of a row window's rows is at most their count, so a
        // level its rows can never identify would be null on every row of
        // every stream: a mistake the settings alone decide (review 584,
        // M21-7). A clock window's rows are the data's, so it keeps the
        // per-row rule.
        if let Some(n) = self.window_rows
            && let Some(&p) = self
                .levels
                .iter()
                .find(|&&p| !level_identified(p, n as f64))
        {
            return Err(format!(
                "ddsketch: window_rows = {n} can never report the level {p}: a sample of {n} \
                 rows identifies only the levels between the plotting positions of its \
                 smallest and largest rows. Keep at least {} rows, or drop the level.",
                crate::tdigest_model::rows_to_identify(p)
            ));
        }
        if let Some(d) = self.window_clock
            && !(d > 0.0 && d.is_finite())
        {
            return Err(format!(
                "ddsketch: window_size must be above 0 and finite, but it is {d}. Give the \
                 span of the clock the window keeps."
            ));
        }
        check_max_state_bytes("ddsketch", self.max_state_bytes)?;
        let (most, cap) = (self.fixed_bytes(), self.cap());
        if most > cap {
            return Err(format!(
                "ddsketch: a group's {} sketches and their window may hold {most} bytes before \
                 any bucket, past {cap_w0}. Shorten window_rows, read fewer \
                 targets in this spec, or raise max_state_bytes.",
                self.n_targets,
                cap_w0 = crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }
}

/// A window's rows, oldest first: each row's weight, its slot code a target
/// ([`Slot::ABSENT`] where the target was absent), and under a clock window
/// its stamp.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Ring {
    w: VecDeque<f64>,
    codes: VecDeque<i32>,
    stamp: VecDeque<Stamp>,
}

/// A DDSketch a target, read at the configured levels (the module's
/// equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DdSketchModel {
    cfg: DdSketchModelCfg,
    map: Mapping,
    sketches: Vec<DdSketch>,
    /// Every learned row's weight (the window's under a window): `n_eff`.
    w_sum: f64,
    /// Per target, the weight `W_t`, the squared weights `S_t` and (under a
    /// window) the rows of the rows its sketch holds.
    target_w: Vec<f64>,
    target_w2: Vec<f64>,
    target_n: Vec<u64>,
    ring: Option<Ring>,
    /// Where a clock window's rows are keyed: the one span clock
    /// ([`Place`]), moved only under a clock window.
    clock: Place,
    /// The bytes a row would have taken the state to, past the cap: from
    /// then on no row is learned.
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    warned: bool,
    /// A warning raised and not yet taken. Never state.
    #[serde(skip)]
    warning: Option<u64>,
}

impl DdSketchModel {
    pub fn new(cfg: DdSketchModelCfg) -> Result<Self, String> {
        cfg.validate()?;
        let map = Mapping::new(cfg.relative_accuracy)?;
        let n = cfg.n_targets;
        Ok(Self {
            map,
            sketches: vec![DdSketch::default(); n],
            w_sum: 0.0,
            target_w: vec![0.0; n],
            target_w2: vec![0.0; n],
            target_n: vec![0; n],
            ring: cfg.windowed().then(Ring::default),
            clock: Place::default(),
            over: None,
            warned: false,
            warning: None,
            cfg,
        })
    }

    pub fn cfg(&self) -> &DdSketchModelCfg {
        &self.cfg
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn merge_parts(&self) -> Result<(&[DdSketch], f64, &[f64], &[f64]), String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "ddsketch: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        if self.cfg.windowed() || self.ring.is_some() {
            return Err(
                "ddsketch: cannot shard-merge windowed states. Leave out window_size and \
                 window_rows."
                    .into(),
            );
        }
        if self.over.is_some() {
            return Err(
                "ddsketch: cannot shard-merge a state already over its state cap. Raise \
                 max_state_bytes before fitting."
                    .into(),
            );
        }
        Ok((&self.sketches, self.w_sum, &self.target_w, &self.target_w2))
    }

    pub(crate) fn from_merged(
        template: &Self,
        sketches: Vec<DdSketch>,
        w_sum: f64,
        target_w: Vec<f64>,
        target_w2: Vec<f64>,
    ) -> Result<Self, String> {
        let mut out = Self::new(template.cfg.clone()).expect("template cfg is valid");
        out.sketches = sketches;
        out.w_sum = w_sum;
        out.target_w = target_w;
        out.target_w2 = target_w2;
        let bytes = out.bytes();
        let cap = out.cfg.cap();
        if bytes > cap {
            return Err(format!(
                "ddsketch: merged sketches hold {bytes} bytes, past max_state_bytes {cap}. \
                 Raise max_state_bytes or collapse buckets before merging."
            ));
        }
        Ok(out)
    }

    pub fn mapping(&self) -> &Mapping {
        &self.map
    }

    /// Every learned row's weight (the window's under a window): `n_eff`,
    /// at the stamp handed for the next row where one is (hard rule 8).
    pub fn n_eff(&self) -> f64 {
        match self.clock.handed().filter(|&s| self.oldest_has_left(s)) {
            Some(s) => {
                let mut at = self.clone();
                at.trim(s);
                at.w_sum
            }
            None => self.w_sum,
        }
    }

    /// Target `j`'s sketch.
    pub fn sketch(&self, j: usize) -> &DdSketch {
        &self.sketches[j]
    }

    /// The rows a window holds now; 0 without one.
    pub fn window_len(&self) -> usize {
        self.ring.as_ref().map_or(0, |r| r.w.len())
    }

    /// Kish's effective size of target `j`'s rows, `W^2 / S`; 0 before any.
    pub fn effective_rows(&self, j: usize) -> f64 {
        let (w, s) = (self.target_w[j], self.target_w2[j]);
        if s > 0.0 { w / s * w } else { 0.0 }
    }

    /// Whether the next row reads some level of some target as not
    /// identified by its rows, so withheld.
    pub fn beyond_sample(&self) -> bool {
        (0..self.cfg.n_targets).any(|j| {
            let n = self.effective_rows(j);
            self.cfg.levels.iter().any(|&p| !level_identified(p, n))
        })
    }

    /// [`Self::beyond_sample`] for a row at `stamp`, from the window as it
    /// will stand at the row: a clock window takes out the rows that have
    /// aged past it at the row's stamp inside the step, before the read, so
    /// the state as the last row left it holds more rows than the read sees,
    /// and a level it identifies may be one the row's read does not (rows 13
    /// apart under a window of 25: two rows held, one read; review 584,
    /// M21-2). As [`Self::predict_at`] keys it, on every clock; without a
    /// clock window, the state as it stands.
    pub fn beyond_sample_at(&self, stamp: Stamp) -> bool {
        if self.cfg.window_clock.is_none() {
            return self.beyond_sample();
        }
        if self.oldest_has_left(stamp) {
            let mut at = self.clone();
            at.trim(stamp);
            return at.beyond_sample();
        }
        self.beyond_sample()
    }

    /// The bytes the state holds now.
    pub fn bytes(&self) -> u64 {
        let counted = self.cfg.windowed();
        let ring = match (&self.ring, self.cfg.window_clock) {
            (Some(r), Some(_)) => r.w.len() as u64 * self.cfg.ring_row_bytes(),
            _ => 0,
        };
        self.cfg.fixed_bytes()
            + self
                .sketches
                .iter()
                .map(|s| s.heap_bytes(counted))
                .sum::<u64>()
            + ring
    }

    /// The bytes the state would hold with a row of `slots` added.
    fn bytes_with(&self, slots: &[Option<Slot>]) -> u64 {
        let per = crate::ddsketch::Store::bucket_bytes(self.cfg.windowed());
        let grow: u64 = self
            .sketches
            .iter()
            .zip(slots)
            .filter_map(|(s, slot)| slot.map(|k| (s.len_with(k) - s.buckets_len()) as u64))
            .sum();
        let ring = if self.cfg.window_clock.is_some() {
            self.cfg.ring_row_bytes()
        } else {
            0
        };
        self.bytes() + per * grow + ring
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Each target's weight as the state stands: the shared `w_sum` where a
    /// window holds target `j` on every row in it, so an in-step target agrees
    /// with `n_eff` to the bit even after a cancellation resum or a missed row
    /// that has left the window. Unwindowed `ddsketch` runs the same decay and
    /// addition on `w_sum` and `target_w[j]` for every in-step target.
    fn fill_target_weights(&self, out: &mut Vec<f64>) {
        match &self.ring {
            Some(r) => {
                let rows = r.w.len() as u64;
                out.extend(
                    self.target_w
                        .iter()
                        .zip(&self.target_n)
                        .map(|(&w, &n)| if n == rows { self.w_sum } else { w }),
                );
            }
            None => out.extend_from_slice(&self.target_w),
        }
    }

    /// The levels and their tail means, target by target (the quantiles at
    /// `2 nl j + l`, the tail means at `2 nl j + nl + l`), NaN where a level
    /// is withheld.
    ///
    /// The read reports the weights it gated on and why it withheld a
    /// level, from the rows it read: a clock window's read is of the rows
    /// left at the row's stamp, which the state before the row may not be
    /// (rows 13 apart under a window of 25: two rows held, one read; review
    /// 584, M21-2).
    fn read_into(&self, out: &mut Step) {
        let nl = self.cfg.levels.len();
        out.pred.clear();
        out.pred.resize(self.cfg.n_targets * 2 * nl, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        out.target_n_eff.clear();
        self.fill_target_weights(&mut out.target_n_eff);
        if self.beyond_sample() {
            out.withhold(crate::Reason::LevelBeyondSample);
        }
        let mut collapsed = false;
        for (j, s) in self.sketches.iter().enumerate() {
            let n = self.effective_rows(j);
            if !self.cfg.levels.iter().any(|&p| level_identified(p, n)) {
                continue;
            }
            let reads = s.reads(&self.cfg.levels);
            for (li, (&p, r)) in self.cfg.levels.iter().zip(reads).enumerate() {
                if let Some((q, es)) = r.filter(|_| level_identified(p, n)) {
                    // A read the collapsed bucket decides is NaN
                    // (`DdSketch::reads`); the values are finite.
                    collapsed |= q.is_nan() || es.is_nan();
                    out.pred[2 * nl * j + li] = q;
                    out.pred[2 * nl * j + nl + li] = es;
                }
            }
        }
        if collapsed {
            out.withhold(crate::Reason::LevelCollapsed);
        }
    }

    /// The bytes the state would hold with a row of `slots` added once every
    /// sketch has collapsed as far as it can ([`DdSketch::least_len_with`]).
    fn least_bytes_with(&self, slots: &[Option<Slot>]) -> u64 {
        let per = crate::ddsketch::Store::bucket_bytes(self.cfg.windowed());
        let (now, least) =
            self.sketches
                .iter()
                .zip(slots)
                .fold((0u64, 0u64), |(now, least), (s, slot)| {
                    (
                        now + s.buckets_len() as u64,
                        least + s.least_len_with(*slot) as u64,
                    )
                });
        let ring = if self.cfg.window_clock.is_some() {
            self.cfg.ring_row_bytes()
        } else {
            0
        };
        (self.bytes() - per * now) + per * least + ring
    }

    /// Collapse the sketch with the most buckets, once at a time, until a
    /// row of `slots` fits `cap`: the module's collapse. The caller has
    /// checked that it can ([`Self::least_bytes_with`]).
    fn collapse_to(&mut self, slots: &[Option<Slot>], cap: u64) {
        while self.bytes_with(slots) > cap {
            let most = (0..self.sketches.len())
                .max_by_key(|&j| (self.sketches[j].buckets_len(), std::cmp::Reverse(j)))
                .expect("a target");
            if !self.sketches[most].collapse_once() {
                // No sketch holds two buckets a store: as far as it goes.
                debug_assert!(false, "collapse_to past least_bytes_with");
                return;
            }
        }
    }

    /// Where a row left the clock: kept for a clock window's keys alone, so
    /// without one a row of weight 0 changes nothing at all.
    fn note_clock(&mut self, d_clock: f64) {
        if self.cfg.window_clock.is_some() {
            self.clock.step(d_clock);
        }
    }

    /// The decayed form's step of `d_clock`: every sketch, the shared
    /// weight and each target's sums times the factor (the squared weights
    /// times its square), one rounding each. Nothing without a decay.
    fn decay_by(&mut self, d_clock: f64) {
        if !self.cfg.decays() {
            return;
        }
        let f = self.cfg.decay.factor(d_clock);
        if f == 1.0 {
            return;
        }
        for s in &mut self.sketches {
            s.decay(f);
        }
        self.w_sum *= f;
        for (w, w2) in self.target_w.iter_mut().zip(&mut self.target_w2) {
            *w *= f;
            *w2 *= f * f;
        }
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

    /// Take the oldest row out of the window and the sketches.
    ///
    /// The sums are kept by subtraction, exact only while no operand has
    /// absorbed another's bits: a weight that dominates the rest took their
    /// low bits into its own when it came, and takes them with it when it
    /// leaves (one row of `1e9` among unit weights left `S_t` at 0 for good;
    /// review 584, M21-1). Where the row leaving outweighs what stays by
    /// [`CANCELS`] -- the condition itself, not a count of rows -- that
    /// target's sums, its sketch, and the shared weight are taken again
    /// from the ring, which holds every row's weight and slot.
    fn pop_oldest(&mut self) {
        let m = self.cfg.n_targets;
        let ring = self.ring.as_mut().expect("windowed");
        let Some(w) = ring.w.pop_front() else {
            return;
        };
        ring.stamp.pop_front();
        let mut again = Vec::new();
        for j in 0..m {
            let code = ring.codes.pop_front().expect("a code a target");
            let Some(slot) = Slot::decode(code) else {
                continue;
            };
            let bucket = self.sketches[j].weight_at(slot);
            self.sketches[j].remove(slot, w);
            self.target_n[j] -= 1;
            if self.target_n[j] == 0 {
                self.target_w[j] = 0.0;
                self.target_w2[j] = 0.0;
            } else {
                let (tw, tw2) = (self.target_w[j], self.target_w2[j]);
                self.target_w[j] = (tw - w).max(0.0);
                self.target_w2[j] = (tw2 - w * w).max(0.0);
                let bucket_left = self.sketches[j].weight_at(slot) > 0.0;
                if cancels(w, tw) || cancels(w * w, tw2) || (bucket_left && cancels(w, bucket)) {
                    again.push(j);
                }
            }
        }
        let shared = self.w_sum;
        self.w_sum = if ring.w.is_empty() {
            0.0
        } else {
            (shared - w).max(0.0)
        };
        if !ring.w.is_empty() && cancels(w, shared) {
            self.w_sum = ring.w.iter().sum();
        }
        for j in again {
            self.sum_again(j);
        }
    }

    /// Target `j`'s sums and sketch taken again from the ring's rows,
    /// oldest first, as the rows went in.
    fn sum_again(&mut self, j: usize) {
        #[cfg(test)]
        RESUMS.with(|n| n.set(n.get() + 1));
        let m = self.cfg.n_targets;
        let ring = self.ring.as_ref().expect("windowed");
        let mut sketch = self.sketches[j].emptied();
        let (mut tw, mut tw2, mut n) = (0.0, 0.0, 0u64);
        for (r, &w) in ring.w.iter().enumerate() {
            if let Some(slot) = Slot::decode(ring.codes[r * m + j]) {
                sketch.add(&self.map, slot, w, true);
                tw += w;
                tw2 += w * w;
                n += 1;
            }
        }
        sketch.settle_floors();
        self.sketches[j] = sketch;
        self.target_w[j] = tw;
        self.target_w2[j] = tw2;
        self.target_n[j] = n;
    }

    /// Drop a clock window's rows that have left at `now`.
    fn trim(&mut self, now: Stamp) {
        while self.oldest_has_left(now) {
            self.pop_oldest();
        }
    }

    /// The read for a row at `key` that learns nothing: from the window as
    /// it would stand at the row.
    fn read_ahead(&self, key: Stamp, out: &mut Step) {
        if self.oldest_has_left(key) {
            let mut at = self.clone();
            at.trim(key);
            at.read_into(out);
            return;
        }
        self.read_into(out);
    }

    /// [`OnlineModel::predict`] for a row whose place on the clock the
    /// caller knows, `stamp`, as [`OnlineModel::stamp_next`] hands a
    /// step's, on every clock (the row clock's stamp is the stream's row
    /// number). Without a clock window the stamp is not read.
    pub fn predict_at(&self, _x: &[f64], _d_clock: f64, stamp: Stamp) -> Step {
        let mut out = Step::default();
        self.read_ahead(stamp, &mut out);
        out
    }

    /// Whether a restored state has the shape [`Self::new`] gives it.
    fn has_shape(&self) -> bool {
        let n = self.cfg.n_targets;
        let counted = self.cfg.windowed();
        let ring = match &self.ring {
            None => !counted,
            Some(r) => {
                counted
                    && r.codes.len() == n * r.w.len()
                    && r.stamp.len()
                        == if self.cfg.window_clock.is_some() {
                            r.w.len()
                        } else {
                            0
                        }
                    && self.cfg.window_rows.is_none_or(|cap| r.w.len() <= cap)
                    && r.w.iter().all(|w| *w > 0.0 && w.is_finite())
                    && r.codes.iter().all(|&c| {
                        Slot::decode(c).is_none() || Slot::decode(c).map(Slot::code) == Some(c)
                    })
            }
        };
        // The ring's rows against the sketches they are in: each target's
        // count, each bucket's and the zero count's. A state whose counts
        // disagree loaded, and the first row to leave underflowed a count
        // (review 584, M21-17).
        let counts_agree = || {
            let Some(r) = &self.ring else {
                return true;
            };
            (0..n).all(|j| {
                let mut tally = std::collections::BTreeMap::<i32, u64>::new();
                let sketch = &self.sketches[j];
                for code in r.codes.iter().skip(j).step_by(n.max(1)) {
                    // A row below a collapsed store's floor is in the
                    // floor's bucket.
                    if let Some(slot) = Slot::decode(*code) {
                        *tally.entry(sketch.held(slot).code()).or_insert(0) += 1;
                    }
                }
                let zero = u64::from(sketch.rows_at(Slot::Zero) > 0);
                tally.values().sum::<u64>() == self.target_n[j]
                    && tally.len() as u64 == sketch.buckets_len() as u64 + zero
                    && tally.iter().all(|(&code, &count)| {
                        Slot::decode(code).is_some_and(|slot| sketch.rows_at(slot) == count)
                    })
            })
        };
        self.map.relative_accuracy().to_bits() == self.cfg.relative_accuracy.to_bits()
            && Mapping::new(self.cfg.relative_accuracy).is_ok_and(|m| m == self.map)
            && self.sketches.len() == n
            && self.target_w.len() == n
            && self.target_w2.len() == n
            && self.target_n.len() == n
            && ring
            && self.sketches.iter().all(|s| s.has_shape(counted))
            && counts_agree()
            && self
                .target_w
                .iter()
                .chain(&self.target_w2)
                .chain(std::iter::once(&self.w_sum))
                .all(|w| w.is_finite() && *w >= 0.0)
    }
}

impl OnlineModel for DdSketchModel {
    fn step_row_into(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A value or a weight that is not usable, by the rule every model
        // keeps: such a value is absent, and such a weight learns nothing.
        // The model reads no features.
        if let Some(refused) = crate::model::refused_step(self, &[], y, d_clock, weight) {
            *out = refused;
            return;
        }
        let key = self.clock.peek(d_clock);
        if self.over.is_some() {
            self.clock.discard_next();
            self.read_ahead(key, out);
            return;
        }
        if weight <= 0.0 {
            // Counts in no clock (hard rule 9): read from the window as it
            // would stand at the row, and nothing kept but where it stood.
            // Handed to the model directly, under a decay it decays the
            // weights, which advances its clock and learns nothing.
            self.read_ahead(key, out);
            self.note_clock(d_clock);
            self.decay_by(d_clock);
            return;
        }
        let slots: Vec<Option<Slot>> = (0..self.cfg.n_targets)
            .map(|j| y.get(j).copied().flatten().map(|v| Slot::of(&self.map, v)))
            .collect();
        let cap = self.cfg.cap();
        let pre_bytes = self.bytes_with(&slots);
        if pre_bytes > cap {
            // Trimming only removes rows and shrinks sketch buckets, so
            // `post_trim_bytes <= pre_bytes`. Only check a trimmed copy when
            // rows actually expire and the pre-trim estimate exceeds `cap`.
            // The buckets collapse to make room (the module's collapse); a
            // row is refused only where the state passes the cap with every
            // sketch collapsed as far as it goes, a clock window's rows.
            if self.oldest_has_left(key) {
                let mut trial = self.clone();
                trial.trim(key);
                let least = trial.least_bytes_with(&slots);
                if least > cap {
                    let bytes = trial.bytes_with(&slots);
                    self.held_cap().admit(bytes, cap);
                    self.clock.discard_next();
                    trial.read_into(out);
                    return;
                }
            } else {
                let least = self.least_bytes_with(&slots);
                if least > cap {
                    self.held_cap().admit(pre_bytes, cap);
                    self.clock.discard_next();
                    self.read_into(out);
                    return;
                }
            }
        }
        self.note_clock(d_clock);
        // The rows out of a clock window by now leave before the row is
        // read, and `n_eff` is the weight of the rows it reads (hard rule 8).
        self.trim(key);
        self.read_into(out);
        // The row's own decay, after its read (hard rule 8: `n_eff` before
        // it), then the room for the row, then the row.
        self.decay_by(d_clock);
        self.collapse_to(&slots, cap);
        let counted = self.cfg.windowed();
        for (j, slot) in slots.iter().enumerate() {
            if let Some(slot) = *slot {
                self.sketches[j].add(&self.map, slot, weight, counted);
                self.target_w[j] += weight;
                self.target_w2[j] += weight * weight;
                if counted {
                    self.target_n[j] += 1;
                }
            }
        }
        self.w_sum += weight;
        if let Some(ring) = self.ring.as_mut() {
            // In stamp order: a row learned after younger ones (PLAN 670)
            // goes among them, and leaves the window by its own time.
            let at = if self.cfg.window_clock.is_some() {
                crate::window::stamp_slot(&ring.stamp, key)
            } else {
                ring.w.len()
            };
            let m = slots.len();
            crate::window::insert_run(&mut ring.w, at, [weight]);
            let codes = slots.iter().map(|s| s.map_or(Slot::ABSENT, Slot::code));
            crate::window::insert_run(&mut ring.codes, at * m, codes);
            if self.cfg.window_clock.is_some() {
                crate::window::insert_run(&mut ring.stamp, at, [key]);
            }
            if self.cfg.window_rows.is_some_and(|cap| ring.w.len() > cap) {
                self.pop_oldest();
            }
        }
        let bytes = self.bytes();
        self.held_cap().note(bytes, cap);
    }

    fn predict(&self, _x: &[f64], d_clock: f64) -> Step {
        let mut out = Step::default();
        self.read_ahead(self.clock.peek(d_clock), &mut out);
        out
    }

    /// A clock window keys its rows by the stamp handed, on every clock.
    fn stamp_next(&mut self, stamp: Stamp) {
        if self.cfg.window_clock.is_some() {
            self.clock.hand(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    // The buckets are the values' to place, so no bound on a row's bytes
    // is known (`state_row_bytes` stays `None`): the run's own refusal
    // stops a chunk that passes the cap.
    fn held_state(&self) -> Option<(u64, u64)> {
        Some((self.bytes(), self.cfg.cap()))
    }

    /// Each target's weight in the window as it stands at the stamp
    /// handed, if one is (hard rule 8), else as the last row left it.
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.clock.handed().filter(|&s| self.oldest_has_left(s)) {
            Some(s) => {
                let mut at = self.clone();
                at.trim(s);
                at.fill_target_weights(out);
            }
            None => self.fill_target_weights(out),
        }
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::DdSketch(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::DdSketch(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("ddsketch", m.cfg.validate())?;
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "ddsketch",
                        "its sketches have the wrong shape",
                    ));
                }
                for s in &mut m.sketches {
                    s.refill(&m.map);
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "ddsketch",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The sketches are the targets'; the model reads no features.
    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * 2 * self.cfg.levels.len()
    }
}

#[cfg(test)]
#[path = "ddsketch/model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ddsketch/model_state_tests.rs"]
mod state_tests;
