//! Streaming Half-Space Trees anomaly detector (Tan, Ting and Liu 2011), in the
//! padded mass-profile formulation matching `river.anomaly.HalfSpaceTrees`.
//!
//! ## Construction
//!
//! Each of `n_trees` complete binary trees of height `height` (`2^(h+1) - 1`
//! nodes, `2^h - 1` internal) is built once from Philox4x64-10 lane 2 (`n = 0`)
//! in pre-order (root, left subtree, right subtree), using two uniforms per
//! internal node over the node's feature box `[a_i, b_i]`:
//!
//! ```text
//! feature  q = bisect_right(cumsum(b_i - a_i), u1 * total)
//! split    lo = a_q + 0.15 * (b_q - a_q),   hi = b_q - 0.15 * (b_q - a_q)
//!          s  = lo + (hi - lo) * u2
//! ```
//!
//! Because construction depends solely on `(seed, group_hash, slot, limits,
//! n_trees, height)` via pure IEEE arithmetic and integer comparisons, the
//! splits are not stored in serialized state and are rebuilt bit-identically on
//! restore on every OS.
//!
//! ## Learning and scoring
//!
//! On each learned row (`w > 0`), `l_mass += w` along the row's root-to-leaf
//! path (`x_q < s` goes left, else right) in every tree. After `window_rows`
//! learned rows, the tumbling window pivots: `r_mass = l_mass`, `l_mass = 0`.
//!
//! ## The swap on the clock
//!
//! With `window_clock = P` (clock units) in place of `window_rows`, the
//! profile swaps by the clock. The period starts at the first learned row's
//! stamp `t0`. A row stamped `t` finds the period closed when `t` is at least
//! `P` past `t0` ([`Stamp::cmp_span`] on the exact stamps: a row exactly `P`
//! on has left it, the right edge every window reads). That row is read
//! against, and learned into, the profile after the swap: `r_mass = l_mass`,
//! `l_mass = 0`, and its own stamp starts the next period. Each period is
//! therefore closed by a learned row, so the working profile is never empty
//! when it swaps, and a gap of several periods is one swap: the reference is
//! the last non-empty period and the new period starts at the row after the
//! gap. A row of weight 0 counts in no clock: it is read at the profile its
//! stamp finds, and neither starts a period nor closes one. On the row clock
//! (one unit a row) `P = window_rows` swaps on the same row the rows form
//! does, to the bit.
//!
//! Before the row is learned (out of sample), during the first tumbling window
//! (`r_mass` empty) or while `weight_sum < min_weight`, the score is `NaN`
//! (withheld). Otherwise, with `ref_mass = r_mass[tree 0, root]` (equal to
//! `window_rows` at unit weights, and weight-scale invariant under arbitrary
//! positive weights):
//!
//! ```text
//! per tree from root (depth 0):
//!     S += r_node * 2^depth
//!     stop if r_node < 0.1 * ref_mass; else descend to depth height
//! score = 1 - (sum_trees S) / (n_trees * ref_mass * (2^(height + 1) - 1))
//! ```
//!
//! Higher scores (near 1) indicate anomalies; lower scores (near 0) indicate
//! dense regions.

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::clock_span::{Place, span_reached};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_HST_BUILD, LaneReader};

/// Default per-group state cap for [`HalfSpaceTrees`]: every model's
/// default, 256 KiB, which the default forest (10 trees of height 8, 81,785
/// bytes) is well within; a taller forest names its cap as any model does
/// (review 584 M20-18: 2 MiB let a height of 12 pass unasked).
pub const HST_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;
/// The tallest tree a count can describe: `2^(h + 1)` nodes of 16 bytes
/// each must fit a 64-bit count of bytes, and the node count a shift of a
/// `usize`. It was 16, a memory bound below the byte cap, which every
/// forest is held to whether or not a cap is written (256 KiB by default,
/// which a height of 13 at one tree passes): so the cap alone bounds the
/// height, and a written `max_state_bytes` raises it (PLAN 700).
pub const HST_MAX_HEIGHT: usize = 58;

const PADDING: f64 = 0.15;

/// Configuration for [`HalfSpaceTrees`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfSpaceTreesCfg {
    pub n_features: usize,
    pub n_trees: usize,
    pub height: usize,
    /// Number of positive-weight learned rows per tumbling mass window.
    /// Exactly one of `window_rows` and `window_clock` is set.
    pub window_rows: Option<usize>,
    /// Declared `(lo, hi)` bounds per feature (`lo < hi`, finite).
    pub limits: Vec<(f64, f64)>,
    pub min_weight: f64,
    pub seed: u64,
    #[serde(default)]
    pub group_hash: u64,
    #[serde(default)]
    pub slot: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// The swap period on the clock, in clock units (the module docs), in
    /// place of `window_rows`. Written only when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_clock: Option<f64>,
}

impl HalfSpaceTreesCfg {
    #[inline]
    pub fn n_internal(&self) -> usize {
        (1usize << self.height) - 1
    }

    #[inline]
    pub fn n_nodes(&self) -> usize {
        (1usize << (self.height + 1)) - 1
    }

    /// Fixed per-group serialized state bytes (mass arrays + counters; splits
    /// are rebuilt deterministically from seed on restore).
    pub fn state_bytes(&self) -> u64 {
        if self.height > HST_MAX_HEIGHT {
            return u64::MAX;
        }
        let n_nodes = (1u64 << (self.height + 1)) - 1;
        (self.n_trees as u64)
            .saturating_mul(n_nodes)
            .saturating_mul(16)
            .saturating_add(25)
            .saturating_add(if self.window_clock.is_some() { 64 } else { 0 })
    }

    pub fn cap_bytes(&self) -> u64 {
        self.max_state_bytes.unwrap_or(HST_MAX_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if self.n_features == 0 {
            no.refuse(
                "half_space_trees: the model needs at least one feature, but it has none. Name \
                 at least one column in features.",
            );
        }
        if self.n_trees == 0 {
            no.refuse(
                "half_space_trees: n_trees must be at least 1, but it is 0. Set n_trees to a \
                 positive integer, such as the default 10.",
            );
        }
        if self.height == 0 || self.height > HST_MAX_HEIGHT {
            no.refuse(format!(
                "half_space_trees: height must be from 1 to {HST_MAX_HEIGHT}, but it is {}. Set \
                 height to a positive integer in that range, such as the default 8.",
                self.height
            ));
        }
        if self.window_rows == Some(0) {
            no.refuse(
                "half_space_trees: window_rows must be at least 1, but it is 0. Set window_rows \
                 to the number of learned rows per tumbling mass window, such as the default 250.",
            );
        }
        if let Some(d) = self.window_clock
            && !(d.is_finite() && d > 0.0)
        {
            no.refuse(format!(
                "half_space_trees: window_size must be finite and above 0, but it is {d}. Give \
                 the span of clock units each tumbling mass window covers, or leave it out."
            ));
        }
        if self.window_rows.is_some() && self.window_clock.is_some() {
            no.refuse(
                "half_space_trees: window_rows and window_size each say when the mass windows \
                 swap, and only one can. Give window_rows or window_size, not both.",
            );
        }
        if self.window_rows.is_none() && self.window_clock.is_none() {
            no.refuse(
                "half_space_trees: neither window_rows nor window_size says when the mass \
                 windows swap. Give window_rows (a number of learned rows) or window_size (a \
                 span of the clock).",
            );
        }
        if self.limits.len() != self.n_features {
            no.refuse(format!(
                "half_space_trees: limits must hold one (lo, hi) pair per feature ({}), but it \
                 holds {}. Pass one (lo, hi) pair for each feature.",
                self.n_features,
                self.limits.len()
            ));
        } else {
            for (i, &(lo, hi)) in self.limits.iter().enumerate() {
                if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                    no.refuse(format!(
                        "half_space_trees: limits for feature {i} must be finite with lo < hi, \
                         but it is ({lo}, {hi}). Set finite bounds with lower strictly below upper."
                    ));
                    break;
                }
            }
        }
        no.take(crate::model::check_min_weight(
            "half_space_trees",
            self.min_weight,
        ));
        no.take(crate::clock_span::check_max_state_bytes(
            "half_space_trees",
            self.max_state_bytes,
        ));
        if self.n_trees > 0 && self.height >= 1 && self.height <= HST_MAX_HEIGHT {
            let cap = self.cap_bytes();
            let bytes = self.state_bytes();
            if cap > 0 && bytes > cap {
                no.refuse(format!(
                    "half_space_trees: state holds {bytes} bytes for {} trees of height {}, past \
                     {cap_w0}. Lower n_trees or height, or raise max_state_bytes.",
                    self.n_trees,
                    self.height,
                    cap_w0 = crate::cap_words::cap_of(cap)
                ));
            }
        }
        no.finish()
    }
}

fn bisect_right(cum: &[f64], target: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = cum.len().saturating_sub(1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if target < cum[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn build_node<F: FnMut() -> f64>(
    feature: &mut [u32],
    split: &mut [f64],
    cum: &mut [f64],
    lim: &mut [(f64, f64)],
    i: usize,
    rem_height: usize,
    uniform: &mut F,
) {
    if rem_height == 0 {
        return;
    }
    let mut acc = 0.0;
    for (c, &(a, b)) in cum.iter_mut().zip(lim.iter()) {
        acc += b - a;
        *c = acc;
    }
    let total = acc;
    let u1 = uniform();
    let q = bisect_right(cum, u1 * total);
    let (a, b) = lim[q];
    let lo = a + PADDING * (b - a);
    let hi = b - PADDING * (b - a);
    let s = lo + (hi - lo) * uniform();
    feature[i] = q as u32;
    split[i] = s;
    lim[q] = (a, s);
    build_node(feature, split, cum, lim, 2 * i + 1, rem_height - 1, uniform);
    lim[q] = (s, b);
    build_node(feature, split, cum, lim, 2 * i + 2, rem_height - 1, uniform);
    lim[q] = (a, b);
}

fn build_trees_from<F: FnMut() -> f64>(
    cfg: &HalfSpaceTreesCfg,
    mut uniform: F,
) -> (Vec<u32>, Vec<f64>) {
    let n_int = cfg.n_internal();
    let mut feature = vec![0u32; cfg.n_trees * n_int];
    let mut split = vec![0.0; cfg.n_trees * n_int];
    let mut cum = vec![0.0; cfg.n_features];
    let mut lim = cfg.limits.clone();
    for t in 0..cfg.n_trees {
        let base = t * n_int;
        build_node(
            &mut feature[base..base + n_int],
            &mut split[base..base + n_int],
            &mut cum,
            &mut lim,
            0,
            cfg.height,
            &mut uniform,
        );
    }
    (feature, split)
}

fn build_trees(cfg: &HalfSpaceTreesCfg) -> (Vec<u32>, Vec<f64>) {
    let stream = DrawStream::new(cfg.seed, cfg.group_hash, cfg.slot);
    let mut reader: LaneReader = stream.reader(LANE_HST_BUILD, 0, 0);
    build_trees_from(cfg, || reader.next_u01())
}

/// The clock form's state: where the model stands on the clock, and the
/// stamp of the row that started the working period.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct SwapClock {
    place: Place,
    /// The stamp that started the working period: the first learned row's,
    /// then each row that closed a period. `None` until a row is learned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    start: Option<Stamp>,
}

/// Streaming Half-Space Trees anomaly detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfSpaceTrees {
    cfg: HalfSpaceTreesCfg,
    /// Latest tumbling window mass per tree and node (`n_trees * n_nodes`).
    l: Vec<f64>,
    /// Reference tumbling window mass per tree and node (`n_trees * n_nodes`).
    r: Vec<f64>,
    /// Learned rows accumulated in the current window (`0..window_rows`); 0
    /// under `window_clock`.
    counter: usize,
    /// Total positive-weight learned rows.
    n_learned: u64,
    /// Total accumulated weight (`n_eff`).
    w_sum: f64,
    /// True until the first tumbling window pivots into `r`.
    first_window: bool,
    /// Split feature per internal node (rebuilt deterministically on restore).
    #[serde(skip)]
    feature: Vec<u32>,
    /// Split threshold per internal node (rebuilt deterministically on restore).
    #[serde(skip)]
    split: Vec<f64>,
    /// The swap period's clock, under `window_clock`; written only then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clock: Option<SwapClock>,
}

impl HalfSpaceTrees {
    pub fn new(cfg: HalfSpaceTreesCfg) -> Result<Self, String> {
        cfg.validate()?;
        let n_all = cfg.n_trees * cfg.n_nodes();
        let (feature, split) = build_trees(&cfg);
        Ok(Self {
            l: vec![0.0; n_all],
            r: vec![0.0; n_all],
            counter: 0,
            n_learned: 0,
            w_sum: 0.0,
            first_window: true,
            feature,
            split,
            clock: cfg.window_clock.map(|_| SwapClock::default()),
            cfg,
        })
    }

    pub fn cfg(&self) -> &HalfSpaceTreesCfg {
        &self.cfg
    }

    /// True during the first tumbling window, before any reference profile
    /// exists (`withheld_reason = "below_warm_rows"`).
    #[inline]
    pub fn warming(&self) -> bool {
        self.first_window
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The place of the last row stepped, once a stamp was handed: where a
    /// caller that stamps its rows resumes from a restored state.
    pub fn last_stamp(&self) -> Option<Stamp> {
        self.clock.as_ref().and_then(|c| c.place.last())
    }

    fn read_at(&self, x: &[f64], now: Option<Stamp>) -> Step {
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            pred: vec![self.score_of(x, now.is_some_and(|n| self.swap_due(n)))],
            n_eff: self.w_sum,
            extra: None,
        }
    }

    /// [`OnlineModel::predict`] for a row whose exact clock `stamp` is known
    /// (a row of weight 0, which the stream scores without stepping): read
    /// at the profile that stamp finds.
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        self.read_at(x, self.clock.as_ref().map(|_| stamp))
    }

    pub fn n_learned(&self) -> u64 {
        self.n_learned
    }

    #[inline]
    fn child(&self, t_int: usize, i: usize, x: &[f64]) -> usize {
        let feat = self.feature[t_int + i] as usize;
        if x[feat] < self.split[t_int + i] {
            2 * i + 1
        } else {
            2 * i + 2
        }
    }

    /// Whether the working period has closed for a row stamped `now`: the
    /// profile it reads is then the working one, swapped in (the module docs).
    #[inline]
    fn swap_due(&self, now: Stamp) -> bool {
        match (&self.clock, self.cfg.window_clock) {
            (Some(c), Some(span)) => c.start.is_some_and(|s| span_reached(now, s, span)),
            _ => false,
        }
    }

    /// Whether the row `d_clock` on finds the working period closed.
    #[cold]
    #[inline(never)]
    fn clock_due(&self, d_clock: f64) -> bool {
        self.clock
            .as_ref()
            .is_some_and(|c| self.swap_due(c.place.peek(d_clock)))
    }

    /// The clock form's row: the place moves on, and a learned row starts
    /// the first period or swaps the profiles when `due`.
    #[cold]
    #[inline(never)]
    fn clock_row(&mut self, d_clock: f64, weight: f64, due: bool) {
        let Some(c) = self.clock.as_mut() else {
            return;
        };
        let at = c.place.step(d_clock);
        if weight > 0.0 {
            if due {
                self.r.copy_from_slice(&self.l);
                self.l.fill(0.0);
                self.first_window = false;
                c.start = Some(at);
            } else if c.start.is_none() {
                c.start = Some(at);
            }
        }
    }

    /// The score of `x` against the reference profile, which is the working
    /// one where `swapped` (a swap is due and not yet made).
    #[inline(always)]
    fn score_of(&self, x: &[f64], swapped: bool) -> f64 {
        if swapped {
            self.score_against(&self.l, false, x)
        } else {
            self.score_against(&self.r, self.first_window, x)
        }
    }

    /// [`Self::score_of`] against the profile `r`, which is the reference
    /// unless `first`, where none exists yet.
    #[inline(always)]
    fn score_against(&self, r: &[f64], first: bool, x: &[f64]) -> f64 {
        if first || self.w_sum < self.cfg.min_weight {
            return f64::NAN;
        }
        let ref_mass = r[0];
        if !(ref_mass > 0.0 && ref_mass.is_finite()) {
            return f64::NAN;
        }
        let size_limit = 0.1 * ref_mass;
        let n_int = self.cfg.n_internal();
        let n_nodes = self.cfg.n_nodes();
        let h = self.cfg.height;
        let mut total = 0.0;
        for t in 0..self.cfg.n_trees {
            let t_int = t * n_int;
            let t_all = t * n_nodes;
            let mut i = 0usize;
            let mut pw = 1u64;
            let mut s = 0.0;
            let mut stopped = false;
            for _ in 0..h {
                let rm = r[t_all + i];
                s += rm * (pw as f64);
                if rm < size_limit {
                    stopped = true;
                    break;
                }
                i = self.child(t_int, i, x);
                pw <<= 1;
            }
            if !stopped {
                s += r[t_all + i] * (pw as f64);
            }
            total += s;
        }
        let max_score = (self.cfg.n_trees as f64) * ref_mass * (n_nodes as f64);
        1.0 - total / max_score
    }
}

impl OnlineModel for HalfSpaceTrees {
    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its warm-up.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.warming() {
            crate::Reason::WarmRows
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let due = self.clock.is_some() && self.clock_due(d_clock);
        out.pred.clear();
        out.pred.push(self.score_of(x, due));
        out.n_eff = self.w_sum;
        out.extra = None;

        if self.clock.is_some() {
            self.clock_row(d_clock, weight, due);
        }
        if weight > 0.0 {
            let n_int = self.cfg.n_internal();
            let n_nodes = self.cfg.n_nodes();
            let h = self.cfg.height;
            for t in 0..self.cfg.n_trees {
                let t_int = t * n_int;
                let t_all = t * n_nodes;
                let mut i = 0usize;
                for _ in 0..h {
                    self.l[t_all + i] += weight;
                    i = self.child(t_int, i, x);
                }
                self.l[t_all + i] += weight;
            }
            self.w_sum += weight;
            self.n_learned += 1;
            if let Some(window_rows) = self.cfg.window_rows {
                self.counter += 1;
                if self.counter == window_rows {
                    self.r.copy_from_slice(&self.l);
                    self.l.fill(0.0);
                    self.first_window = false;
                    self.counter = 0;
                }
            }
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let now = self.clock.as_ref().map(|c| c.place.peek(d_clock));
        self.read_at(x, now)
    }

    fn stamp_next(&mut self, stamp: Stamp) {
        if let Some(c) = self.clock.as_mut() {
            c.place.hand(stamp);
        }
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_targets(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        1
    }

    fn state(&self) -> State {
        State::new(ModelState::HalfSpaceTrees(Box::new(self.clone())))
    }

    fn restore(state: &State) -> Result<Self, StateError> {
        check_schema(state)?;
        let mut m = match &state.model {
            ModelState::HalfSpaceTrees(h) => (**h).clone(),
            other => {
                return Err(StateError::WrongModel {
                    expected: "half_space_trees",
                    found: other.kind(),
                });
            }
        };
        crate::model::check_cfg("half_space_trees", m.cfg.validate())?;
        let n_all = m.cfg.n_trees * m.cfg.n_nodes();
        if m.l.len() != n_all || m.r.len() != n_all {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its mass arrays have the wrong shape",
            ));
        }
        if m.cfg.window_rows.is_some_and(|w| m.counter >= w) {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its window counter is past window_rows",
            ));
        }
        if m.clock.is_some() != m.cfg.window_clock.is_some() {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its clock state does not match its window_size setting",
            ));
        }
        if let Some(c) = &m.clock
            && (m.counter != 0
                || c.start.is_some_and(|s| !s.is_finite())
                || !c.place.own().is_finite())
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its clock state holds a row count or a stamp that is not finite",
            ));
        }
        if !(m.w_sum.is_finite() && m.w_sum >= 0.0) {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its accumulated weight is not a non-negative finite number",
            ));
        }
        if !m.l.iter().all(|&v| v.is_finite() && v >= 0.0)
            || !m.r.iter().all(|&v| v.is_finite() && v >= 0.0)
        {
            return Err(crate::model::damaged(
                "half_space_trees",
                "its mass arrays contain a negative or non-finite value",
            ));
        }
        let (feature, split) = build_trees(&m.cfg);
        m.feature = feature;
        m.split = split;
        Ok(m)
    }
}

#[cfg(test)]
mod clock_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HalfSpaceTreesCfg {
        HalfSpaceTreesCfg {
            n_features: 2,
            n_trees: 10,
            height: 6,
            window_rows: Some(32),
            limits: vec![(0.0, 1.0), (0.0, 1.0)],
            min_weight: 0.0,
            seed: 42,
            group_hash: 0,
            slot: 0,
            max_state_bytes: None,
            window_clock: None,
        }
    }

    /// A height past the 16 it once stopped at is the byte cap's to hold
    /// (PLAN 700): one tree of height 17 is taken under a cap of its bytes,
    /// refused one byte under, and refused under the default cap naming
    /// max_state_bytes; past the count's own bound (58) it is refused by name.
    #[test]
    fn the_byte_cap_holds_the_height() {
        let tall = |height, cap| HalfSpaceTreesCfg {
            n_trees: 1,
            height,
            max_state_bytes: cap,
            ..cfg()
        };
        let need = tall(17, None).state_bytes();
        assert_eq!(need, ((1u64 << 18) - 1) * 16 + 25);
        tall(17, Some(need)).validate().unwrap();
        let e = tall(17, Some(need - 1)).validate().unwrap_err();
        assert!(e.contains("raise max_state_bytes"), "{e}");
        let e = tall(17, None).validate().unwrap_err();
        assert!(e.contains("max_state_bytes"), "{e}");
        let e = tall(HST_MAX_HEIGHT + 1, Some(u64::MAX >> 1))
            .validate()
            .unwrap_err();
        assert!(
            e.contains(&format!("height must be from 1 to {HST_MAX_HEIGHT}")),
            "{e}"
        );
    }

    /// The uniforms of [`builds_and_scores_as_river_does_on_shared_uniforms`]:
    /// `u_i = ((i · 0x9E3779B97F4A7C15 mod 2⁶⁴) >> 11) · 2⁻⁵³` from `i = 1`.
    fn shared_uniforms() -> impl FnMut() -> f64 {
        let mut i = 0u64;
        move || {
            i += 1;
            ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64) * TWO_M53_TEST
        }
    }
    const TWO_M53_TEST: f64 = 1.0 / ((1u64 << 53) as f64);

    /// `river.anomaly.HalfSpaceTrees` (0.26.1) built from the same uniforms:
    /// its `rng` a `random.Random` whose `random()` returns
    /// [`shared_uniforms`], so `choices` and `uniform` read them in the order
    /// `build_node` does; three trees of height 3 over the limits `(0, 1)`,
    /// `(−2, 3)`, `(10, 10.5)`, window 8. The splits in pre-order, then the
    /// scores of rows 8 to 39 of the LCG points below, each scored before
    /// it is learned. `tests/test_half_space_trees.py` recomputes both from
    /// river and holds them to these constants.
    const RIVER_SPLITS: [(u32, f64); 21] = [
        (1, -0.4237620787507361),
        (2, 10.240247584249852),
        (0, 0.6457427527495583),
        (0, 0.8109903369994111),
        (1, 0.5220108407354258),
        (2, 10.220742752749558),
        (0, 0.6067330897489694),
        (1, 1.8599033699941114),
        (1, -1.0843218465281057),
        (1, -1.631461663723903),
        (2, 10.28386171337419),
        (0, 0.7329710109982334),
        (1, 2.0858917224409557),
        (1, 2.274289936360827),
        (1, 0.643568818738959),
        (0, 0.6939613479976445),
        (1, -1.5791202310457924),
        (1, -1.1422768699509425),
        (1, 1.7975228313310663),
        (0, 0.6549516849970557),
        (0, 0.8201992692469084),
    ];
    const RIVER_SCORES: [f64; 32] = [
        0.5944444444444444,
        0.6055555555555556,
        0.8388888888888889,
        0.6388888888888888,
        0.6055555555555556,
        0.6388888888888888,
        0.7611111111111111,
        0.6388888888888888,
        0.7055555555555555,
        0.6944444444444444,
        0.6833333333333333,
        0.6722222222222223,
        0.6833333333333333,
        0.7055555555555555,
        0.6611111111111111,
        0.65,
        0.7222222222222222,
        0.7222222222222222,
        0.7333333333333334,
        0.6111111111111112,
        0.6333333333333333,
        0.7777777777777778,
        0.7777777777777778,
        0.7777777777777778,
        0.6722222222222223,
        0.6833333333333333,
        0.7611111111111111,
        0.6722222222222223,
        0.65,
        0.6944444444444444,
        0.6833333333333333,
        0.7055555555555555,
    ];

    /// The construction and the scoring match river's to the bit on shared
    /// uniforms (review 584 M20-13): Philox and Mersenne Twister draw
    /// different trees, so the trees are built here from one sequence both
    /// read.
    #[test]
    fn builds_and_scores_as_river_does_on_shared_uniforms() {
        let c = HalfSpaceTreesCfg {
            n_features: 3,
            n_trees: 3,
            height: 3,
            window_rows: Some(8),
            limits: vec![(0.0, 1.0), (-2.0, 3.0), (10.0, 10.5)],
            ..cfg()
        };
        let mut h = HalfSpaceTrees::new(c.clone()).unwrap();
        (h.feature, h.split) = build_trees_from(&c, shared_uniforms());
        fn preorder(i: usize, n_int: usize, out: &mut Vec<usize>) {
            if i < n_int {
                out.push(i);
                preorder(2 * i + 1, n_int, out);
                preorder(2 * i + 2, n_int, out);
            }
        }
        let n_int = c.n_internal();
        let mut got = Vec::new();
        for t in 0..c.n_trees {
            let mut order = Vec::new();
            preorder(0, n_int, &mut order);
            got.extend(
                order
                    .iter()
                    .map(|&i| (h.feature[t * n_int + i], h.split[t * n_int + i])),
            );
        }
        assert_eq!(got.len(), RIVER_SPLITS.len());
        for (k, (g, w)) in got.iter().zip(&RIVER_SPLITS).enumerate() {
            assert!(
                g.0 == w.0 && g.1.to_bits() == w.1.to_bits(),
                "split {k}: {g:?} vs river's {w:?}"
            );
        }
        let mut s = 12_345u64;
        for row in 0..40 {
            let x: Vec<f64> = c
                .limits
                .iter()
                .map(|&(a, b)| {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    a + (b - a) * (((s >> 11) as f64) * TWO_M53_TEST)
                })
                .collect();
            let score = h.step(&x, &[], 1.0, 1.0).pred[0];
            if row < 8 {
                assert!(score.is_nan(), "row {row}: the first window withholds");
            } else {
                let want = RIVER_SCORES[row - 8];
                assert_eq!(
                    score.to_bits(),
                    want.to_bits(),
                    "row {row}: {score} vs river's {want}"
                );
            }
        }
    }

    #[test]
    fn first_window_withholds_then_separates_anomalies_and_rebuilds_trees_on_restore() {
        let mut h = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..32 {
            let x = [0.5 + 0.01 * ((i % 5) as f64 - 2.0), 0.5];
            let s = h.step(&x, &[], 1.0, 1.0);
            assert!(
                s.pred[0].is_nan(),
                "row {i} should withhold during window 1"
            );
            assert!(h.warming() == (i < 31));
        }
        assert!(!h.warming());
        let normal_score = h.predict(&[0.5, 0.5], 1.0).pred[0];
        let outlier_score = h.predict(&[0.01, 0.99], 1.0).pred[0];
        assert!(
            outlier_score > normal_score + 0.3,
            "outlier {outlier_score} should exceed normal {normal_score}"
        );

        // Restore rebuilds splits identically without saving them.
        let saved = h.state();
        let mut restored = HalfSpaceTrees::restore(&saved).unwrap();
        assert_eq!(restored.feature, h.feature);
        assert_eq!(restored.split, h.split);
        for x in [[0.5, 0.5], [0.01, 0.99], [0.25, 0.75]] {
            assert_eq!(restored.step(&x, &[], 1.0, 1.0), h.step(&x, &[], 1.0, 1.0));
        }
    }

    #[test]
    fn weight_scaling_leaves_scores_invariant() {
        let mut h1 = HalfSpaceTrees::new(cfg()).unwrap();
        let mut h2 = HalfSpaceTrees::new(cfg()).unwrap();
        for i in 0..100 {
            let x = [
                ((i * 17) % 100) as f64 / 100.0,
                ((i * 31) % 100) as f64 / 100.0,
            ];
            let w = if i % 4 == 0 { 0.5 } else { 1.5 };
            let s1 = h1.step(&x, &[], 1.0, w);
            let s2 = h2.step(&x, &[], 1.0, w * 7.25);
            if s1.pred[0].is_nan() {
                assert!(s2.pred[0].is_nan());
            } else {
                assert!(
                    (s1.pred[0] - s2.pred[0]).abs() < 1e-13,
                    "row {i}: {} vs {}",
                    s1.pred[0],
                    s2.pred[0]
                );
                assert!((0.0..=1.0).contains(&s2.pred[0]));
            }
        }
    }

    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        let mut h = HalfSpaceTrees::new(cfg()).unwrap();
        h.step(&[0.5, 0.5], &[], 1.0, 1.0);
        let mut bad = h.clone();
        bad.l.pop();
        assert!(HalfSpaceTrees::restore(&bad.state()).is_err());

        let mut bad2 = h.clone();
        bad2.counter = bad2.cfg.window_rows.unwrap();
        assert!(HalfSpaceTrees::restore(&bad2.state()).is_err());
    }
}
