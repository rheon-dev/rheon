//! Sound `O(n)` clock-stamp shadow pre-filter for [`crate::bank::cap_prepass`]
//! and [`super::counter`].
//!
//! A clock-bounded state ring (diagnostic `ClockKernel` / `ClockHac` /
//! `ClockCoverageHac`, clocked `FeatureHealthKs`, clocked `ConformalPRing`,
//! `kalman`/`hmm` `smooth_span`, and sliding clock-window models) holds only
//! entries whose stamp lies within one span `S` of the newest row. Counting
//! every row of a large chunk as staying open simultaneously triggers the
//! full state-clone pre-pass on nearly every chunk larger than `cap / row_bytes`
//! even when the span holds only a handful of rows (`HSP-05`, `SSP-06`,
//! `§6.7.4` Tier 1).
//!
//! This module computes a mathematically sound upper bound `max_in_span(bound)`
//! on how many rows of a chunk can coexist inside one window of width `S`:
//!
//! - **O(1) fast-path skip:** callers run the eviction-free O(1) check first
//!   and only build a [`ClockShadow`] when that check trips.
//! - **Exact capped-clock recurrence:** `for_chunk` advances a clone of the
//!   stream's own [`rheon_core::ClockState`] through `advance_stamped` over the
//!   chunk's rows, so the stamps scanned are bit-for-bit identical to the
//!   stamps the stream hands its rings — including `gap_cap` rounding when
//!   `span == gap_cap` (`CLK-02`) and spans wider than `gap_cap` (`CLK-03`),
//!   as well as zero-weight and rejected rows.
//! - **Capped-gap clears:** when `bound.clears_on_gap` is true, any capped step
//!   splits the two-pointer window at that row.
//! - **Conservative fallbacks:** any non-finite or out-of-range clock value,
//!   step-back (within the chunk or against `last_clock`), session close,
//!   `label_clock`, or formula target returns `None`, falling back to the full
//!   copy pre-pass.

use std::cmp::Ordering;

use rheon_core::{ClockCfg, ClockSpanBound, ClockValue, ConformalPRing, Stamp};

use super::{ClockCol, RowPlan, Spec, Stream};

/// Underlying monotone sequence of exact stream stamps scanned by [`ClockShadow`].
enum StampSource<'a> {
    Borrowed(&'a [Stamp]),
    Owned(Vec<Stamp>),
}

impl StampSource<'_> {
    #[inline]
    fn as_slice(&self) -> &[Stamp] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

type CacheKey = (u64, Option<i128>, bool, bool, bool);

/// Validated monotone exact-stamp sequence for one group's chunk, with a tiny
/// stack cache so multiple rings sharing one span scan the stamps once.
pub(crate) struct ClockShadow<'a> {
    stamps: StampSource<'a>,
    /// Indices into `stamps` at which `advance_stamped` reported a capped step.
    capped_breaks: Vec<usize>,
    /// Exact elapsed (uncapped) stamps when the spec has a plain `embargo`.
    elapsed: Option<Vec<Stamp>>,
    rows: usize,
    cache: [Option<(CacheKey, u64)>; 4],
    cache_len: usize,
}

fn clock_len(c: &ClockCol) -> usize {
    match c {
        ClockCol::F64(v) => v.len(),
        ClockCol::Ns(v) => v.len(),
        ClockCol::I64(v) => v.len(),
    }
}

impl<'a> ClockShadow<'a> {
    /// Validate one group's chunk slice `base..base + rows` and compute the
    /// exact capped-clock (and, under `embargo`, elapsed-clock) stamps with the
    /// stream's own [`rheon_core::ClockState::advance_stamped`] recurrence.
    /// Returns `None` on any condition where the pre-filter must fall back to
    /// the full copy pre-pass (`label_clock`, formula targets, non-finite or
    /// out-of-range timestamps, step-backs, or session closes).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_chunk(
        spec: &Spec,
        cfg: &ClockCfg,
        stream: &Stream,
        clock: Option<&'a ClockCol>,
        session: Option<&'a [u64]>,
        features: Option<&crate::rows::FeatureCols>,
        weight: Option<&'a [f64]>,
        base: usize,
        rows: usize,
    ) -> Option<Self> {
        if spec.label_clock.is_some() || spec.targets.any_formula() {
            return None;
        }
        if rows == 0 {
            return Some(Self {
                stamps: StampSource::Owned(Vec::new()),
                capped_breaks: Vec::new(),
                elapsed: Some(Vec::new()),
                rows: 0,
                cache: [None; 4],
                cache_len: 0,
            });
        }
        let end = base.checked_add(rows)?;
        if let Some(c) = clock
            && end > clock_len(c)
        {
            return None;
        }
        if let Some(s) = session
            && end > s.len()
        {
            return None;
        }
        if let Some(w) = weight
            && end > w.len()
        {
            return None;
        }
        if let Some(f) = features
            && end > f.n()
        {
            return None;
        }
        // Check clock kind compatibility with the saved stream clock.
        match (clock, stream.persisted.clock.last_clock()) {
            (Some(ClockCol::F64(_)), Some(ClockValue::F64(p))) => {
                if !rheon_core::usable_clock(p) {
                    return None;
                }
            }
            (Some(ClockCol::F64(_)), Some(_))
            | (Some(ClockCol::Ns(_)), Some(ClockValue::F64(_) | ClockValue::I64(_)))
            | (Some(ClockCol::I64(_)), Some(ClockValue::F64(_) | ClockValue::Ns(_)))
            | (None, Some(_)) => return None,
            _ => {}
        }

        let need_elapsed = embargo_span(spec).is_some();
        let reads_every_row = spec.model.reads_every_row();
        let closes_on_session = spec.closes_on_session();
        let mut clock_state = stream.persisted.clock.clone();
        let mut stamps = Vec::with_capacity(rows);
        let mut capped_breaks = Vec::new();
        let mut elapsed = if need_elapsed {
            Vec::with_capacity(rows)
        } else {
            Vec::new()
        };
        let mut prev_stamp: Option<Stamp> = None;
        let mut prev_elapsed: Option<Stamp> = None;

        for ri in 0..rows {
            let i = base + ri;
            let w = weight.map(|w| w[i]);
            // A zero-weight row counts in no clock and enters no ring or
            // embargo buffer (hard rule 9).
            if w == Some(0.0) {
                continue;
            }
            let accept = reads_every_row
                || (features.is_none_or(|f| f.usable_at(i))
                    && w.is_none_or(rheon_core::usable_weight));
            let c = clock.map(|c| c.at(i));
            if let Some(ClockValue::F64(t)) = c
                && !rheon_core::usable_clock(t)
            {
                return None;
            }
            let sess = session.map(|s| s[i]);
            let adv = clock_state.advance_stamped(cfg, &stream.shared.exact_caps, c, sess, accept);
            if adv.backwards.is_some() || adv.skipped_step_back || adv.reset {
                return None;
            }
            if closes_on_session && adv.session_changed {
                return None;
            }
            if accept {
                let st = adv.stamp?;
                if !st.is_finite() {
                    return None;
                }
                if let Some(p) = prev_stamp
                    && !matches!(
                        st.since(p).partial_cmp(&0.0),
                        Some(Ordering::Equal | Ordering::Greater)
                    )
                {
                    return None;
                }
                if adv.capped {
                    capped_breaks.push(stamps.len());
                }
                stamps.push(st);
                prev_stamp = Some(st);
                if need_elapsed {
                    let est = adv.elapsed_stamp?;
                    if !est.is_finite() {
                        return None;
                    }
                    if let Some(p) = prev_elapsed
                        && !matches!(
                            est.since(p).partial_cmp(&0.0),
                            Some(Ordering::Equal | Ordering::Greater)
                        )
                    {
                        return None;
                    }
                    elapsed.push(est);
                    prev_elapsed = Some(est);
                }
            }
        }
        Some(Self {
            stamps: StampSource::Owned(stamps),
            capped_breaks,
            elapsed: need_elapsed.then_some(elapsed),
            rows,
            cache: [None; 4],
            cache_len: 0,
        })
    }

    /// Build a shadow over already-scheduled `plan.learn` stamps for
    /// [`Stream::follow_counter`]. Returns `None` if any plan resets, lacks a
    /// finite stamp, or steps backward.
    pub(crate) fn from_learn_stamps(stamps: &'a [Stamp]) -> Option<Self> {
        let mut prev: Option<Stamp> = None;
        for &st in stamps {
            if !st.is_finite() {
                return None;
            }
            if let Some(p) = prev
                && !matches!(
                    st.since(p).partial_cmp(&0.0),
                    Some(Ordering::Equal | Ordering::Greater)
                )
            {
                return None;
            }
            prev = Some(st);
        }
        Some(Self {
            stamps: StampSource::Borrowed(stamps),
            capped_breaks: Vec::new(),
            elapsed: None,
            rows: stamps.len(),
            cache: [None; 4],
            cache_len: 0,
        })
    }

    /// Number of rows covered by this shadow.
    #[inline]
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Sound upper bound on how many chunk rows can simultaneously sit inside
    /// a capped-clock ring described by `bound`.
    pub(crate) fn max_in_span(&mut self, bound: ClockSpanBound) -> u64 {
        let n = self.stamps.as_slice().len();
        if n == 0 {
            return 0;
        }
        if !(bound.span.is_finite() && bound.span > 0.0) {
            return n as u64;
        }
        self.cached_max_window(
            bound.span,
            bound.span_ns,
            bound.inclusive,
            bound.clears_on_gap,
            false,
        )
    }

    /// Sound upper bound on how many chunk rows can simultaneously wait in the
    /// `embargo` buffer (elapsed clock, never capped by `gap_cap`).
    pub(crate) fn max_in_elapsed_span(&mut self, span: f64, span_ns: Option<i128>) -> u64 {
        let Some(ref el) = self.elapsed else {
            return self.rows as u64;
        };
        if el.is_empty() {
            return 0;
        }
        if !(span.is_finite() && span > 0.0) {
            return el.len() as u64;
        }
        self.cached_max_window(span, span_ns, false, false, true)
    }

    fn cached_max_window(
        &mut self,
        span: f64,
        span_ns: Option<i128>,
        inclusive: bool,
        clears_on_gap: bool,
        elapsed: bool,
    ) -> u64 {
        let key: CacheKey = (span.to_bits(), span_ns, inclusive, clears_on_gap, elapsed);
        for entry in self.cache[..self.cache_len].iter().flatten() {
            if entry.0 == key {
                return entry.1;
            }
        }
        let max_count = if elapsed {
            let s = self.elapsed.as_deref().unwrap_or(&[]);
            scan_stamps(s, &[], false, span, span_ns, inclusive)
        } else {
            scan_stamps(
                self.stamps.as_slice(),
                &self.capped_breaks,
                clears_on_gap,
                span,
                span_ns,
                inclusive,
            )
        };
        if self.cache_len < self.cache.len() {
            self.cache[self.cache_len] = Some((key, max_count));
            self.cache_len += 1;
        }
        max_count
    }
}

fn scan_stamps(
    s: &[Stamp],
    capped_breaks: &[usize],
    clears_on_gap: bool,
    span: f64,
    span_ns: Option<i128>,
    inclusive: bool,
) -> u64 {
    if s.is_empty() {
        return 0;
    }
    let mut left = 0usize;
    let mut best = 1usize;
    let mut brk = 0usize;
    for (right, &sr) in s.iter().enumerate() {
        if clears_on_gap {
            while brk < capped_breaks.len() && capped_breaks[brk] < right {
                brk += 1;
            }
            if brk < capped_breaks.len() && capped_breaks[brk] == right {
                left = right;
            }
        }
        while left < right && left_expired(sr.cmp_span_ns(s[left], span, span_ns), inclusive) {
            left += 1;
        }
        best = best.max(right - left + 1);
    }
    best as u64
}

#[inline]
fn left_expired(ord: Ordering, inclusive: bool) -> bool {
    if inclusive {
        ord == Ordering::Greater
    } else {
        ord != Ordering::Less
    }
}

/// Extract the embargo duration `(units, ns)` if `spec` delays rows via a plain
/// `embargo` (no `label_clock`, no formula target).
fn embargo_span(spec: &Spec) -> Option<(f64, Option<i128>)> {
    if spec.label_clock.is_some() || spec.targets.any_formula() {
        return None;
    }
    let emb = spec.embargo.as_ref()?;
    let ns = match emb {
        crate::span::Span::Duration(d) => Some(i128::from(d.nanos)),
        crate::span::Span::Units(_) => None,
    };
    Some((emb.value(), ns))
}

impl Stream {
    /// Whether `rows` rows at `base..base + rows` could take any capped state
    /// on this group past its cap (models, clocked conformal p-rings,
    /// diagnostic/calibration clock rings, feature KS rings, held rows, or the
    /// group counter), using the O(1) naive check as a fast path and the sound
    /// O(n) [`ClockShadow`] pre-filter only when the naive bound trips.
    #[cold]
    #[inline(never)]
    pub fn chunk_cap_at_risk(
        &self,
        spec: &Spec,
        cfg: &ClockCfg,
        clock: Option<&ClockCol>,
        session: Option<&[u64]>,
        base: usize,
        rows: usize,
    ) -> bool {
        self.chunk_cap_at_risk_with(spec, cfg, clock, session, None, None, base, rows)
    }

    /// [`Self::chunk_cap_at_risk`] with the chunk's feature and weight columns
    /// so zero-weight and rejected rows advance the shadow clock identically to
    /// [`Stream::schedule`].
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chunk_cap_at_risk_with(
        &self,
        spec: &Spec,
        cfg: &ClockCfg,
        clock: Option<&ClockCol>,
        session: Option<&[u64]>,
        features: Option<&crate::rows::FeatureCols>,
        weight: Option<&[f64]>,
        base: usize,
        rows: usize,
    ) -> bool {
        let state_risk = self.could_pass_state_cap(rows);
        let held_risk = self.held_rows_could_pass(spec, rows);
        let counter_risk = self.counter_could_pass_chunk(spec, rows);
        if !state_risk && !held_risk && !counter_risk {
            return false;
        }
        let Some(mut shadow) = ClockShadow::for_chunk(
            spec, cfg, self, clock, session, features, weight, base, rows,
        ) else {
            return true;
        };
        (state_risk && self.could_pass_state_cap_with(&mut shadow))
            || (held_risk && self.held_rows_could_pass_with(spec, &mut shadow))
            || (counter_risk && self.counter_could_pass_chunk_with(spec, &mut shadow))
    }

    /// Shadow-tightened version of [`Self::could_pass_state_cap`].
    pub(super) fn could_pass_state_cap_with(&self, shadow: &mut ClockShadow<'_>) -> bool {
        let pending = self.persisted.pending.len() as u64;
        let naive = (shadow.rows() as u64).saturating_add(pending);
        let pass = |held: u64, row: u64, cap: u64, add: u64| {
            held.saturating_add(row.saturating_mul(add)) > cap
        };
        let model_risk = self.models.iter().any(|(_, m)| {
            let (Some((held, cap)), Some(row)) = (m.held_state(), m.state_row_bytes()) else {
                return false;
            };
            if !pass(held, row, cap, naive) {
                return false;
            }
            let add = match m.state_clock_span() {
                Some(bound) => shadow.max_in_span(bound).saturating_add(pending),
                None => naive,
            };
            pass(held, row, cap, add)
        });
        if model_risk {
            return true;
        }
        let cp_row = ConformalPRing::bytes_for(1) - ConformalPRing::bytes_for(0);
        let cp_risk = self.persisted.conformal_p.iter().flatten().any(|r| {
            let Some((span, span_ns)) = r.clock_span() else {
                return false;
            };
            let (held, cap) = (r.state_bytes(), r.cap_bytes());
            if !pass(held, cp_row, cap, naive) {
                return false;
            }
            let bound = ClockSpanBound {
                span,
                span_ns,
                inclusive: false,
                clears_on_gap: false,
            };
            let add = shadow.max_in_span(bound).saturating_add(pending);
            pass(held, cp_row, cap, add)
        });
        if cp_risk {
            return true;
        }
        self.persisted.checks.iter().any(|c| {
            (c.clock_could_pass(naive)
                && c.clock_could_pass_bounded(pending, |b| shadow.max_in_span(b)))
                || (c.ks_could_pass(naive)
                    && c.ks_could_pass_bounded(pending, |b| shadow.max_in_span(b)))
        })
    }

    /// Shadow-tightened version of [`Self::held_rows_could_pass`] under plain
    /// `embargo`.
    pub(super) fn held_rows_could_pass_with(
        &self,
        spec: &Spec,
        shadow: &mut ClockShadow<'_>,
    ) -> bool {
        let Some((e_span, e_ns)) = embargo_span(spec) else {
            return self.held_rows_could_pass(spec, shadow.rows());
        };
        let peak_added = shadow.max_in_elapsed_span(e_span, e_ns);
        let by_rows = spec.held_rows_bound().is_some_and(|max| {
            (self.persisted.pending.len() as u64).saturating_add(peak_added) > max
        });
        let by_bytes = spec.holds_rows()
            && spec.max_held_rows.is_none()
            && self.held_rows_cap(spec).is_some_and(|cap| {
                self.held_row_bytes()
                    .saturating_add(self.held_row_bound(spec).saturating_mul(peak_added))
                    > cap
            });
        by_rows || by_bytes
    }

    /// Shadow-tightened version of [`Self::counter_could_pass_chunk`].
    pub(super) fn counter_could_pass_chunk_with(
        &self,
        spec: &Spec,
        shadow: &mut ClockShadow<'_>,
    ) -> bool {
        let Some(c) = self.counter else {
            return false;
        };
        let pending = self.persisted.pending.len() as u64;
        let held_added = if self.counter_holds_rows() {
            match embargo_span(spec) {
                Some((e_span, e_ns)) => {
                    let peak_added = shadow.max_in_elapsed_span(e_span, e_ns);
                    self.held_row_bound(spec).saturating_mul(peak_added)
                }
                None => self
                    .held_row_bound(spec)
                    .saturating_mul(shadow.rows() as u64),
            }
        } else {
            0
        };
        self.counter_could_pass_bounded(spec, pending, c.cap, shadow, held_added)
    }

    /// Shadow-tightened version of `counter_could_pass` for
    /// [`Stream::follow_counter`] over already-scheduled `plans`.
    pub(super) fn counter_plans_could_pass_bounded(
        &self,
        spec: &Spec,
        plans: &[RowPlan],
        before: usize,
        line: u64,
    ) -> bool {
        if self.counter.is_none() {
            return false;
        }
        if !self.counter_could_pass(spec, plans.len(), line) {
            return false;
        }
        if spec.label_clock.is_some() || spec.targets.any_formula() || plans.iter().any(|p| p.reset)
        {
            return true;
        }
        let mut learn_stamps = Vec::new();
        for p in plans {
            if p.learn {
                match p.stamp {
                    Some(st) => learn_stamps.push(st),
                    None => return true,
                }
            }
        }
        let Some(mut shadow) = ClockShadow::from_learn_stamps(&learn_stamps) else {
            return true;
        };
        let held_added = if self.counter_holds_rows() {
            let mut cur = before;
            let mut peak = before;
            for p in plans {
                if !p.direct() {
                    cur = cur.saturating_sub(1);
                }
                if p.buffered {
                    cur += 1;
                    peak = peak.max(cur);
                }
            }
            self.held_row_bound(spec)
                .saturating_mul(peak as u64)
                .saturating_sub(self.held_row_bytes())
        } else {
            0
        };
        // `learn_stamps` already contains every pending row released in `plans`.
        self.counter_could_pass_bounded(spec, 0, line, &mut shadow, held_added)
    }

    fn counter_could_pass_bounded(
        &self,
        spec: &Spec,
        pending: u64,
        line: u64,
        shadow: &mut ClockShadow<'_>,
        held_added_bytes: u64,
    ) -> bool {
        let Some(c) = self.counter else {
            return false;
        };
        let naive = (shadow.rows() as u64).saturating_add(pending);
        let mut peak = self.counter_bytes().saturating_add(held_added_bytes);
        if c.models {
            for (_, m) in &self.models {
                if m.held_state().is_some() {
                    let Some(row) = m.state_row_bytes() else {
                        return true;
                    };
                    let add = match m.state_clock_span() {
                        Some(bound) => shadow.max_in_span(bound).saturating_add(pending),
                        None => naive,
                    };
                    peak = peak.saturating_add(row.saturating_mul(add));
                }
            }
        }
        let cp_row = ConformalPRing::bytes_for(1) - ConformalPRing::bytes_for(0);
        for r in self.persisted.conformal_p.iter().flatten() {
            if let Some((span, span_ns)) = r.clock_span() {
                let bound = ClockSpanBound {
                    span,
                    span_ns,
                    inclusive: false,
                    clears_on_gap: false,
                };
                let add = shadow.max_in_span(bound).saturating_add(pending);
                peak = peak.saturating_add(cp_row.saturating_mul(add));
            }
        }
        for ch in &self.persisted.checks {
            peak =
                peak.saturating_add(ch.clock_max_added_bytes(pending, |b| shadow.max_in_span(b)));
            peak = peak.saturating_add(ch.ks_max_added_bytes(pending, |b| shadow.max_in_span(b)));
        }
        let _ = spec;
        peak > line
    }
}
