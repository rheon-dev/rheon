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
//! - **Zero-weight and skipped rows counted:** counting every chunk row can
//!   only over-estimate occupancy.
//! - **Gap-cap soundness:** when a ring clears on a capped gap
//!   (`bound.clears_on_gap`), no two coexisting entries can span a capped step,
//!   so raw timestamps equal capped stamps between any two coexisting rows.
//!   When a ring does *not* clear on a capped gap, raw timestamps remain a
//!   sound upper bound whenever `span <= gap_cap` (strictly `< gap_cap` when
//!   `bound.inclusive`), because `min(x, C) + min(y, C) >= min(x + y, C)`
//!   implies any raw separation past `span` also has capped separation past
//!   `span` regardless of skipped or zero-weight rows in between; otherwise we
//!   conservatively return the full chunk length.
//! - **Conservative fallbacks:** any non-finite or out-of-range clock value,
//!   step-back (within the chunk or against `last_clock`), `label_clock`, or
//!   formula target returns `None`, falling back to the full copy pre-pass.

use std::cmp::Ordering;

use rheon_core::{ClockCfg, ClockSpanBound, ClockValue, ConformalPRing, Stamp};

use super::{ClockCol, RowPlan, Spec, Stream};

/// Underlying monotone sequence of clock positions scanned by [`ClockShadow`].
enum ClockSlice<'a> {
    RowCount,
    F64(&'a [f64]),
    Ns(&'a [i64]),
    I64(&'a [i64]),
    Stamps(&'a [Stamp]),
}

type CacheKey = (u64, Option<i128>, bool, bool);

/// Validated monotone clock slice for one group's chunk, with a tiny stack
/// cache so multiple rings sharing one span scan the clock column once.
pub(crate) struct ClockShadow<'a> {
    clock: ClockSlice<'a>,
    rows: usize,
    gap_cap: f64,
    gap_cap_ns: Option<i128>,
    has_session_change: bool,
    cache: [Option<(CacheKey, u64)>; 4],
    cache_len: usize,
}

impl<'a> ClockShadow<'a> {
    /// Validate one group's chunk slice `base..base + rows` and prepare a
    /// sound shadow bound. Returns `None` on any condition where a raw-clock
    /// two-pointer bound cannot be proven sound (`label_clock`, formula
    /// targets, non-finite/out-of-range timestamps, or step-backs).
    pub(crate) fn for_chunk(
        spec: &Spec,
        cfg: &ClockCfg,
        stream: &Stream,
        clock: Option<&'a ClockCol>,
        session: Option<&'a [u64]>,
        base: usize,
        rows: usize,
    ) -> Option<Self> {
        if spec.label_clock.is_some() || spec.targets.any_formula() {
            return None;
        }
        if rows == 0 {
            return Some(Self {
                clock: ClockSlice::RowCount,
                rows: 0,
                gap_cap: cfg.gap_cap,
                gap_cap_ns: stream.shared.exact_caps.gap_cap_ns.map(i128::from),
                has_session_change: false,
                cache: [None; 4],
                cache_len: 0,
            });
        }
        let clock_slice = match clock {
            Some(ClockCol::F64(v)) => {
                let slice = v.get(base..base + rows)?;
                let mut prev = match stream.persisted.clock.last_clock() {
                    Some(ClockValue::F64(p)) => {
                        if !rheon_core::usable_clock(p) {
                            return None;
                        }
                        Some(p)
                    }
                    Some(_) => return None,
                    None => None,
                };
                for &t in slice {
                    if !rheon_core::usable_clock(t) {
                        return None;
                    }
                    if let Some(p) = prev
                        && t < p
                    {
                        return None;
                    }
                    prev = Some(t);
                }
                ClockSlice::F64(slice)
            }
            Some(ClockCol::Ns(v)) => {
                let slice = v.get(base..base + rows)?;
                let mut prev = match stream.persisted.clock.last_clock() {
                    Some(ClockValue::Ns(p)) => Some(p),
                    Some(_) => return None,
                    None => None,
                };
                for &t in slice {
                    if let Some(p) = prev
                        && t < p
                    {
                        return None;
                    }
                    prev = Some(t);
                }
                ClockSlice::Ns(slice)
            }
            Some(ClockCol::I64(v)) => {
                let slice = v.get(base..base + rows)?;
                let mut prev = match stream.persisted.clock.last_clock() {
                    Some(ClockValue::I64(p)) => Some(p),
                    Some(_) => return None,
                    None => None,
                };
                for &t in slice {
                    if let Some(p) = prev
                        && t < p
                    {
                        return None;
                    }
                    prev = Some(t);
                }
                ClockSlice::I64(slice)
            }
            None => {
                if stream.persisted.clock.last_clock().is_some() {
                    return None;
                }
                ClockSlice::RowCount
            }
        };
        let has_session_change = match session {
            Some(s) => {
                let slice = s.get(base..base + rows)?;
                let mut prev = stream
                    .persisted
                    .clock
                    .prev_session()
                    .or_else(|| slice.first().copied());
                let mut changed = false;
                for &v in slice {
                    if prev != Some(v) {
                        changed = true;
                        break;
                    }
                    prev = Some(v);
                }
                changed
            }
            None => false,
        };
        Some(Self {
            clock: clock_slice,
            rows,
            gap_cap: cfg.gap_cap,
            gap_cap_ns: stream.shared.exact_caps.gap_cap_ns.map(i128::from),
            has_session_change,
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
            clock: ClockSlice::Stamps(stamps),
            rows: stamps.len(),
            gap_cap: f64::INFINITY,
            gap_cap_ns: None,
            has_session_change: false,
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
        if self.rows == 0 {
            return 0;
        }
        if !(bound.span.is_finite() && bound.span > 0.0) {
            return self.rows as u64;
        }
        if !matches!(self.clock, ClockSlice::Stamps(_))
            && !bound.clears_on_gap
            && (self.has_session_change || !self.span_within_gap_cap(bound))
        {
            return self.rows as u64;
        }
        self.cached_max_window(bound.span, bound.span_ns, bound.inclusive, false)
    }

    /// Sound upper bound on how many chunk rows can simultaneously wait in the
    /// `embargo` buffer (elapsed clock, never capped by `gap_cap`).
    pub(crate) fn max_in_elapsed_span(&mut self, span: f64, span_ns: Option<i128>) -> u64 {
        if self.rows == 0 {
            return 0;
        }
        if self.has_session_change || !(span.is_finite() && span > 0.0) {
            return self.rows as u64;
        }
        self.cached_max_window(span, span_ns, false, true)
    }

    fn span_within_gap_cap(&self, bound: ClockSpanBound) -> bool {
        match (&self.clock, bound.span_ns, self.gap_cap_ns) {
            (ClockSlice::Stamps(_), _, _) => true,
            (ClockSlice::Ns(_), Some(s_ns), Some(g_ns)) => {
                if bound.inclusive {
                    s_ns < g_ns
                } else {
                    s_ns <= g_ns
                }
            }
            _ => {
                if bound.inclusive {
                    bound.span < self.gap_cap
                } else {
                    bound.span <= self.gap_cap
                }
            }
        }
    }

    fn cached_max_window(
        &mut self,
        span: f64,
        span_ns: Option<i128>,
        inclusive: bool,
        elapsed: bool,
    ) -> u64 {
        let key: CacheKey = (span.to_bits(), span_ns, inclusive, elapsed);
        for entry in self.cache[..self.cache_len].iter().flatten() {
            if entry.0 == key {
                return entry.1;
            }
        }
        let max_count = self.scan_max_window(span, span_ns, inclusive);
        if self.cache_len < self.cache.len() {
            self.cache[self.cache_len] = Some((key, max_count));
            self.cache_len += 1;
        }
        max_count
    }

    fn scan_max_window(&self, span: f64, span_ns: Option<i128>, inclusive: bool) -> u64 {
        match self.clock {
            ClockSlice::RowCount => {
                if span >= self.rows as f64 {
                    return self.rows as u64;
                }
                let cap = if inclusive {
                    (span.floor() as u64).saturating_add(1)
                } else {
                    (span.ceil() as u64).max(1)
                };
                cap.min(self.rows as u64)
            }
            ClockSlice::F64(s) => {
                let mut left = 0usize;
                let mut best = 1usize;
                if inclusive {
                    for (right, &t) in s.iter().enumerate() {
                        while left < right && t - s[left] > span {
                            left += 1;
                        }
                        best = best.max(right - left + 1);
                    }
                } else {
                    for (right, &t) in s.iter().enumerate() {
                        while left < right && t - s[left] >= span {
                            left += 1;
                        }
                        best = best.max(right - left + 1);
                    }
                }
                best as u64
            }
            ClockSlice::Ns(s) => {
                let mut left = 0usize;
                let mut best = 1usize;
                if let Some(w) = span_ns {
                    if inclusive {
                        for (right, &t) in s.iter().enumerate() {
                            let tr = i128::from(t);
                            while left < right && tr - i128::from(s[left]) > w {
                                left += 1;
                            }
                            best = best.max(right - left + 1);
                        }
                    } else {
                        for (right, &t) in s.iter().enumerate() {
                            let tr = i128::from(t);
                            while left < right && tr - i128::from(s[left]) >= w {
                                left += 1;
                            }
                            best = best.max(right - left + 1);
                        }
                    }
                } else {
                    for (right, &t) in s.iter().enumerate() {
                        let sr = Stamp::Ns(i128::from(t));
                        while left < right
                            && left_expired(
                                sr.cmp_span(Stamp::Ns(i128::from(s[left])), span),
                                inclusive,
                            )
                        {
                            left += 1;
                        }
                        best = best.max(right - left + 1);
                    }
                }
                best as u64
            }
            ClockSlice::I64(s) => {
                let mut left = 0usize;
                let mut best = 1usize;
                for (right, &t) in s.iter().enumerate() {
                    let sr = Stamp::Int(i128::from(t), 0.0);
                    while left < right
                        && left_expired(
                            sr.cmp_span(Stamp::Int(i128::from(s[left]), 0.0), span),
                            inclusive,
                        )
                    {
                        left += 1;
                    }
                    best = best.max(right - left + 1);
                }
                best as u64
            }
            ClockSlice::Stamps(s) => {
                let mut left = 0usize;
                let mut best = 1usize;
                for (right, &sr) in s.iter().enumerate() {
                    while left < right
                        && left_expired(sr.cmp_span_ns(s[left], span, span_ns), inclusive)
                    {
                        left += 1;
                    }
                    best = best.max(right - left + 1);
                }
                best as u64
            }
        }
    }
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
        let state_risk = self.could_pass_state_cap(rows);
        let held_risk = self.held_rows_could_pass(spec, rows);
        let counter_risk = self.counter_could_pass_chunk(spec, rows);
        if !state_risk && !held_risk && !counter_risk {
            return false;
        }
        let Some(mut shadow) = ClockShadow::for_chunk(spec, cfg, self, clock, session, base, rows)
        else {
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
