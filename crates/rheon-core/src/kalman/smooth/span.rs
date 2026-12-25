//! The fixed-lag smoother on the clock, `smooth_span = Δ`: for each
//! observation `n`, the estimate of the coefficients at `n` given every row
//! learned before the clock reached `p(n) + Δ`, `p(n)` the observation's
//! stamp. A file of its own beside the rows form (`smooth_lag`), whose ring
//! and backward pass it shares.
//!
//! **The value.** It is the whole-prefix Rauch-Tung-Striebel smoother of
//! `kalman/smooth.rs` read at `n`, run from the filter's pair at the newest
//! observation learned before the span closed. No state between
//! observations is read: the process noise of a gap is charged once for
//! the whole gap, so a split gap would be the smoother of a filter with
//! less noise than the one that made the predictions.
//!
//! **When.** The span of `n` closes on the first row of positive weight
//! whose stamp is at least `Δ` past `p(n)`, decided on the exact stamps
//! ([`Stamp::cmp_span`]), and its value is read before that row is
//! predicted. So the row that carries it is never in it, and a row that
//! teaches nothing -- a row of weight 0, which closes nothing, or a null
//! target, which may close spans but adds no observation -- moves no value.
//! A row that ends a gap may close many spans and a row in a dense stretch
//! none: the values wait in `closed` until the caller takes them, so none
//! is dropped. Observations that close together share one backward pass.
//! On a row clock `smooth_span = D` is the rows form's `smooth_lag = D - 1`
//! to the bit, carried one row later.
//!
//! **Under a delay** the caller closes the spans before each release with
//! the release's own stamp and `Δ - embargo` ([`Kalman::span_close_at`]):
//! the value holds the rows known before `p(n) + Δ`.
//!
//! **The ring** holds the observations learned in the last `Δ` of clock and
//! each one's stamp, so its size is the data's: it is checked as each
//! observation goes in against `max_state_bytes` (`clock_span::HeldCap`),
//! with a warning past half of the cap and a refusal past it. One
//! observation of a covariance takes [`Kalman::span_obs_bytes`]: the
//! rows form's slot (`smoother_bytes` at a lag of 1) and 24 bytes for its
//! stamp.

use std::cmp::Ordering;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::{Ring, SmoothedRow, Smoother, Work, full_of};
use crate::Stamp;
use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place};
use crate::kalman::Kalman;

/// The span form's own state beside the ring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::kalman) struct Span {
    /// `Δ`, in clock units: seconds on a temporal clock.
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub(super) span: f64,
    /// The model's place on the clock, each row's stamp read from it.
    pub(super) place: Place,
    /// Each covariance's open observations' stamps, oldest first: its
    /// slots' and then its pending pair's.
    pub(super) stamps: Vec<VecDeque<Stamp>>,
    /// The bytes an observation would have taken the ring to, past the cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) over: Option<u64>,
    /// The half-of-the-cap warning was raised.
    #[serde(default)]
    pub(super) warned: bool,
    /// Values closed and not yet taken by the caller, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) closed: Vec<SmoothedRow>,
    /// The cap the caller holds the ring to; the default where none.
    #[serde(skip)]
    pub(super) cap: Option<u64>,
    /// The warning raised and not yet taken.
    #[serde(skip)]
    pub(super) warning: Option<u64>,
    /// The row's stamp, from its `begin` to its observation.
    #[serde(skip)]
    pub(super) row: Option<Stamp>,
    /// `Δ` in exact integer nanoseconds on a temporal clock (derived from the
    /// spec, not persisted).
    #[serde(skip)]
    pub(super) span_ns: Option<i128>,
}

impl PartialEq for Span {
    fn eq(&self, o: &Self) -> bool {
        self.span.to_bits() == o.span.to_bits()
            && self.place == o.place
            && self.stamps == o.stamps
            && self.over == o.over
            && self.warned == o.warned
            && self.closed.len() == o.closed.len()
            && self
                .closed
                .iter()
                .zip(&o.closed)
                .all(|(a, b)| same_row(a, b))
    }
}

/// Two values the same to the bit, NaN included.
fn same_row(a: &SmoothedRow, b: &SmoothedRow) -> bool {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    a.target == b.target
        && a.label == b.label
        && a.held == b.held
        && bits(&a.coef) == bits(&b.coef)
        && bits(&a.var) == bits(&b.var)
}

impl Span {
    pub(super) fn new(span: f64, rings: usize) -> Self {
        Self {
            span,
            place: Place::default(),
            stamps: vec![VecDeque::new(); rings],
            over: None,
            warned: false,
            closed: Vec::new(),
            cap: None,
            warning: None,
            row: None,
            span_ns: None,
        }
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    fn cap(&self) -> u64 {
        self.cap.unwrap_or(DEFAULT_STATE_BYTES)
    }

    fn open(&self) -> u64 {
        self.stamps.iter().map(|d| d.len() as u64).sum()
    }

    /// Whether a loaded span form fits its ring: a positive span, a stamp
    /// for each open observation, and closed values of `per` targets'
    /// `k` coefficients.
    pub(super) fn fits(&self, s: &Smoother, k: usize) -> bool {
        let var = if s.se { k } else { 0 };
        self.span > 0.0
            && self.span.is_finite()
            && self.stamps.len() == s.rings.len()
            && s.rings.iter().zip(&self.stamps).all(|(r, st)| {
                st.len() == r.slots.len() + usize::from(r.pending.is_some())
                    && st.iter().all(|x| x.is_finite())
            })
            && self
                .closed
                .iter()
                .all(|r| r.coef.len() == k && r.var.len() == var)
    }
}

impl Smoother {
    /// A smoother of the span form, `span` clock units: no lag.
    pub(in crate::kalman) fn new_span(span: f64, se: bool, rings: usize) -> Self {
        let mut s = Self::new(0, se, rings);
        s.span = Some(Box::new(Span::new(span, rings)));
        s
    }
}

impl Kalman {
    /// This filter with a fixed-lag smoother of `span` clock units (the
    /// module docs), keeping the smoothed variances when `se`. Refused at a
    /// span that is not a positive number, and under the square root's
    /// covariance form.
    pub fn with_span_smoother(mut self, span: f64, se: bool) -> Result<Self, String> {
        if !(span > 0.0 && span.is_finite()) {
            return Err(format!(
                "kalman: smooth_span must be a positive number of clock units, but it is \
                 {span}. Set it to the span of the clock after a row to smooth it with, or leave \
                 it out for no smoother."
            ));
        }
        self = self.with_smoother(1, se)?;
        self.smoother = Some(Box::new(Smoother::new_span(span, se, self.p.len())));
        Ok(self)
    }

    /// The smoother's span in clock units, under `smooth_span`.
    pub fn smooth_span(&self) -> Option<f64> {
        self.span_parts().map(|s| s.span)
    }

    fn span_parts(&self) -> Option<&Span> {
        self.smoother.as_deref().and_then(|s| s.span.as_deref())
    }

    fn span_parts_mut(&mut self) -> Option<&mut Span> {
        self.smoother
            .as_deref_mut()
            .and_then(|s| s.span.as_deref_mut())
    }

    /// The bytes one observation of a covariance takes in the span form's
    /// ring: the rows form's slot and its stamp.
    pub fn span_obs_bytes(&self) -> u64 {
        self.obs_bytes(self.smooth_se())
    }

    /// [`Self::span_obs_bytes`] with the variances kept or not: the
    /// smoother is out of the model while a row steps it.
    fn obs_bytes(&self, se: bool) -> u64 {
        let rings = self.p.len().max(1) as u64;
        Self::smoother_bytes(
            self.cfg.k_total(),
            self.cfg.n_targets,
            self.cfg.share_p,
            self.cfg.standardize,
            1,
            se,
        ) / rings
            + 24
    }

    /// The next row's stamp, for the span form's place.
    pub(in crate::kalman) fn span_stamp_next(&mut self, stamp: Stamp) {
        if let Some(sp) = self.span_parts_mut() {
            sp.place.hand(stamp);
        }
    }

    /// The row's place, stepped as the row begins, and, for a row of
    /// positive weight, every span it closes, read before the row.
    pub(super) fn span_begin(&self, s: &mut Smoother, d_clock: f64, weight: f64) {
        let Some(sp) = s.span.as_deref_mut() else {
            return;
        };
        let now = sp.place.step(d_clock);
        sp.row = Some(now);
        let span = sp.span;
        let span_ns = sp.span_ns;
        if weight > 0.0 {
            self.span_close(s, now, span, span_ns);
        }
    }

    /// Set the span's exact length in nanoseconds for temporal clocks.
    pub fn span_set_ns(&mut self, ns: Option<i128>) {
        if let Some(sp) = self.span_parts_mut() {
            sp.span_ns = ns;
        }
    }

    /// Close every observation whose stamp `now` is at least
    /// `smooth_span - delay` past: the caller's close before a release under
    /// an `embargo` of `delay`, or before a row only scored (`delay = 0`).
    pub fn span_close_at(&mut self, now: Stamp, delay: f64) {
        self.span_close_at_ns(now, delay, None);
    }

    /// [`Self::span_close_at`] with an exact nanosecond threshold `len_ns`
    /// (`span_ns - delay_ns`) for temporal clocks, avoiding `f64` rounding on
    /// exact `D - E` ties.
    pub fn span_close_at_ns(&mut self, now: Stamp, delay: f64, len_ns: Option<i128>) {
        let Some(mut s) = self.smoother.take() else {
            return;
        };
        if let Some(span) = s.span.as_deref().map(|sp| sp.span) {
            self.span_close(&mut s, now, span - delay, len_ns);
        }
        self.smoother = Some(s);
    }

    /// Close every observation still open in every covariance's span ring,
    /// using only rows already learned (e.g. before a stream reset).
    pub fn span_close_all(&mut self) {
        let Some(mut s) = self.smoother.take() else {
            return;
        };
        let se = s.se;
        let Smoother {
            rings,
            row: w,
            span,
            ..
        } = &mut *s;
        if let Some(Span { stamps, closed, .. }) = span.as_deref_mut() {
            for (pi, (ring, ring_stamps)) in rings.iter_mut().zip(stamps.iter_mut()).enumerate() {
                let count = ring_stamps.len();
                if count == 0 || ring.pending.is_none() {
                    continue;
                }
                self.span_values_into(ring, pi, count, se, w, closed);
                for _ in 0..count {
                    if ring.slots.pop_front().is_none() {
                        ring.pending = None;
                    }
                }
                ring_stamps.drain(..count);
            }
        }
        self.smoother = Some(s);
    }

    /// Prepend previously closed span values (e.g. closed just before a
    /// reset) ahead of any values already waiting to be written.
    pub fn push_span_closed(&mut self, mut rows: Vec<SmoothedRow>) {
        if rows.is_empty() {
            return;
        }
        if let Some(sp) = self.span_parts_mut() {
            rows.append(&mut sp.closed);
            sp.closed = rows;
        }
    }

    /// Close the observations `now` is at least `len` (or `len_ns` on a
    /// temporal clock) past, oldest first, each covariance's in one pass.
    ///
    /// Marked `#[inline(never)]` without `#[cold]` so callers like
    /// `#[cold] smooth_begin` do not force size-optimized codegen onto the
    /// span-closing pass.
    #[inline(never)]
    fn span_close(&self, s: &mut Smoother, now: Stamp, len: f64, len_ns: Option<i128>) {
        let se = s.se;
        let Smoother {
            rings,
            row: w,
            span,
            ..
        } = s;
        let Some(sp) = span.as_deref_mut() else {
            return;
        };
        let Span { stamps, closed, .. } = sp;
        for (pi, (ring, ring_stamps)) in rings.iter_mut().zip(stamps.iter_mut()).enumerate() {
            let count = ring_stamps
                .iter()
                .take_while(|&&st| now.cmp_span_ns(st, len, len_ns) != Ordering::Less)
                .count();
            if count == 0 || ring.pending.is_none() {
                continue;
            }
            self.span_values_into(ring, pi, count, se, w, closed);
            for _ in 0..count {
                if ring.slots.pop_front().is_none() {
                    ring.pending = None;
                }
            }
            ring_stamps.drain(..count);
        }
    }

    /// Append covariance `pi`'s oldest `count` smoothed observations given
    /// every row so far into `out`, oldest first: [`Kalman::smoothed_tail`]'s
    /// pass, its readout kept for those alone.
    fn span_values_into(
        &self,
        ring: &Ring,
        pi: usize,
        count: usize,
        se: bool,
        w: &mut Work,
        out: &mut Vec<SmoothedRow>,
    ) {
        let k = self.cfg.k_total();
        let Some(pend) = &ring.pending else {
            return;
        };
        let targets = self.smooth_targets(pi);
        if se {
            full_of(&pend.p, k, &mut w.v);
        }
        w.m.clear();
        w.m.extend_from_slice(&pend.b);
        let start = out.len();
        let rev = count > 1;
        let slots = &ring.slots;
        let len = slots.len();
        if len < count {
            self.push_smooth_rows(
                &pend.of,
                &w.m,
                se.then_some(&w.v[..]),
                targets.clone(),
                rev,
                out,
            );
        }
        let cut = count.min(len);
        for slot in slots.range(cut..).rev() {
            Smoother::pass_one(w, slot, k, se);
        }
        for slot in slots.range(..cut).rev() {
            Smoother::pass_one(w, slot, k, se);
            let v = se.then_some(&w.v[..]);
            self.push_smooth_rows(&slot.of, &w.m, v, targets.clone(), rev, out);
        }
        if rev {
            out[start..].reverse();
        }
    }

    /// Before an observation of covariance `pi` goes into the ring: whether
    /// the cap admits it, and its stamp kept if so. `true` without the span
    /// form.
    pub(super) fn span_admit(&self, s: &mut Smoother, pi: usize) -> bool {
        let per = self.obs_bytes(s.se);
        let clock = s.clock;
        let Some(sp) = s.span.as_deref_mut() else {
            return true;
        };
        let with = sp.open().saturating_add(1).saturating_mul(per);
        let cap = sp.cap();
        if !sp.held_cap().admit(with, cap) {
            return false;
        }
        sp.held_cap().note(with, cap);
        let at = sp.row.unwrap_or(Stamp::from(clock));
        sp.stamps[pi].push_back(at);
        true
    }

    /// The values closed and not yet taken, appended to `out`, oldest
    /// first; `false` without the span form.
    pub fn take_span_smoothed(&mut self, out: &mut Vec<SmoothedRow>) -> bool {
        match self.span_parts_mut() {
            Some(sp) => {
                out.append(&mut sp.closed);
                true
            }
            None => false,
        }
    }

    /// The values closed and not yet taken, for the tail.
    pub(super) fn span_closed(&self) -> &[SmoothedRow] {
        self.span_parts().map_or(&[], |sp| &sp.closed)
    }

    pub(in crate::kalman) fn span_take_warning(&mut self) -> Option<(u64, u64)> {
        let sp = self.span_parts_mut()?;
        let cap = sp.cap();
        sp.warning.take().map(|b| (b, cap))
    }

    pub(in crate::kalman) fn span_over_cap(&self) -> Option<(u64, u64)> {
        let sp = self.span_parts()?;
        sp.over.map(|b| (b, sp.cap()))
    }

    pub(in crate::kalman) fn span_warned(&self) -> bool {
        self.span_parts().is_some_and(|sp| sp.warned)
    }

    pub(in crate::kalman) fn span_mark_warned(&mut self) {
        if let Some(sp) = self.span_parts_mut() {
            sp.warned = true;
        }
    }

    pub(in crate::kalman) fn span_set_cap(&mut self, cap: Option<u64>) {
        if let Some(sp) = self.span_parts_mut() {
            sp.cap = cap;
        }
    }

    pub(in crate::kalman) fn span_held(&self) -> Option<(u64, u64)> {
        let per = self.span_obs_bytes();
        self.span_parts()
            .map(|sp| (sp.open().saturating_mul(per), sp.cap()))
    }

    pub(in crate::kalman) fn span_row_bytes(&self) -> Option<u64> {
        self.span_parts()
            .map(|_| self.span_obs_bytes().saturating_mul(self.p.len() as u64))
    }
}

#[cfg(test)]
mod mutant_tests;
