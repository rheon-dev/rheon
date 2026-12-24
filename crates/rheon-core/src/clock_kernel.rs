//! The Bartlett kernel in time for the long-run variances the diagnostics
//! read under a horizon on the clock: [`ClockKernel`], an exact ring of the
//! scored rows inside the bandwidth, and [`ClockBuckets`], the bandwidth cut
//! into `M` buckets of summed scores.
//!
//! A target that looks ahead `H` of clock leaves two residuals sharing
//! shocks exactly when their rows are under `H` apart on the clock, so the
//! variance of a sum of scores `u_t` is the long-run one, each pair weighed
//! by how far apart the two rows are in time, not in rows (Conley's 1999
//! estimator in one dimension):
//!
//! ```text
//! M = Σ_t Σ_s K((p_t − p_s) / B) u_t u_s',     K(x) = max(0, 1 − |x|),     B = 2 H
//! ```
//!
//! `K` is Bartlett's triangle, a positive definite function on the line
//! (its transform is `sinc²`), so `M` is positive semi-definite at any
//! stamps. It is the kernel `emit_calibration` reads under a clocked
//! `embargo` (`calibration/clock_hac.rs`), whose `dt / B` this module reads:
//! on a unit clock a bandwidth `B` is Newey and West's at `B − 1` lags to
//! the weight, `1 − l / B`.
//!
//! Both forms keep the lag part of `M` alone -- the pairs of two different
//! rows -- beside the caller's own lag 0, and keep it as one sum, folded
//! row by row from the rows before it at their present weights (`λ` the
//! step's decay):
//!
//! ```text
//! v_t = Σ_{s < t} K((p_t − p_s) / B) u_s
//! L  ← λ² L + u_t v_t' + v_t u_t'           (the full form)
//! L  ← λ² L + u_t ⊙ v_t                      (the diagonal form: Σ_{s<t} K u_t u_s per channel)
//! ```
//!
//! **[`ClockKernel`]** holds each scored row inside `B` as its stamp and
//! score, `O(n d)` a row for `n` rows in `B`. Its size is the data's, so it
//! is held under the group's `max_state_bytes` by [`HeldCap`]: a warning
//! at half the cap, and the row that would pass it refused, leaving the
//! state as it was.
//!
//! **[`ClockBuckets`]** cuts the clock into a grid of width `B / M` from the
//! first stamp it folds and keeps each of the last `M` buckets' sum of
//! scores, empty ones 0. Since `M` is linear in the scores, the bucket sums
//! are all it needs: it is Newey and West's estimator at `M − 1` lags over
//! the per-bucket sums (Datta and Du's 2012 amplitude-modulated form), each
//! pair weighed `1 − j / M` for buckets `j` apart. A pair's weight is off
//! the exact kernel's by under `1 / M`, since the triangle's slope is
//! `1 / B` and a pair's separation is off its buckets' by under a bucket;
//! the meat stays positive semi-definite, being the same kernel on stamps
//! rounded to the grid. Its state is `M d + d²` numbers whatever the data,
//! sized by the spec, and it never refuses.
//!
//! A row of weight 0 enters neither form and moves no clock (hard rule 9):
//! its caller hands neither its stamp nor its step.

use std::cmp::Ordering;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::calibration::clock_hac::{dt_ratio, stamp_is_finite};
use crate::clock_span::{HeldCap, Place};

/// Fixed accounting bytes of one [`ClockKernel`], beside its lag sum's.
pub const CLOCK_KERNEL_FIXED_BYTES: u64 = 160;

/// Accounting bytes of one ring entry's stamp; each score adds 8 a channel.
pub const CLOCK_KERNEL_STAMP_BYTES: u64 = 32;

/// The buckets a [`ClockBuckets`] cuts its bandwidth into unless told:
/// a pair's weight is then off the exact kernel's by under `1 / 64`, and the
/// state is that of 64 lags of today's row form's ring.
pub const CLOCK_HAC_BUCKETS: usize = 64;

/// One scored row inside a [`ClockKernel`]'s bandwidth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelEntry {
    pub stamp: Stamp,
    pub u: Vec<f64>,
}

/// The exact ring of the Bartlett kernel in time (module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClockKernel {
    bandwidth: f64,
    bandwidth_ns: Option<i128>,
    dim: usize,
    /// The full `d × d` lag sum `Σ K (u_t u_s' + u_s u_t')`, or its
    /// diagonal form `Σ K u_t u_s` per channel.
    full: bool,
    cap_bytes: u64,
    lagged: Vec<f64>,
    ring: VecDeque<KernelEntry>,
    place: Place,
    over: Option<u64>,
    warned: bool,
    #[serde(skip)]
    warning: Option<u64>,
    /// The row's place, handed before it is folded. Never state.
    #[serde(skip)]
    now: Option<Stamp>,
    /// Under a declared horizon, the window other than Bartlett's the lag
    /// part is also read at ([`crate::HacKernel`]), and its own lag sum
    /// beside Bartlett's, the floor. Absent otherwise, which writes
    /// nothing of either.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    window: Option<crate::HacKernel>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lagged_w: Vec<f64>,
}

impl ClockKernel {
    /// An empty ring over `dim` channels at bandwidth `bandwidth` (in clock
    /// units; `bandwidth_ns` its exact nanoseconds on a temporal clock),
    /// held to `cap_bytes`.
    pub fn new(
        bandwidth: f64,
        bandwidth_ns: Option<i128>,
        dim: usize,
        full: bool,
        cap_bytes: u64,
    ) -> Self {
        let n = if full { dim * dim } else { dim };
        let mut out = Self {
            bandwidth,
            bandwidth_ns,
            dim,
            full,
            cap_bytes: 0,
            lagged: vec![0.0; n],
            ring: VecDeque::new(),
            place: Place::default(),
            over: None,
            warned: false,
            warning: None,
            now: None,
            window: None,
            lagged_w: Vec::new(),
        };
        out.set_cap(cap_bytes);
        out
    }

    /// This ring's lag part also read at `window` (none for Bartlett's).
    #[must_use]
    pub fn with_window(mut self, window: crate::HacKernel) -> Self {
        if window != crate::HacKernel::Bartlett && !self.lagged.is_empty() {
            self.window = Some(window);
            self.lagged_w = vec![0.0; self.lagged.len()];
            self.cap_bytes = self.cap_bytes.max(self.state_bytes());
        }
        self
    }

    /// The window's lag sum, where one is kept.
    pub fn lagged_window(&self) -> Option<&[f64]> {
        self.window.map(|_| self.lagged_w.as_slice())
    }

    /// An empty ring over `dim` channels that keeps no lag sum of its own:
    /// its caller folds its sums from the kernel's weights
    /// ([`Self::weigh`], [`Self::push`]). Accounted as [`Self::new`]'s
    /// diagonal form, so its cap holds as many rows.
    pub fn ring_only(
        bandwidth: f64,
        bandwidth_ns: Option<i128>,
        dim: usize,
        cap_bytes: u64,
    ) -> Self {
        let mut out = Self::new(bandwidth, bandwidth_ns, dim, false, cap_bytes);
        out.lagged.clear();
        out
    }

    /// The ring emptied and made [`Self::ring_only`] over `dim` channels,
    /// at the same place on the clock and under the same cap: its held rows
    /// start again.
    pub fn restart_ring(&mut self, dim: usize) {
        self.ring.clear();
        self.lagged.clear();
        self.window = None;
        self.lagged_w.clear();
        self.dim = dim;
        self.full = false;
        self.set_cap(self.cap_bytes);
    }

    /// The bytes a ring of `n` rows over `dim` channels is accounted at.
    pub fn bytes_for(n: usize, dim: usize, full: bool) -> u64 {
        let lag = if full { dim * dim } else { dim } as u64;
        let entry = CLOCK_KERNEL_STAMP_BYTES + 8 * dim as u64;
        CLOCK_KERNEL_FIXED_BYTES
            .saturating_add(8 * lag)
            .saturating_add((n as u64).saturating_mul(entry))
    }

    /// The bytes held now: the window's lag sum beside the rest.
    pub fn state_bytes(&self) -> u64 {
        Self::bytes_for(self.ring.len(), self.dim, self.full)
            .saturating_add(8 * self.lagged_w.len() as u64)
    }

    /// The accounting bytes one more ring entry adds.
    pub fn row_bytes(&self) -> u64 {
        Self::bytes_for(1, self.dim, self.full) - Self::bytes_for(0, self.dim, self.full)
    }

    /// The kernel's bandwidth `(B, B_ns)` in clock units and optional exact nanoseconds.
    pub fn span(&self) -> (f64, Option<i128>) {
        (self.bandwidth, self.bandwidth_ns)
    }

    /// The cap the ring is held to.
    pub fn cap_bytes(&self) -> u64 {
        self.cap_bytes
    }

    /// Hold the ring to `cap_bytes` from here on: a cap is a setting of the
    /// run, set again on a load.
    pub fn set_cap(&mut self, cap_bytes: u64) {
        self.cap_bytes = cap_bytes.max(Self::bytes_for(0, self.dim, self.full));
    }

    /// The half-cap latch.
    pub fn warned(&self) -> bool {
        self.warned
    }

    /// Set the half-cap latch with no warning of its own.
    pub fn mark_warned(&mut self) {
        self.warned = true;
    }

    /// The half-cap warning raised on the last row, taken: `(bytes, cap)`.
    pub fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|b| (b, self.cap_bytes))
    }

    /// `(bytes, cap)` of the row the ring refused, once it refused one.
    pub fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|b| (b, self.cap_bytes))
    }

    /// The rows held.
    pub fn ring_len(&self) -> usize {
        self.ring.len()
    }

    /// The lag sum (module docs).
    pub fn lagged(&self) -> &[f64] {
        &self.lagged
    }

    /// Whether a restored ring is shaped for these settings: finite sums,
    /// stamps in order, within the cap it was saved under.
    pub fn has_shape(
        &self,
        bandwidth: f64,
        bandwidth_ns: Option<i128>,
        dim: usize,
        full: bool,
    ) -> bool {
        let n = if full { dim * dim } else { dim };
        self.lagged.len() == n
            && self.lagged_w.len() == if self.window.is_some() { n } else { 0 }
            && self.lagged_w.iter().all(|v| v.is_finite())
            && self.ring_shape(bandwidth, bandwidth_ns, dim, full)
    }

    /// Whether a restored ring with no lag sum of its own
    /// ([`Self::ring_only`]) is shaped for these settings, as
    /// [`Self::has_shape`].
    pub fn has_shape_ring(&self, bandwidth: f64, bandwidth_ns: Option<i128>, dim: usize) -> bool {
        self.lagged.is_empty()
            && self.window.is_none()
            && self.lagged_w.is_empty()
            && self.ring_shape(bandwidth, bandwidth_ns, dim, false)
    }

    fn ring_shape(
        &self,
        bandwidth: f64,
        bandwidth_ns: Option<i128>,
        dim: usize,
        full: bool,
    ) -> bool {
        self.bandwidth.is_finite()
            && self.bandwidth > 0.0
            && self.bandwidth == bandwidth
            && self.bandwidth_ns == bandwidth_ns
            && self.dim == dim
            && self.full == full
            && self.lagged.iter().all(|v| v.is_finite())
            && self.state_bytes() <= self.cap_bytes
            && self.over.is_none_or(|b| b > self.cap_bytes)
            && self.ring.iter().all(|e| {
                stamp_is_finite(e.stamp) && e.u.len() == dim && e.u.iter().all(|v| v.is_finite())
            })
            && self
                .ring
                .iter()
                .zip(self.ring.iter().skip(1))
                .all(|(a, b)| b.stamp.since(a.stamp) >= 0.0)
    }

    /// The next row's place: its stamp where the caller has one, else the
    /// last moved on by its step. Called for a row of weight above 0 only.
    pub fn hand(&mut self, d_clock: f64, stamp: Option<Stamp>) {
        if let Some(s) = stamp {
            self.place.hand(s);
        }
        self.now = Some(self.place.step(d_clock));
    }

    fn expired(&self, now: Stamp, older: Stamp) -> bool {
        now.cmp_span_ns(older, self.bandwidth, self.bandwidth_ns) != Ordering::Less
    }

    fn now(&self) -> Stamp {
        self.now
            .or(self.place.last())
            .unwrap_or_else(|| Stamp::from(self.place.own()))
    }

    /// Whether the handed row may be folded under the cap; a row refused
    /// here is recorded as the one past it, and no row is taken after.
    pub fn admits(&mut self) -> bool {
        let now = self.now();
        let dropped = self
            .ring
            .iter()
            .take_while(|e| self.expired(now, e.stamp))
            .count();
        let with = Self::bytes_for(self.ring.len() - dropped + 1, self.dim, self.full)
            .saturating_add(8 * self.lagged_w.len() as u64);
        let cap = self.cap_bytes;
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
        .admit(with, cap)
    }

    /// The step's decay: the lag sum by `λ²`, each held score by `λ`.
    pub fn age(&mut self, lam: f64) {
        if lam == 1.0 {
            return;
        }
        let lam2 = lam * lam;
        self.lagged.iter_mut().for_each(|v| *v *= lam2);
        self.lagged_w.iter_mut().for_each(|v| *v *= lam2);
        for e in &mut self.ring {
            e.u.iter_mut().for_each(|v| *v *= lam);
        }
    }

    /// The rows behind this one are no longer adjacent to it -- a capped
    /// gap or a session change -- so none is a lag of the next.
    pub fn clear_lags(&mut self) {
        self.ring.clear();
    }

    /// The handed row's kernel weights: the rows past the bandwidth leave
    /// the ring, and `each` is given every held row's weight `K((p_t −
    /// p_s) / B)` above 0 and its scores, oldest first.
    pub fn weigh(&mut self, mut each: impl FnMut(f64, &[f64])) {
        let now = self.now();
        while self
            .ring
            .front()
            .is_some_and(|front| self.expired(now, front.stamp))
        {
            self.ring.pop_front();
        }
        for e in &self.ring {
            let k = (1.0 - dt_ratio(now, e.stamp, self.bandwidth, self.bandwidth_ns)).max(0.0);
            if k > 0.0 {
                each(k, &e.u);
            }
        }
    }

    /// The handed row's distance from the newest held row as a share of
    /// the bandwidth, `dt / B`, after [`Self::weigh`]: `None` with none
    /// held.
    pub fn newest_ratio(&self) -> Option<f64> {
        let back = self.ring.back()?;
        Some(dt_ratio(
            self.now(),
            back.stamp,
            self.bandwidth,
            self.bandwidth_ns,
        ))
    }

    /// Hold the handed row's scores `u` at its place, after [`Self::weigh`]
    /// (the caller asked [`Self::admits`] first).
    pub fn push(&mut self, u: &[f64]) {
        debug_assert_eq!(u.len(), self.dim);
        let now = self.now();
        self.now = None;
        self.ring.push_back(KernelEntry {
            stamp: now,
            u: u.to_vec(),
        });
        let (bytes, cap) = (self.state_bytes(), self.cap_bytes);
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
        .note(bytes, cap);
    }

    /// Fold the handed row's score `u`, the sums already aged by its step:
    /// `false`, and nothing changed, where the cap refuses it or a sum
    /// would pass `f64`.
    pub fn fold(&mut self, u: &[f64]) -> bool {
        debug_assert_eq!(u.len(), self.dim);
        if !self.admits() {
            return false;
        }
        let now = self.now();
        while self
            .ring
            .front()
            .is_some_and(|front| self.expired(now, front.stamp))
        {
            self.ring.pop_front();
        }
        let d = self.dim;
        let mut v = vec![0.0; d];
        let mut vw = vec![0.0; if self.window.is_some() { d } else { 0 }];
        for e in &self.ring {
            let r = dt_ratio(now, e.stamp, self.bandwidth, self.bandwidth_ns);
            let k = (1.0 - r).max(0.0);
            if k > 0.0 {
                v.iter_mut().zip(&e.u).for_each(|(a, b)| *a += k * b);
            }
            if let Some(w) = self.window {
                let k = w.clock_weight(r);
                if k > 0.0 {
                    vw.iter_mut().zip(&e.u).for_each(|(a, b)| *a += k * b);
                }
            }
        }
        let fits = (0..d).all(|i| {
            let ii = if self.full { i * d + i } else { i };
            let m = if self.full { 2.0 } else { 1.0 };
            (self.lagged[ii] + m * u[i] * v[i]).is_finite()
                && vw
                    .get(i)
                    .is_none_or(|x| (self.lagged_w[ii] + m * u[i] * x).is_finite())
        });
        if !fits {
            return false;
        }
        for (lagged, v) in [(&mut self.lagged, &v), (&mut self.lagged_w, &vw)] {
            if v.is_empty() {
                continue;
            }
            if self.full {
                for i in 0..d {
                    for j in 0..d {
                        lagged[i * d + j] += u[i] * v[j] + v[i] * u[j];
                    }
                }
            } else {
                for i in 0..d {
                    lagged[i] += u[i] * v[i];
                }
            }
        }
        self.now = None;
        self.ring.push_back(KernelEntry {
            stamp: now,
            u: u.to_vec(),
        });
        let (bytes, cap) = (self.state_bytes(), self.cap_bytes);
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
        .note(bytes, cap);
        true
    }
}

/// The bucket form of the Bartlett kernel in time (module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClockBuckets {
    bandwidth: f64,
    bandwidth_ns: Option<i128>,
    dim: usize,
    buckets: usize,
    /// The grid's anchor: the first folded row's stamp.
    origin: Option<Stamp>,
    /// The newest bucket's index on the grid, `None` with none held.
    newest: Option<i64>,
    /// The last `buckets` buckets' score sums, newest first, empty ones 0.
    sums: VecDeque<Vec<f64>>,
    /// `Σ w(j) (u_t u_s' + u_s u_t')` over the pairs folded, `w(j) = 1 − j /
    /// M` for rows `j` buckets apart.
    lagged: Vec<f64>,
    place: Place,
    #[serde(skip)]
    now: Option<Stamp>,
    /// As [`ClockKernel`]'s: the window other than Bartlett's, and its lag
    /// sum, each pair weighed at its buckets' `j / M` as Bartlett's is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    window: Option<crate::HacKernel>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lagged_w: Vec<f64>,
}

impl ClockBuckets {
    /// Empty sums over `dim` channels at bandwidth `bandwidth`, cut into
    /// `buckets` buckets.
    pub fn new(bandwidth: f64, bandwidth_ns: Option<i128>, dim: usize, buckets: usize) -> Self {
        Self {
            bandwidth,
            bandwidth_ns,
            dim,
            buckets: buckets.max(1),
            origin: None,
            newest: None,
            sums: VecDeque::new(),
            lagged: vec![0.0; dim * dim],
            place: Place::default(),
            now: None,
            window: None,
            lagged_w: Vec::new(),
        }
    }

    /// These sums' lag part also read at `window` (none for Bartlett's).
    #[must_use]
    pub fn with_window(mut self, window: crate::HacKernel) -> Self {
        if window != crate::HacKernel::Bartlett {
            self.window = Some(window);
            self.lagged_w = vec![0.0; self.lagged.len()];
        }
        self
    }

    /// The window's lag sum, where one is kept.
    pub fn lagged_window(&self) -> Option<&[f64]> {
        self.window.map(|_| self.lagged_w.as_slice())
    }

    /// The bytes the sums hold: `M d + d²` numbers, the spec's, and
    /// another `d²` under a window ([`Self::with_window`]).
    pub fn bytes_for_window(dim: usize, buckets: usize, window: bool) -> u64 {
        Self::bytes_for(dim, buckets) + if window { 8 * (dim * dim) as u64 } else { 0 }
    }

    /// The bytes the sums hold: `M d + d²` numbers, the spec's.
    pub fn bytes_for(dim: usize, buckets: usize) -> u64 {
        8 * (buckets * dim + dim * dim) as u64 + CLOCK_KERNEL_FIXED_BYTES
    }

    /// The lag sum (module docs).
    pub fn lagged(&self) -> &[f64] {
        &self.lagged
    }

    /// Whether restored sums are shaped for these settings.
    pub fn has_shape(
        &self,
        bandwidth: f64,
        bandwidth_ns: Option<i128>,
        dim: usize,
        buckets: usize,
    ) -> bool {
        self.bandwidth.is_finite()
            && self.bandwidth > 0.0
            && self.bandwidth == bandwidth
            && self.bandwidth_ns == bandwidth_ns
            && self.dim == dim
            && self.buckets == buckets
            && self.lagged.len() == dim * dim
            && self.lagged_w.len() == if self.window.is_some() { dim * dim } else { 0 }
            && self.lagged_w.iter().all(|v| v.is_finite())
            && self.sums.len() <= buckets
            && self.newest.is_some() == !self.sums.is_empty()
            && self.origin.is_none_or(stamp_is_finite)
            && (self.newest.is_none() || self.origin.is_some())
            && self
                .sums
                .iter()
                .all(|s| s.len() == dim && s.iter().all(|v| v.is_finite()))
            && self.lagged.iter().all(|v| v.is_finite())
    }

    /// The next row's place (see [`ClockKernel::hand`]).
    pub fn hand(&mut self, d_clock: f64, stamp: Option<Stamp>) {
        if let Some(s) = stamp {
            self.place.hand(s);
        }
        self.now = Some(self.place.step(d_clock));
    }

    /// The step's decay: the lag sum by `λ²`, each bucket's sum by `λ`.
    pub fn age(&mut self, lam: f64) {
        if lam == 1.0 {
            return;
        }
        let lam2 = lam * lam;
        self.lagged.iter_mut().for_each(|v| *v *= lam2);
        self.lagged_w.iter_mut().for_each(|v| *v *= lam2);
        self.sums.iter_mut().flatten().for_each(|v| *v *= lam);
    }

    /// The rows behind this one are no longer adjacent to it: the buckets
    /// empty, and the grid stays where it is.
    pub fn clear_lags(&mut self) {
        self.sums.clear();
        self.newest = None;
    }

    /// The grid index of `now`: `⌊(now − origin) M / B⌋`, in integer
    /// nanoseconds on a temporal clock written as a duration.
    fn index(&self, origin: Stamp, now: Stamp) -> i64 {
        let m = self.buckets as f64;
        if let (Stamp::Ns(a), Stamp::Ns(o), Some(bw)) = (now, origin, self.bandwidth_ns)
            && bw > 0
        {
            let num = a.saturating_sub(o).saturating_mul(self.buckets as i128);
            return i64::try_from(num.div_euclid(bw)).unwrap_or(i64::MAX);
        }
        (now.since(origin) * m / self.bandwidth).floor() as i64
    }

    /// Fold the handed row's score `u`, the sums already aged by its step:
    /// `false`, and nothing changed, where a sum would pass `f64`.
    pub fn fold(&mut self, u: &[f64]) -> bool {
        debug_assert_eq!(u.len(), self.dim);
        let now = self
            .now
            .or(self.place.last())
            .unwrap_or_else(|| Stamp::from(self.place.own()));
        self.now = None;
        let origin = self.origin.unwrap_or(now);
        let at = self.index(origin, now);
        let shift = self
            .newest
            .map_or(self.buckets as i64, |n| at.saturating_sub(n).max(0));
        let d = self.dim;
        let m = self.buckets;
        // v: the buckets' sums at their weights once shifted to `at`.
        let mut v = vec![0.0; d];
        let mut vw = vec![0.0; if self.window.is_some() { d } else { 0 }];
        if shift < m as i64 {
            let shift = shift as usize;
            for (j, s) in self.sums.iter().enumerate() {
                let lag = j + shift;
                if lag >= m {
                    break;
                }
                let w = 1.0 - lag as f64 / m as f64;
                v.iter_mut().zip(s).for_each(|(a, b)| *a += w * b);
                if let Some(k) = self.window {
                    let w = k.clock_weight(lag as f64 / m as f64);
                    if w > 0.0 {
                        vw.iter_mut().zip(s).for_each(|(a, b)| *a += w * b);
                    }
                }
            }
        }
        let fits = (0..d).all(|i| {
            (self.lagged[i * d + i] + 2.0 * u[i] * v[i]).is_finite()
                && vw
                    .get(i)
                    .is_none_or(|x| (self.lagged_w[i * d + i] + 2.0 * u[i] * x).is_finite())
        }) && u.iter().all(|x| x.is_finite());
        if !fits {
            return false;
        }
        for i in 0..d {
            for j in 0..d {
                self.lagged[i * d + j] += u[i] * v[j] + v[i] * u[j];
            }
        }
        if !vw.is_empty() {
            for i in 0..d {
                for j in 0..d {
                    self.lagged_w[i * d + j] += u[i] * vw[j] + vw[i] * u[j];
                }
            }
        }
        let empty = (shift as usize).min(m);
        for _ in 0..empty {
            self.sums.push_front(vec![0.0; d]);
        }
        self.sums.truncate(m);
        match self.sums.front_mut() {
            Some(s) => s.iter_mut().zip(u).for_each(|(a, b)| *a += b),
            None => self.sums.push_front(u.to_vec()),
        }
        self.origin = Some(origin);
        self.newest = Some(at);
        true
    }
}

/// A sandwich's lag part on the clock: the exact ring, or the buckets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ClockLags {
    Ring(ClockKernel),
    Buckets(ClockBuckets),
}

impl ClockLags {
    /// See [`ClockKernel::hand`].
    pub fn hand(&mut self, d_clock: f64, stamp: Option<Stamp>) {
        match self {
            Self::Ring(r) => r.hand(d_clock, stamp),
            Self::Buckets(b) => b.hand(d_clock, stamp),
        }
    }

    /// The step's decay.
    pub fn age(&mut self, lam: f64) {
        match self {
            Self::Ring(r) => r.age(lam),
            Self::Buckets(b) => b.age(lam),
        }
    }

    /// No row behind the next is a lag of it.
    pub fn clear_lags(&mut self) {
        match self {
            Self::Ring(r) => r.clear_lags(),
            Self::Buckets(b) => b.clear_lags(),
        }
    }

    /// Whether the handed row may be folded: the buckets never refuse.
    pub fn admits(&mut self) -> bool {
        match self {
            Self::Ring(r) => r.admits(),
            Self::Buckets(_) => true,
        }
    }

    /// Fold the handed row's score.
    pub fn fold(&mut self, u: &[f64]) -> bool {
        match self {
            Self::Ring(r) => r.fold(u),
            Self::Buckets(b) => b.fold(u),
        }
    }

    /// The full `d × d` lag sum.
    pub fn lagged(&self) -> &[f64] {
        match self {
            Self::Ring(r) => r.lagged(),
            Self::Buckets(b) => b.lagged(),
        }
    }

    /// The window's lag sum, where one is kept beside Bartlett's.
    pub fn lagged_window(&self) -> Option<&[f64]> {
        match self {
            Self::Ring(r) => r.lagged_window(),
            Self::Buckets(b) => b.lagged_window(),
        }
    }

    /// The window read beside Bartlett's, where one is.
    pub fn window(&self) -> Option<crate::HacKernel> {
        match self {
            Self::Ring(r) => r.window,
            Self::Buckets(b) => b.window,
        }
    }

    /// This lag part also read at `window` (none for Bartlett's).
    #[must_use]
    pub fn with_window(self, window: crate::HacKernel) -> Self {
        match self {
            Self::Ring(r) => Self::Ring(r.with_window(window)),
            Self::Buckets(b) => Self::Buckets(b.with_window(window)),
        }
    }

    /// The ring, where this is one.
    pub fn ring(&self) -> Option<&ClockKernel> {
        match self {
            Self::Ring(r) => Some(r),
            Self::Buckets(_) => None,
        }
    }

    /// The ring, mutably, where this is one.
    pub fn ring_mut(&mut self) -> Option<&mut ClockKernel> {
        match self {
            Self::Ring(r) => Some(r),
            Self::Buckets(_) => None,
        }
    }

    /// The same form and settings as `fresh`, and shaped to be read and
    /// folded over `dim` channels.
    pub fn fits(&self, fresh: &Self, dim: usize) -> bool {
        match (self, fresh) {
            (Self::Ring(a), Self::Ring(b)) => {
                a.window == b.window
                    && a.has_shape(b.bandwidth, b.bandwidth_ns, dim, true)
                    && b.full
                    && b.dim == dim
            }
            (Self::Buckets(a), Self::Buckets(b)) => {
                a.window == b.window
                    && a.has_shape(b.bandwidth, b.bandwidth_ns, dim, b.buckets)
                    && b.dim == dim
            }
            _ => false,
        }
    }

    /// An empty lag part of the same form and settings, at the same place
    /// on the clock (the row handed included): its sums and held rows
    /// start again.
    pub fn emptied(&self) -> Self {
        match self {
            Self::Ring(r) => {
                let mut e = r.clone();
                e.ring.clear();
                e.lagged.iter_mut().for_each(|v| *v = 0.0);
                e.lagged_w.iter_mut().for_each(|v| *v = 0.0);
                Self::Ring(e)
            }
            Self::Buckets(b) => {
                let mut e = b.clone();
                e.sums.clear();
                e.newest = None;
                e.lagged.iter_mut().for_each(|v| *v = 0.0);
                e.lagged_w.iter_mut().for_each(|v| *v = 0.0);
                Self::Buckets(e)
            }
        }
    }
}

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests;
