//! Window-based two-sample Kolmogorov-Smirnov feature health test.
//!
//! Each feature keeps a fixed ring of its last `window` positive-weight values.
//! Once the ring is full, each read compares the older reference sample
//! (`window - recent` values) with the newer recent sample (`recent` values) by
//! the two-sample Kolmogorov-Smirnov test:
//!
//! ```text
//! D = max_x |F_ref(x) - F_recent(x)|
//! ```
//!
//! Ties advance both empirical CDFs past the tied value before reading the gap,
//! matching `scipy.stats.ks_2samp`. The two-sided p-value is computed exactly
//! by the Gnedenko-Korolyuk Horner formula when `n1 == n2` and by exact
//! lattice-exit dynamic programming when `n1 != n2`, while its pass takes at
//! most `2^18` steps (the larger size times the strip's width, about `2 D`
//! of the smaller), falling back to Smirnov's asymptotic Kolmogorov
//! distribution with Stephens' finite-sample correction past it. Within 1%
//! to 6% of the exact value at p from 0.5 to 0.01 on balanced splits; a
//! lopsided split, where it is worst, is cheap and stays exact.
//!
//! **Out of sample and zero-weight transparent.** Readings come from the ring
//! before the row is pushed, and rows with weight `<= 0` or non-finite feature
//! values enter no ring. The ring holds `8 * window * k` bytes per group,
//! capped by the spec's `max_state_bytes`, [`FEATURE_KS_MAX_STATE_BYTES`]
//! (256 KiB) by default.
//!
//! **On the clock.** The clock form keeps every positive-weight row whose
//! age is under `window` clock units, each with its exact stamp, in one ring
//! all features share. A row is read before it is pushed, at its own stamp:
//! the recent sample is the held rows of age under `recent`, the reference
//! the rest, of age at least `recent` and under `window`. A row exactly one
//! span old has left that span ([`Stamp::cmp_span`], every window's rule),
//! so on the row clock a span of `R` holds the `R - 1` rows before this one.
//! There is no least count: the p-value is exact at every pair of sizes from
//! `(1, 1)` up, and an under-powered pair says so itself, since the smallest
//! p it can reach is `2 / C(n1 + n2, n1)`. The read is null only where a
//! sample is empty, and the counts are reported beside it. The ring's
//! bytes, `(8 k + 32)` a row, are checked as each row comes against the
//! group's `max_state_bytes` ([`crate::clock_span`]'s rule: a warning past
//! half of the cap, a refusal at it).
//!
//! **Math library.** Smirnov's asymptotic two-sample KS survival function has
//! no platform counterpart and stops its series at a rounding comparison; it
//! calls `libm::exp` and `libm::sqrt`.

use std::cmp::Ordering;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Stamp;
use crate::clock_span::{HeldCap, Place};

/// The default per-group byte cap for the feature-health KS rings (256
/// KiB); a spec's `max_state_bytes` sets another.
pub const FEATURE_KS_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;

/// The most lattice steps an unequal-size p-value is computed exactly in:
/// the larger sample times the strip's width in the smaller, about `2h` of
/// its `lcm` units, which is the pass's cost (a lopsided split, where the
/// asymptotic form is worst, is cheap). Equal sample sizes use the `O(n)`
/// Horner formula for any size.
const EXACT_WORK_LIMIT: u64 = 1 << 18;

/// The lattice steps [`exact_unequal_p`] takes at `(n1, n2, h)`: the larger
/// size's rows times the strip's columns, at most the smaller size's.
fn exact_unequal_work(n1: usize, n2: usize, h: u64) -> u64 {
    let g = gcd(n1 as u64, n2 as u64);
    let (m, n) = (n1.max(n2) as u64, n1.min(n2) as u64);
    let width = (2 * h / (m / g) + 2).min(n + 1);
    (m + 1).saturating_mul(width)
}

/// Bytes held by `k` rings of `window` `f64` values. Saturates on overflow.
pub fn feature_ks_state_bytes(k: usize, window: usize) -> u64 {
    (k as u64).saturating_mul(window as u64).saturating_mul(8)
}

/// Reusable scratch buffers for zero-allocation reads. Never serialized and
/// ignored by `PartialEq`.
#[derive(Debug, Clone, Default)]
struct KsScratch {
    a: Vec<f64>,
    b: Vec<f64>,
    row: Vec<f64>,
    nxt: Vec<f64>,
    /// Per-feature `(n1, n2, h, p)` cache of the last p-value: a pure
    /// function of the sizes and the integer numerator `h`. Keyed on the
    /// sizes too, since on the clock they change row by row.
    cache: Vec<Option<(usize, usize, u64, f64)>>,
}

impl PartialEq for KsScratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Per-feature two-sample Kolmogorov-Smirnov window monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureHealthKs {
    window: usize,
    recent: usize,
    rings: Vec<VecDeque<f64>>,
    #[serde(skip)]
    scratch: KsScratch,
    /// The clock form: its spans, the rows' stamps and the cap. `None` for
    /// the rows form, which writes nothing of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clock: Option<KsClock>,
}

/// A span of the clock in its units, with its exact nanoseconds where it
/// was written as a duration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KsSpan {
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub units: f64,
    pub ns: Option<i128>,
}

impl KsSpan {
    /// Whether a row stamped `older` has left a span ending at `now`: its
    /// age is at least the span.
    fn left(self, now: Stamp, older: Stamp) -> bool {
        now.cmp_span_ns(older, self.units, self.ns) != Ordering::Less
    }

    fn is_valid(self) -> bool {
        self.units.is_finite() && self.units > 0.0 && self.ns.is_none_or(|n| n > 0)
    }
}

/// The clock form's state: the two spans, one stamp a held row (every
/// feature's ring takes the same rows), the place on the clock and the
/// cap's three fields ([`HeldCap`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct KsClock {
    window: KsSpan,
    recent: KsSpan,
    cap_bytes: u64,
    stamps: VecDeque<Stamp>,
    place: Place,
    over: Option<u64>,
    warned: bool,
    #[serde(skip)]
    warning: Option<u64>,
}

/// The bytes one held row of the clock form takes: each feature's value and
/// the row's stamp.
pub fn feature_ks_clock_row_bytes(k: usize) -> u64 {
    (k as u64)
        .saturating_mul(8)
        .saturating_add(std::mem::size_of::<Stamp>() as u64)
}

/// Where a clock read's two samples lie in the held rows: the reference is
/// `lo..mid`, the recent sample `mid..end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KsBounds {
    lo: usize,
    mid: usize,
    end: usize,
}

impl KsBounds {
    /// The reference sample's size and the recent sample's.
    pub fn counts(self) -> (usize, usize) {
        (self.mid - self.lo, self.end - self.mid)
    }
}

/// Greatest common divisor by Euclid's algorithm.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Two-sample KS statistic `D` and exact integer numerator `h` over `lcm(n1, n2)`
/// for two non-empty sorted slices. Ties advance both cursors past the tied
/// value before measuring `|F_1(x) - F_2(x)|`, matching `scipy.stats.ks_2samp`.
pub fn ks_2samp_stat_sorted(a: &[f64], b: &[f64]) -> (f64, u64, u64) {
    let (n1, n2) = (a.len() as u64, b.len() as u64);
    debug_assert!(n1 > 0 && n2 > 0);
    let g = gcd(n1, n2);
    let (n1g, n2g) = (n1 / g, n2 / g);
    let lcm = n1g * n2;
    let (mut i, mut j) = (0usize, 0usize);
    let mut h = 0u64;
    while i < a.len() && j < b.len() {
        let v = if a[i] <= b[j] { a[i] } else { b[j] };
        while i < a.len() && a[i] == v {
            i += 1;
        }
        while j < b.len() && b[j] == v {
            j += 1;
        }
        let gap = (i as u64 * n2g).abs_diff(j as u64 * n1g);
        if gap > h {
            h = gap;
        }
    }
    (h as f64 / lcm as f64, h, lcm)
}

/// Exact two-sided p-value for equal sample sizes `n1 == n2 == n`, given
/// integer `h = n * D` (`1 <= h <= n`), using the factored Horner form of the
/// Gnedenko-Korolyuk alternating sum (avoids overflow and cancellation).
fn exact_equal_p(n: usize, h: usize) -> f64 {
    let mut p = 0.0f64;
    for k in (1..=(n / h)).rev() {
        let base = (k - 1) * h;
        let mut p1 = 1.0f64;
        for j in 0..h {
            let num = (n - base - j) as f64;
            let den = (n + base + j + 1) as f64;
            p1 = num * p1 / den;
        }
        p = p1 * (1.0 - p);
    }
    (2.0 * p).clamp(0.0, 1.0)
}

/// Exact two-sided two-sample KS p-value for unequal `(n1, n2)` and integer
/// numerator `h` over `lcm(n1, n2)`, by Markov lattice-exit dynamic programming.
///
/// Tracks the exact probability mass of a uniform lattice path from `(0, 0)` to
/// `(n1, n2)` that remains strictly inside `|i * n2g - j * n1g| < h`, summing
/// every transition that exits the strip directly into `p_out`. All values stay
/// in `[0, 1]`: no binomial coefficients, no overflow, no catastrophic
/// cancellation even at tiny p-values.
fn exact_unequal_p(n1: usize, n2: usize, h: u64, row: &mut Vec<f64>, nxt: &mut Vec<f64>) -> f64 {
    let g = gcd(n1 as u64, n2 as u64);
    let (mut m, mut n) = (n1, n2);
    let (mut mg, mut ng) = (n1 as u64 / g, n2 as u64 / g);
    // Keep the smaller dimension in the inner loop and scratch buffers.
    if n > m {
        std::mem::swap(&mut m, &mut n);
        std::mem::swap(&mut mg, &mut ng);
    }
    row.clear();
    row.resize(n + 1, 0.0);
    nxt.clear();
    nxt.resize(n + 1, 0.0);
    row[0] = 1.0;
    let mut p_out = 0.0f64;

    let bounds = |i: usize| -> (usize, usize) {
        let center = i as u64 * ng;
        let j_lo = if center < h {
            0
        } else {
            ((center - h) / mg + 1) as usize
        };
        let j_hi = ((center + h - 1) / mg).min(n as u64) as usize;
        (j_lo, j_hi)
    };

    let (mut j_lo, mut j_hi) = bounds(0);
    for i in 0..=m {
        let (nj_lo, nj_hi) = if i < m { bounds(i + 1) } else { (1, 0) };
        for j in j_lo..=j_hi {
            let p = row[j];
            row[j] = 0.0;
            if p == 0.0 {
                continue;
            }
            let rem_i = m - i;
            let rem_j = n - j;
            let rem = rem_i + rem_j;
            if rem == 0 {
                continue;
            }
            let inv_rem = 1.0 / rem as f64;
            if rem_i > 0 {
                let pr = p * (rem_i as f64 * inv_rem);
                if j >= nj_lo && j <= nj_hi {
                    nxt[j] += pr;
                } else {
                    p_out += pr;
                }
            }
            if rem_j > 0 {
                let pu = p * (rem_j as f64 * inv_rem);
                if j < j_hi {
                    row[j + 1] += pu;
                } else {
                    p_out += pu;
                }
            }
        }
        std::mem::swap(row, nxt);
        j_lo = nj_lo;
        j_hi = nj_hi;
    }
    p_out.clamp(0.0, 1.0)
}

/// Smirnov's asymptotic two-sided KS survival function using `libm` only:
/// direct alternating sum for `z >= 0.7`, Jacobi theta transform for `z < 0.7`.
fn asymptotic_two_sided_p(n1: usize, n2: usize, d: f64) -> f64 {
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let (f1, f2) = (n1 as f64, n2 as f64);
    let en = libm::sqrt(f1 * f2 / (f1 + f2));
    // Stephens' (1970) continuity correction for large sample sizes.
    let z = (en + 0.12 + 0.11 / en) * d;
    if z >= 0.7 {
        let z2 = -2.0 * z * z;
        let mut sum = 0.0f64;
        for k in 1..=200u32 {
            let kf = f64::from(k);
            let term = libm::exp(z2 * kf * kf);
            sum += if k % 2 == 1 { term } else { -term };
            if term <= 0.25 * f64::EPSILON * sum.abs() {
                break;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    } else {
        use std::f64::consts::PI;
        let a = PI * PI / (8.0 * z * z);
        let mut sum = 0.0f64;
        for k in 1..=200u32 {
            let m = f64::from(2 * k - 1);
            let term = libm::exp(-(m * m) * a);
            sum += term;
            if term <= 0.25 * f64::EPSILON * sum {
                break;
            }
        }
        let cdf = (libm::sqrt(2.0 * PI) / z * sum).clamp(0.0, 1.0);
        (1.0 - cdf).clamp(0.0, 1.0)
    }
}

/// Two-sided two-sample KS p-value for sample sizes `(n1, n2)` and integer
/// statistic `h` over `lcm(n1, n2)`.
pub fn ks_2samp_pvalue_in(
    n1: usize,
    n2: usize,
    h: u64,
    lcm: u64,
    row: &mut Vec<f64>,
    nxt: &mut Vec<f64>,
) -> f64 {
    if h == 0 {
        return 1.0;
    }
    if n1 == n2 {
        return exact_equal_p(n1, h as usize);
    }
    if exact_unequal_work(n1, n2, h) <= EXACT_WORK_LIMIT {
        exact_unequal_p(n1, n2, h, row, nxt)
    } else {
        asymptotic_two_sided_p(n1, n2, h as f64 / lcm as f64)
    }
}

impl FeatureHealthKs {
    /// Empty rings for `k` features, comparing the older `window - recent`
    /// values against the newest `recent` values once `window` positive-weight
    /// rows have arrived.
    pub fn new(k: usize, window: usize, recent: usize) -> Self {
        debug_assert!(recent >= 1 && window > recent);
        let rings = (0..k).map(|_| VecDeque::with_capacity(window)).collect();
        let n_ref = window - recent;
        let small = n_ref.min(recent);
        let scratch = KsScratch {
            a: Vec::with_capacity(n_ref),
            b: Vec::with_capacity(recent),
            row: Vec::with_capacity(small + 1),
            nxt: Vec::with_capacity(small + 1),
            cache: vec![None; k],
        };
        Self {
            window,
            recent,
            rings,
            scratch,
            clock: None,
        }
    }

    /// Empty rings for `k` features over spans of the clock: the rows of age
    /// under `window`, the newest of age under `recent` tested against the
    /// rest (the module docs), held to `cap_bytes` as they come.
    pub fn new_clock(k: usize, window: KsSpan, recent: KsSpan, cap_bytes: u64) -> Self {
        Self {
            window: 0,
            recent: 0,
            rings: vec![VecDeque::new(); k],
            scratch: KsScratch {
                cache: vec![None; k],
                ..KsScratch::default()
            },
            clock: Some(KsClock {
                window,
                recent,
                cap_bytes,
                stamps: VecDeque::new(),
                place: Place::default(),
                over: None,
                warned: false,
                warning: None,
            }),
        }
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn recent(&self) -> usize {
        self.recent
    }

    pub fn n_features(&self) -> usize {
        self.rings.len()
    }

    /// Whether the rings hold spans of the clock, whose rows the data number.
    pub fn is_clocked(&self) -> bool {
        self.clock.is_some()
    }

    /// The clock form's outer window span `(units, ns)`, `None` for the rows form.
    pub fn clock_span(&self) -> Option<(f64, Option<i128>)> {
        self.clock.as_ref().map(|c| (c.window.units, c.window.ns))
    }

    /// The bytes the clock form's held rows take; 0 for the rows form, whose
    /// bytes its settings fix.
    pub fn state_bytes(&self) -> u64 {
        self.clock.as_ref().map_or(0, |c| {
            (c.stamps.len() as u64).saturating_mul(feature_ks_clock_row_bytes(self.rings.len()))
        })
    }

    /// The clock form's cap, `None` for the rows form.
    pub fn cap_bytes(&self) -> Option<u64> {
        self.clock.as_ref().map(|c| c.cap_bytes)
    }

    /// Hold the clock form to the caller's cap from here on, as a load does:
    /// a cap is a setting of the run.
    pub fn set_cap(&mut self, cap_bytes: u64) {
        if let Some(c) = self.clock.as_mut() {
            c.cap_bytes = cap_bytes;
        }
    }

    /// If a row would have taken the clock form past its cap: `(bytes, cap)`.
    pub fn state_over_cap(&self) -> Option<(u64, u64)> {
        let c = self.clock.as_ref()?;
        c.over.map(|b| (b, c.cap_bytes))
    }

    /// The half-cap warning raised by the last row and not yet taken:
    /// `(bytes, cap)`.
    pub fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        let c = self.clock.as_mut()?;
        c.warning.take().map(|b| (b, c.cap_bytes))
    }

    /// Whether the half-cap warning was raised, `None` for the rows form.
    pub fn warned(&self) -> Option<bool> {
        self.clock.as_ref().map(|c| c.warned)
    }

    /// Set the half-cap latch with no warning of its own: the caller said it
    /// for the group.
    pub fn mark_warned(&mut self) {
        if let Some(c) = self.clock.as_mut() {
            c.warned = true;
        }
    }

    /// Shape check on restore: matches `k`, `window`, `recent`, respects the
    /// byte cap the spec gives (`max_state_bytes`, else
    /// [`FEATURE_KS_MAX_STATE_BYTES`]), and holds only finite values within
    /// capacity. A cap the spec raised is the one the state was written
    /// under, so a state saved under it loads.
    pub fn has_shape(&self, k: usize, window: usize, recent: usize, cap_bytes: u64) -> bool {
        self.clock.is_none()
            && self.window == window
            && self.recent == recent
            && recent >= 1
            && window > recent
            && self.rings.len() == k
            && feature_ks_state_bytes(k, window) <= cap_bytes
            && self
                .rings
                .iter()
                .all(|r| r.len() <= window && r.iter().all(|v| v.is_finite()))
    }

    /// The clock form's shape check on restore: the same spans and `k`, one
    /// stamp a held row in every ring, the stamps finite and in order,
    /// within the cap it was saved under (`over` only past it), every value
    /// finite. The caller's cap is set after ([`Self::set_cap`]).
    pub fn has_shape_clock(&self, k: usize, window: KsSpan, recent: KsSpan) -> bool {
        let Some(c) = &self.clock else {
            return false;
        };
        let n = c.stamps.len();
        self.window == 0
            && self.recent == 0
            && c.window == window
            && c.recent == recent
            && window.is_valid()
            && recent.is_valid()
            && self.rings.len() == k
            && self
                .rings
                .iter()
                .all(|r| r.len() == n && r.iter().all(|v| v.is_finite()))
            && c.stamps.iter().all(|s| s.is_finite())
            && c.stamps
                .iter()
                .zip(c.stamps.iter().skip(1))
                .all(|(a, b)| b.since(*a) >= 0.0)
            && self.state_bytes() <= c.cap_bytes
            && c.over.is_none_or(|b| b > c.cap_bytes)
    }

    /// Push one row of features if `w > 0` and finite, and every feature is
    /// finite. Zero-weight rows enter no ring (hard rule 9).
    pub fn update(&mut self, x: &[f64], w: f64) {
        if !(w > 0.0 && w.is_finite())
            || x.len() != self.rings.len()
            || !x.iter().all(|v| v.is_finite())
        {
            return;
        }
        let cap = self.window;
        for (ring, &xi) in self.rings.iter_mut().zip(x) {
            if ring.len() == cap {
                ring.pop_front();
            }
            ring.push_back(xi);
        }
    }

    /// The clock form's update: a row of weight 0 does nothing and leaves
    /// the clock where it was (hard rule 9); any other row moves the place to
    /// its stamp (`stamp`, else the last moved on by `d_clock`), and the rows
    /// a whole window old leave. The row itself is held when every feature
    /// is finite and the cap admits it: a row that would take the ring past
    /// its cap is not taken, nor anything after it, and nothing moves.
    pub fn update_at(&mut self, x: &[f64], w: f64, d_clock: f64, stamp: Option<Stamp>) {
        let k = self.rings.len();
        let Some(c) = self.clock.as_mut() else {
            self.update(x, w);
            return;
        };
        if !(w > 0.0 && w.is_finite()) || c.over.is_some() {
            return;
        }
        let now = stamp.unwrap_or_else(|| c.place.peek(d_clock));
        let gone = c
            .stamps
            .iter()
            .take_while(|&&s| c.window.left(now, s))
            .count();
        let take = x.len() == k && x.iter().all(|v| v.is_finite());
        let row = feature_ks_clock_row_bytes(k);
        let with = ((c.stamps.len() - gone + 1) as u64).saturating_mul(row);
        let mut hc = HeldCap {
            over: &mut c.over,
            warned: &mut c.warned,
            warning: &mut c.warning,
        };
        if take && !hc.admit(with, c.cap_bytes) {
            return;
        }
        c.stamps.drain(..gone);
        for ring in &mut self.rings {
            ring.drain(..gone);
        }
        if let Some(s) = stamp {
            c.place.hand(s);
        }
        let at = c.place.step(d_clock);
        if take {
            c.stamps.push_back(at);
            for (ring, &xi) in self.rings.iter_mut().zip(x) {
                ring.push_back(xi);
            }
            let bytes = (c.stamps.len() as u64).saturating_mul(row);
            let mut hc = HeldCap {
                over: &mut c.over,
                warned: &mut c.warned,
                warning: &mut c.warning,
            };
            hc.note(bytes, c.cap_bytes);
        }
    }

    /// The clock form's two samples for a row read at `stamp` (else the last
    /// place moved on by `d_clock`), before it is pushed: the held rows of
    /// age under the window, split at age `recent`. `None` for the rows
    /// form. Nothing moves: a read is the state's, whichever rows are read.
    pub fn bounds_at(&self, d_clock: f64, stamp: Option<Stamp>) -> Option<KsBounds> {
        let c = self.clock.as_ref()?;
        let now = stamp.unwrap_or_else(|| c.place.peek(d_clock));
        let lo = c.stamps.partition_point(|&s| c.window.left(now, s));
        let mid = lo
            + c.stamps
                .range(lo..)
                .take_while(|&&s| c.recent.left(now, s))
                .count();
        Some(KsBounds {
            lo,
            mid,
            end: c.stamps.len(),
        })
    }

    /// The clock form's two-sample KS `(statistic, p_value)` for feature `i`
    /// at `bounds` ([`Self::bounds_at`]): `None` where either sample is
    /// empty, the exact p at the sizes in hand otherwise.
    pub fn read_at(&mut self, i: usize, bounds: KsBounds) -> Option<(f64, f64)> {
        let ring = self.rings.get(i)?;
        let (n1, n2) = bounds.counts();
        if n1 == 0 || n2 == 0 || bounds.end > ring.len() {
            return None;
        }
        let sc = &mut self.scratch;
        sc.a.clear();
        sc.b.clear();
        sc.a.extend(ring.range(bounds.lo..bounds.mid));
        sc.b.extend(ring.range(bounds.mid..bounds.end));
        Some(self.test(i))
    }

    /// Out-of-sample two-sample KS `(statistic, p_value)` for feature `i` from
    /// the current ring, before the incoming row is pushed. Returns `None`
    /// until the ring holds `window` values.
    pub fn read(&mut self, i: usize) -> Option<(f64, f64)> {
        let ring = self.rings.get(i)?;
        if self.clock.is_some() || ring.len() < self.window {
            return None;
        }
        let n_ref = self.window - self.recent;
        let sc = &mut self.scratch;
        sc.a.clear();
        sc.b.clear();
        let (front, back) = ring.as_slices();
        if n_ref <= front.len() {
            sc.a.extend_from_slice(&front[..n_ref]);
            sc.b.extend_from_slice(&front[n_ref..]);
            sc.b.extend_from_slice(back);
        } else {
            sc.a.extend_from_slice(front);
            let split = n_ref - front.len();
            sc.a.extend_from_slice(&back[..split]);
            sc.b.extend_from_slice(&back[split..]);
        }
        Some(self.test(i))
    }

    /// The test of the two samples in the scratch, feature `i`'s cache
    /// keyed on the sizes and the statistic.
    fn test(&mut self, i: usize) -> (f64, f64) {
        let n_features = self.rings.len();
        let sc = &mut self.scratch;
        if sc.cache.len() != n_features {
            sc.cache.resize(n_features, None);
        }
        sc.a.sort_unstable_by(f64::total_cmp);
        sc.b.sort_unstable_by(f64::total_cmp);
        let (n1, n2) = (sc.a.len(), sc.b.len());
        let (d, h, lcm) = ks_2samp_stat_sorted(&sc.a, &sc.b);
        let p = match sc.cache[i] {
            Some((c1, c2, ch, cp)) if (c1, c2, ch) == (n1, n2, h) => cp,
            _ => {
                #[cfg(test)]
                P_VALUES.with(|t| t.set(t.get() + 1));
                let p = ks_2samp_pvalue_in(n1, n2, h, lcm, &mut sc.row, &mut sc.nxt);
                sc.cache[i] = Some((n1, n2, h, p));
                p
            }
        };
        (d, p)
    }
}

// How many p-values this thread has computed: a cached one has the same
// bits, so only the count tells that the cache was read.
#[cfg(test)]
thread_local! {
    static P_VALUES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod clock_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_and_unequal_exact_pvalues_match_known_values() {
        // n1 = n2 = 2, completely separated: h = 2, P = 2 / C(4, 2) = 1/3.
        let mut row = Vec::new();
        let mut nxt = Vec::new();
        let p = ks_2samp_pvalue_in(2, 2, 2, 2, &mut row, &mut nxt);
        assert!((p - 1.0 / 3.0).abs() < 1e-15, "got {p}");

        // n1 = 3, n2 = 2, completely separated: h = 6, lcm = 6, P = 2 / C(5, 2) = 0.2.
        let p = ks_2samp_pvalue_in(3, 2, 6, 6, &mut row, &mut nxt);
        assert!((p - 0.2).abs() < 1e-15, "got {p}");

        // h = 0 => p = 1.0.
        assert_eq!(ks_2samp_pvalue_in(70, 30, 0, 210, &mut row, &mut nxt), 1.0);
    }

    /// The lattice pass against the definition counted in integers
    /// (`crate::oracle::ks_unequal_tail`), at every `h` of several unequal
    /// sizes, lopsided and near-equal, coprime and not (review 584 M18-10):
    /// the strip's bounds at interior `h`, the swap of the larger sample.
    #[test]
    fn the_unequal_exact_pass_is_the_lattice_count() {
        let (mut row, mut nxt) = (Vec::new(), Vec::new());
        for (n1, n2) in [
            (3, 2),
            (2, 3),
            (7, 5),
            (12, 8),
            (40, 25),
            (25, 40),
            (60, 4),
            (9, 51),
        ] {
            let g = gcd(n1 as u64, n2 as u64);
            let lcm = n1 as u64 * n2 as u64 / g;
            for h in 1..=lcm {
                let got = exact_unequal_p(n1, n2, h, &mut row, &mut nxt);
                let want = crate::oracle::ks_unequal_tail(n1, n2, h);
                let tol = 1e-12 * want.max(1e-300) + 1e-300;
                assert!(
                    (got - want).abs() <= tol.max(4e-16),
                    "{n1} {n2} h {h}: {got} {want}"
                );
            }
        }
    }

    /// The switch is by the pass's work: a lopsided split stays exact past
    /// a product of 250,000 (32,000 against 8 at a small statistic), and a
    /// large balanced one at a large statistic is read asymptotically
    /// (review 584 M18-16).
    #[test]
    fn the_exact_switch_reads_the_work() {
        assert!(exact_unequal_work(32_000, 8, 4_000 * 3) <= EXACT_WORK_LIMIT);
        assert!(exact_unequal_work(1_000, 999, 999 * 500) > EXACT_WORK_LIMIT);
        assert!(exact_unequal_work(626, 400, 1) <= EXACT_WORK_LIMIT);
    }

    #[test]
    fn ties_advance_both_ecdfs_before_measuring_gap() {
        let mut a = vec![1.0, 1.0, 2.0, 3.0];
        let mut b = vec![1.0, 1.0, 2.0, 3.0];
        a.sort_unstable_by(f64::total_cmp);
        b.sort_unstable_by(f64::total_cmp);
        let (d, h, _) = ks_2samp_stat_sorted(&a, &b);
        assert_eq!(d, 0.0);
        assert_eq!(h, 0);

        let mut a = vec![0.0, 0.0, 1.0, 1.0];
        let mut b = vec![0.0, 1.0, 1.0, 1.0];
        a.sort_unstable_by(f64::total_cmp);
        b.sort_unstable_by(f64::total_cmp);
        // At 0.0: F_a = 2/4 = 0.5, F_b = 1/4 = 0.25 => diff = 0.25.
        // At 1.0: F_a = 1.0, F_b = 1.0 => diff = 0.0.
        let (d, h, lcm) = ks_2samp_stat_sorted(&a, &b);
        assert!((d - 0.25).abs() < 1e-15);
        assert_eq!((h, lcm), (1, 4));
    }

    #[test]
    fn zero_weight_rows_never_enter_the_ring_and_roundtrip_matches() {
        let mut ks = FeatureHealthKs::new(2, 10, 4);
        for i in 0..10 {
            assert!(ks.read(0).is_none());
            // Zero-weight extreme outlier must be ignored.
            ks.update(&[1e9, -1e9], 0.0);
            ks.update(&[i as f64, (i % 3) as f64], 1.0);
        }
        let before = ks.read(0).expect("full");
        assert!(before.0 > 0.0 && before.0 <= 1.0);
        assert!(before.1 >= 0.0 && before.1 <= 1.0);
        // Round-trip both compact and named msgpack.
        for bytes in [
            rmp_serde::to_vec(&ks).unwrap(),
            rmp_serde::to_vec_named(&ks).unwrap(),
        ] {
            let mut restored: FeatureHealthKs = rmp_serde::from_slice(&bytes).unwrap();
            assert!(restored.has_shape(2, 10, 4, FEATURE_KS_MAX_STATE_BYTES));
            // A ring past the default cap is held to the cap the spec raised
            // (review 584 M18-2), and refused past the cap given.
            let big = FeatureHealthKs::new(4, 10_000, 100);
            let bytes = feature_ks_state_bytes(4, 10_000);
            assert!(bytes > FEATURE_KS_MAX_STATE_BYTES);
            assert!(big.has_shape(4, 10_000, 100, bytes));
            assert!(!big.has_shape(4, 10_000, 100, bytes - 1));
            assert_eq!(restored.read(0), Some(before));
            assert_eq!(restored.read(1), ks.read(1));
        }
    }

    #[test]
    fn asymptotic_fallback_is_monotone_and_bounded() {
        let p_small = asymptotic_two_sided_p(1000, 300, 0.02);
        let p_mid = asymptotic_two_sided_p(1000, 300, 0.08);
        let p_big = asymptotic_two_sided_p(1000, 300, 0.25);
        assert!((0.0..=1.0).contains(&p_small));
        assert!(p_small > p_mid && p_mid > p_big && p_big >= 0.0);
    }
}

#[cfg(test)]
mod behaviour_tests;
#[cfg(test)]
mod mutant_tests;
