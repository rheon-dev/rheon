//! Conformal variants: asymmetric (signed) adaptive conformal trackers,
//! multi-level conformal slots with non-crossing bound reads, and the
//! standalone per-row conformal p-value ring.
//!
//! # Asymmetric signed conformal ([`SignedConformal`])
//!
//! Two independent quantile trackers on the signed scaled residual
//! `s_t = r_t / σ_t`, each targeting tail probability `α / 2` (matching
//! MAPIE's `AbsoluteConformityScore(sym=False)` with `β = α / 2`):
//!
//! ```text
//! e_hi  = 1{  r_t > q_hi }     m_hi' = m_hi + η (w / w̄) (e_hi − α / 2)
//! e_lo  = 1{ −r_t > q_lo }     m_lo' = m_lo + η (w / w̄) (e_lo − α / 2)
//! ```
//!
//! with shown interval `[pred − m_lo · σ, pred + m_hi · σ]` and **no** clamp
//! at zero (a skewed residual distribution can place one side's quantile on
//! the opposite side of `pred`). Both multipliers start at `Φ⁻¹(1 − α / 2)`
//! (portable [`crate::conformal::upper_z`]). `w` is the row's own weight and
//! `w̄` the stream's mean, as in [`crate::conformal`], for a row learned late
//! too.
//!
//! # Multi-level conformal ([`ConformalSlot`])
//!
//! Independent trackers per nominal coverage level `c_0 < c_1 < … < c_{L-1}`.
//! At read time, [`sort_offsets_non_crossing`] sorts lower and upper offsets
//! non-decreasingly in level so lower bounds are non-increasing and upper
//! bounds are non-decreasing (nested intervals never cross), with zero extra
//! state.
//!
//! # Standalone per-row conformal p-value ([`ConformalPRing`])
//!
//! Unsmoothed conformal p-value (matching `crepes`' `predict_p_online` with
//! `smoothing=False`), read **before** the row enters the ring:
//!
//! ```text
//! p_t = (Σ_i ω_i 1{a_i ≥ a_t} + w_t) / (Σ_i ω_i + w_t),   a = |resid| / σ
//! ```
//!
//! where `ω_i = w_i · decay.factor(age_i)` over the active window of past
//! positive-weight scores, and `w_t` is the test row's own weight (the
//! entries' mean weight for a weightless row, 1 with no weights held), which
//! makes the p-value invariant to the weights' scale. Zero-weight rows never
//! enter the ring (hard rule 9).
//!
//! **Math library.** Default window sizing converts `Decay::Lam` via
//! `libm::log2` before `ceil()` so a last-bit difference cannot shift the
//! discrete integer ring length on construction.

use std::cmp::Ordering;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::clock::{Decay, Stamp};
use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place};
use crate::conformal::{Conformal, HELD_GAIN_BOUND, HeldRow, LateRow, gauss_gain, upper_z};

/// Default row window for `emit_conformal_p` when neither
/// `conformal_p_window_rows` nor `conformal_p_window_size` is given and the
/// half-life is infinite. Without decay every score in the window counts
/// alike and the conformal p-value is exact at any count, so this bounds the
/// state and stands in for no warm-up. On a clock column with a finite
/// half-life the default is a window of the clock instead, ten half-lives
/// long (`rheon_polars`' `Spec::conformal_p_default_span`), and no row count
/// is used.
pub const DEFAULT_CONFORMAL_P_WINDOW_ROWS: usize = 1000;

/// Minimum default row window for `emit_conformal_p` when scaled by a short
/// finite row-clock half-life.
pub const MIN_CONFORMAL_P_WINDOW_ROWS: usize = 10;

/// Fixed per-ring accounting bytes for [`ConformalPRing`].
pub const CONFORMAL_P_FIXED_BYTES: u64 = 64;

/// Platform-independent accounting bytes per stored score in [`ConformalPRing`]
/// (score + clock stamp + weight: 24 bytes).
pub const CONFORMAL_P_ENTRY_BYTES: u64 = 24;

/// Default row window for `emit_conformal_p` given a row-clock `decay` (`None`
/// on an explicit clock column) and per-ring byte budget `per_ring_cap`.
///
/// On a row clock with a finite effective half-life `h`, scales to
/// `ceil(10 * h)` (capturing `1 - 2^-10 ≈ 99.9%` of the decayed weight),
/// floored at [`MIN_CONFORMAL_P_WINDOW_ROWS`]; given `None`,
/// [`DEFAULT_CONFORMAL_P_WINDOW_ROWS`]. Either is capped to fit inside
/// `per_ring_cap` (when `per_ring_cap` holds at least one entry), so a
/// default is never what refuses a spec. A clock column reaches `None` here
/// only under an infinite half-life: with a finite one its default window is
/// ten half-lives of the clock ([`ConformalPWindow::Clock`]), not rows.
pub fn default_conformal_p_window_rows(row_clock_decay: Option<Decay>, per_ring_cap: u64) -> usize {
    let half_life = match row_clock_decay {
        Some(Decay::Halflife(h)) if h.is_finite() && h > 0.0 => Some(h),
        Some(Decay::Lam(l)) if l.is_finite() && l > 0.0 && l < 1.0 => Some(-1.0 / libm::log2(l)),
        _ => None,
    };
    let raw = match half_life {
        None => DEFAULT_CONFORMAL_P_WINDOW_ROWS,
        Some(h) => {
            let scaled = (10.0 * h).ceil();
            if !scaled.is_finite() || scaled >= usize::MAX as f64 {
                usize::MAX
            } else {
                (scaled as usize).max(MIN_CONFORMAL_P_WINDOW_ROWS)
            }
        }
    };
    let avail = per_ring_cap.saturating_sub(CONFORMAL_P_FIXED_BYTES);
    let max_fit = usize::try_from(avail / CONFORMAL_P_ENTRY_BYTES).unwrap_or(usize::MAX);
    if max_fit == 0 { raw } else { raw.min(max_fit) }
}

/// Grid-aware variant of [`default_conformal_p_window_rows`]: takes the
/// longest effective half-life across a spec's decays (keeping
/// [`DEFAULT_CONFORMAL_P_WINDOW_ROWS`] if any decay is infinite or
/// `row_clock_decays` is `None` / empty).
pub fn default_conformal_p_window_rows_for_grid(
    row_clock_decays: Option<&[Decay]>,
    per_ring_cap: u64,
) -> usize {
    let none = || default_conformal_p_window_rows(None, per_ring_cap);
    let Some(decays) = row_clock_decays else {
        return none();
    };
    if decays.is_empty() {
        return none();
    }
    let mut max_hl = 0.0_f64;
    for &d in decays {
        let h = match d {
            Decay::Halflife(h) if h.is_finite() && h > 0.0 => h,
            Decay::Lam(l) if l.is_finite() && l > 0.0 && l < 1.0 => -1.0 / libm::log2(l),
            _ => return none(),
        };
        if h > max_hl {
            max_hl = h;
        }
    }
    if max_hl > 0.0 {
        default_conformal_p_window_rows(Some(Decay::Halflife(max_hl)), per_ring_cap)
    } else {
        none()
    }
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// Asymmetric (two-sided signed) adaptive conformal tracker for one slot and
/// one nominal coverage level `1 − α`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "SavedSigned")]
pub struct SignedConformal {
    alpha: f64,
    rate: f64,
    /// Lower-side multiplier (`lo = pred - m_lo * sigma`), `NaN` until started.
    /// May become negative (no 0-clamp).
    m_lo: f64,
    /// Upper-side multiplier (`hi = pred + m_hi * sigma`), `NaN` until started.
    /// May become negative (no 0-clamp).
    m_hi: f64,
    /// EW realized coverage of the un-crossed emitted interval.
    cov: f64,
    cov_w: f64,
    #[serde(default)]
    w_mean: f64,
    #[serde(default)]
    w_rows: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    held_mean: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    released: f64,
    /// One-sided Gaussian tail density `φ(Φ⁻¹(1 − α/2)) = ½ g(α)` for the
    /// delay-aware step (`conformal_rate = "auto"`). Derived, never written.
    #[serde(skip_serializing)]
    gain: f64,
    /// Starting multiplier `Φ⁻¹(1 − α/2)`. Derived, never written.
    #[serde(skip_serializing)]
    z: f64,
    /// A row learned late, held for its update
    /// ([`SignedConformal::hold_late_row`]).
    #[serde(skip)]
    late: HeldRow,
}

#[derive(Deserialize)]
struct SavedSigned {
    alpha: f64,
    rate: f64,
    m_lo: f64,
    m_hi: f64,
    cov: f64,
    cov_w: f64,
    #[serde(default)]
    w_mean: f64,
    #[serde(default)]
    w_rows: f64,
    #[serde(default)]
    held_mean: f64,
    #[serde(default)]
    released: f64,
}

impl From<SavedSigned> for SignedConformal {
    fn from(s: SavedSigned) -> Self {
        Self {
            alpha: s.alpha,
            rate: s.rate,
            m_lo: s.m_lo,
            m_hi: s.m_hi,
            cov: s.cov,
            cov_w: s.cov_w,
            w_mean: s.w_mean,
            w_rows: s.w_rows,
            held_mean: s.held_mean,
            released: s.released,
            gain: 0.5 * gauss_gain(s.alpha),
            z: upper_z(s.alpha),
            late: HeldRow::default(),
        }
    }
}

impl PartialEq for SignedConformal {
    fn eq(&self, o: &Self) -> bool {
        let bits = |c: &Self| {
            [
                c.alpha,
                c.rate,
                c.m_lo,
                c.m_hi,
                c.cov,
                c.cov_w,
                c.w_mean,
                c.w_rows,
                c.held_mean,
                c.released,
                c.gain,
                c.z,
            ]
            .map(f64::to_bits)
        };
        bits(self) == bits(o)
    }
}

impl SignedConformal {
    /// Construct a fresh signed tracker at target `coverage = 1 − α ∈ (0, 1)`
    /// and step `rate > 0`.
    pub fn new(coverage: f64, rate: f64) -> Result<Self, String> {
        let mut no = crate::Refusals::new();
        if !(coverage > 0.0 && coverage < 1.0) {
            no.refuse(format!(
                "conformal must be above 0 and below 1, but it is {coverage}. Set conformal to \
                 the share of rows whose target the interval should cover, such as 0.9."
            ));
        }
        if !(rate > 0.0 && rate.is_finite()) {
            no.refuse(format!(
                "conformal_rate must be finite and above 0, but it is {rate}. Set \
                 conformal_rate to how fast the interval's width adapts, such as the default \
                 0.05."
            ));
        }
        no.finish()?;
        let alpha = 1.0 - coverage;
        Ok(Self {
            alpha,
            rate,
            m_lo: f64::NAN,
            m_hi: f64::NAN,
            cov: 0.0,
            cov_w: 0.0,
            w_mean: 0.0,
            w_rows: 0.0,
            held_mean: 0.0,
            released: 0.0,
            gain: 0.5 * gauss_gain(alpha),
            z: upper_z(alpha),
            late: HeldRow::default(),
        })
    }

    /// The next update's row is learned late, at its `own` weight times
    /// `age` ([`Conformal::hold_late_row`]).
    pub fn hold_late_row(&mut self, own: f64, age: f64) {
        self.late.hold(own, age);
    }

    /// Check deserialized invariants. Unlike symmetric [`Conformal`], `m_lo`
    /// and `m_hi` may be negative (no 0-clamp), and start/unset together.
    pub fn has_shape(&self) -> bool {
        let unset_or_finite = |v: f64| v.is_nan() || v.is_finite();
        let held = |v: f64| v.is_finite() && v >= 0.0;
        self.alpha > 0.0
            // 1 is `1 − c` of a coverage under the rounding of 1.
            && self.alpha <= 1.0
            && self.rate.is_finite()
            && self.rate > 0.0
            && unset_or_finite(self.m_lo)
            && unset_or_finite(self.m_hi)
            && self.m_lo.is_nan() == self.m_hi.is_nan()
            && (0.0..=1.0).contains(&self.cov)
            && held(self.cov_w)
            && held(self.w_mean)
            && held(self.w_rows)
            && held(self.held_mean)
            && held(self.released)
    }

    /// Raw lower and upper offsets `(q_lo, q_hi) = (m_lo · σ, m_hi · σ)` such
    /// that the interval is `[pred − q_lo, pred + q_hi]`.
    pub fn offsets(&self, sigma: f64) -> Option<(f64, f64)> {
        if self.m_lo.is_finite() && self.m_hi.is_finite() && sigma.is_finite() && sigma > 0.0 {
            Some((self.m_lo * sigma, self.m_hi * sigma))
        } else {
            None
        }
    }

    /// Current signed multipliers `(m_lo, m_hi)` once started.
    pub fn multipliers(&self) -> Option<(f64, f64)> {
        (self.m_lo.is_finite() && self.m_hi.is_finite()).then_some((self.m_lo, self.m_hi))
    }

    /// Realized EW coverage of the shown (un-crossed) interval.
    pub fn coverage(&self) -> Option<f64> {
        (self.cov_w > 0.0).then_some(self.cov)
    }

    /// Nominal miscoverage `α = 1 − coverage`.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Fold one row in without delay (`shown = None, emitted = None, held = 0`).
    pub fn update(&mut self, resid: f64, sigma: f64, lam: f64, w: f64) {
        self.update_against(resid, sigma, lam, w, None, None, 0);
    }

    /// Fold one row in, optionally against delayed shown offsets.
    ///
    /// - `shown`: the tracker's own `(q_lo, q_hi)` at score time (used for the
    ///   independent tail recursion so each level preserves its telescoping
    ///   guarantee). `None` reads `(m_lo * sigma, m_hi * sigma)` now.
    /// - `emitted`: the emitted (sorted across levels, if multi-level) `(q_lo,
    ///   q_hi)` shown to the caller (un-crossed with `min`/`max` when scoring
    ///   realized `coverage`). `None` uses `shown` / current offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn update_against(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<(f64, f64)>,
        emitted: Option<(f64, f64)>,
        held: usize,
    ) {
        self.update_against_inner(resid, sigma, lam, w, shown, emitted, None, held);
    }

    /// Like [`Self::update_against`], but scores realized coverage from a
    /// caller-supplied `hit` (`Some(b)` for a finite emitted interval and
    /// target, `None` to age coverage without folding) while stepping
    /// `(m_lo, m_hi)` against the tracker's own unclamped `shown` / current
    /// offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn update_against_hit(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<(f64, f64)>,
        hit: Option<bool>,
        held: usize,
    ) {
        self.update_against_inner(resid, sigma, lam, w, shown, None, Some(hit), held);
    }

    #[allow(clippy::too_many_arguments)]
    fn update_against_inner(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<(f64, f64)>,
        emitted: Option<(f64, f64)>,
        hit_override: Option<Option<bool>>,
        held: usize,
    ) {
        if self.late.is_held() {
            return self.update_against_inner_late(
                resid,
                sigma,
                lam,
                w,
                shown,
                emitted,
                hit_override,
                held,
            );
        }
        self.update_against_inner_as(
            resid,
            sigma,
            lam,
            w,
            shown,
            emitted,
            hit_override,
            held,
            None,
        );
    }

    /// [`Self::update_against_inner`] of a row learned late, out of line and cold: the
    /// other rows pay one test for it.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn update_against_inner_late(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<(f64, f64)>,
        emitted: Option<(f64, f64)>,
        hit_override: Option<Option<bool>>,
        held: usize,
    ) {
        let late = self.late.take();
        self.update_against_inner_as(
            resid,
            sigma,
            lam,
            w,
            shown,
            emitted,
            hit_override,
            held,
            late,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_against_inner_as(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<(f64, f64)>,
        emitted: Option<(f64, f64)>,
        hit_override: Option<Option<bool>>,
        held: usize,
        late: Option<LateRow>,
    ) {
        let own = late.map_or(w, |l| l.own);
        if !(resid.is_finite() && own > 0.0 && own.is_finite()) {
            self.cov_w *= lam;
            self.w_rows *= lam;
            return;
        }
        self.w_rows *= lam;
        crate::conformal::count_row(
            &mut self.w_rows,
            &mut self.w_mean,
            &mut self.held_mean,
            w,
            held,
            late,
        );
        if !self.m_lo.is_finite() {
            self.released += 1.0;
            if self.released >= 1.0 + self.held_mean {
                self.m_lo = self.z;
                self.m_hi = self.z;
                self.released = 0.0;
            }
            self.cov_w *= lam;
            return;
        }
        let (q_lo, q_hi) = match shown {
            Some(pair) => pair,
            None if sigma.is_finite() && sigma > 0.0 => (self.m_lo * sigma, self.m_hi * sigma),
            None => (f64::NAN, f64::NAN),
        };
        if !(q_lo.is_finite() && q_hi.is_finite()) {
            self.cov_w *= lam;
            return;
        }
        // Realized coverage uses either caller-supplied clamped hit or
        // un-crossed bounds of the emitted interval.
        let hit = match hit_override {
            Some(h) => h,
            None => {
                let (eq_lo, eq_hi) = emitted.unwrap_or((q_lo, q_hi));
                (eq_lo.is_finite() && eq_hi.is_finite()).then(|| {
                    let l_off = (-eq_lo).min(eq_hi);
                    let u_off = (-eq_lo).max(eq_hi);
                    resid >= l_off && resid <= u_off
                })
            }
        };
        if let Some(hit) = hit {
            let cw = lam * self.cov_w + w;
            // (A row so late that its decay underflowed weighs 0 here.)
            if w > 0.0 {
                self.cov = (lam * self.cov_w * self.cov + w * f64::from(hit)) / cw;
            }
            self.cov_w = cw;
        } else {
            self.cov_w *= lam;
        }
        // Independent signed tail updates (no 0-clamp).
        let miss_hi = resid > q_hi;
        let miss_lo = -resid > q_lo;
        let mut eta = self.rate;
        if self.held_mean > 0.0 {
            eta /= 1.0 + self.rate * self.gain * self.held_mean / HELD_GAIN_BOUND;
        }
        let rel = if self.w_mean > 0.0 {
            own / self.w_mean
        } else {
            1.0
        };
        let half_alpha = 0.5 * self.alpha;
        self.m_hi += eta * rel * (f64::from(miss_hi) - half_alpha);
        self.m_lo += eta * rel * (f64::from(miss_lo) - half_alpha);
        if !(self.m_lo.is_finite() && self.m_hi.is_finite()) {
            self.m_lo = self.z;
            self.m_hi = self.z;
        }
    }
}

/// Sort lower offsets `q_lo` and upper offsets `q_hi` in ascending order across
/// levels (which are sorted ascending in nominal coverage `c_0 < c_1 < …`).
///
/// Since `lo[l] = pred - q_lo[l]` and `hi[l] = pred + q_hi[l]`, ascending
/// `q_lo` makes `lo` non-increasing and ascending `q_hi` makes `hi`
/// non-decreasing, so nested intervals never cross. If any level is non-finite,
/// the slices are left unchanged.
pub fn sort_offsets_non_crossing(q_lo: &mut [f64], q_hi: &mut [f64]) {
    if q_lo.len() <= 1 {
        return;
    }
    if q_lo.iter().all(|v| v.is_finite()) {
        q_lo.sort_by(f64::total_cmp);
    }
    if q_hi.iter().all(|v| v.is_finite()) {
        q_hi.sort_by(f64::total_cmp);
    }
}

/// Multi-level or asymmetric conformal state for one output slot.
///
/// Legacy single-level symmetric conformal stays in `Persisted::conformal`
/// (`Vec<Vec<Conformal>>`) untouched; this enum backs multi-level symmetric
/// conformal and single- or multi-level asymmetric conformal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConformalSlot {
    /// One symmetric [`Conformal`] tracker per sorted nominal coverage level.
    Symmetric(Vec<Conformal>),
    /// One asymmetric [`SignedConformal`] tracker per sorted nominal coverage level.
    Asymmetric(Vec<SignedConformal>),
}

impl ConformalSlot {
    /// Construct a fresh slot for sorted coverage `levels`, step `rate`, and
    /// `symmetric` flag.
    pub fn new(levels: &[f64], rate: f64, symmetric: bool) -> Result<Self, String> {
        if symmetric {
            let v = levels
                .iter()
                .map(|&c| Conformal::new(c, rate))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self::Symmetric(v))
        } else {
            let v = levels
                .iter()
                .map(|&c| SignedConformal::new(c, rate))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self::Asymmetric(v))
        }
    }

    /// Number of conformal levels.
    pub fn len(&self) -> usize {
        match self {
            Self::Symmetric(v) => v.len(),
            Self::Asymmetric(v) => v.len(),
        }
    }

    /// True if empty (never happens for validated specs).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Check deserialized shape against a freshly constructed slot.
    pub fn matches_shape(&self, expected: &Self) -> bool {
        match (self, expected) {
            (Self::Symmetric(a), Self::Symmetric(b)) => {
                a.len() == b.len() && a.iter().all(Conformal::has_shape)
            }
            (Self::Asymmetric(a), Self::Asymmetric(b)) => {
                a.len() == b.len() && a.iter().all(SignedConformal::has_shape)
            }
            _ => false,
        }
    }

    /// Raw (pre-sort) `(q_lo, q_hi)` offsets per level into `q_lo` and `q_hi`.
    pub fn raw_offsets(&self, sigma: f64, q_lo: &mut Vec<f64>, q_hi: &mut Vec<f64>) {
        q_lo.clear();
        q_hi.clear();
        match self {
            Self::Symmetric(v) => {
                for c in v {
                    let q = c.radius(sigma).unwrap_or(f64::NAN);
                    q_lo.push(q);
                    q_hi.push(q);
                }
            }
            Self::Asymmetric(v) => {
                for c in v {
                    let (lo, hi) = c.offsets(sigma).unwrap_or((f64::NAN, f64::NAN));
                    q_lo.push(lo);
                    q_hi.push(hi);
                }
            }
        }
    }

    /// Realized coverage at level index `li`.
    pub fn coverage(&self, li: usize) -> Option<f64> {
        match self {
            Self::Symmetric(v) => v.get(li).and_then(Conformal::coverage),
            Self::Asymmetric(v) => v.get(li).and_then(SignedConformal::coverage),
        }
    }

    /// Update every level's tracker.
    ///
    /// `shown` (if `Some`) carries `2 * L` floats `[q_lo_0, q_hi_0, q_lo_1,
    /// q_hi_1, ...]` from score time (pre-sort); `emitted_lo`/`emitted_hi`
    /// carry the sorted offsets shown to the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn update_against(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<&[f64]>,
        emitted: Option<(&[f64], &[f64])>,
        held: usize,
    ) {
        match self {
            Self::Symmetric(v) => {
                for (li, c) in v.iter_mut().enumerate() {
                    let s_rad = shown.map(|s| s[2 * li]);
                    let e_pair = emitted.map(|(lo, hi)| (lo[li], hi[li]));
                    c.update_against_emitted(resid, sigma, lam, w, s_rad, e_pair, held);
                }
            }
            Self::Asymmetric(v) => {
                for (li, c) in v.iter_mut().enumerate() {
                    let s_pair = shown.map(|s| (s[2 * li], s[2 * li + 1]));
                    let e_pair = emitted.map(|(lo, hi)| (lo[li], hi[li]));
                    c.update_against(resid, sigma, lam, w, s_pair, e_pair, held);
                }
            }
        }
    }

    /// The next update's row is learned late, at its `own` weight times
    /// `age`, in every level's tracker ([`Conformal::hold_late_row`]).
    pub fn hold_late_row(&mut self, own: f64, age: f64) {
        match self {
            Self::Symmetric(v) => v.iter_mut().for_each(|c| c.hold_late_row(own, age)),
            Self::Asymmetric(v) => v.iter_mut().for_each(|c| c.hold_late_row(own, age)),
        }
    }

    /// Update every level's tracker, scoring realized coverage from
    /// caller-supplied per-level `hits` (for clamped bounds such as `tobit`)
    /// while stepping each level's quantile multiplier against its own
    /// unclamped `shown` / current offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn update_against_hits(
        &mut self,
        resid: f64,
        sigma: f64,
        lam: f64,
        w: f64,
        shown: Option<&[f64]>,
        hits: &[Option<bool>],
        held: usize,
    ) {
        match self {
            Self::Symmetric(v) => {
                for (li, c) in v.iter_mut().enumerate() {
                    let s_rad = shown.map(|s| s[2 * li]);
                    c.update_against_hit(resid, sigma, lam, w, s_rad, hits[li], held);
                }
            }
            Self::Asymmetric(v) => {
                for (li, c) in v.iter_mut().enumerate() {
                    let s_pair = shown.map(|s| (s[2 * li], s[2 * li + 1]));
                    c.update_against_hit(resid, sigma, lam, w, s_pair, hits[li], held);
                }
            }
        }
    }
}

/// Window policy for [`ConformalPRing`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ConformalPWindow {
    /// Keep at most the last `n` positive-weight calibration scores.
    Rows(usize),
    /// Keep scores whose clock age is strictly less than `span` (`closed = "right"`).
    /// `span_ns` holds exact integer nanoseconds for temporal durations.
    Clock { span: f64, span_ns: Option<i128> },
}

/// One stored calibration score in [`ConformalPRing`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalPEntry {
    pub score: f64,
    pub stamp: Stamp,
    pub weight: f64,
}

/// Standalone per-row conformal p-value ring for one output slot.
///
/// Computes the unsmoothed out-of-sample conformal p-value
/// `(Σ ω_i 1{a_i ≥ a_t} + w_t) / (Σ ω_i + w_t)` over the active window of past
/// scaled residuals `a = |resid| / σ`, with `ω_i = w_i · decay.factor(age_i)`
/// and `w_t` the test row's own weight: in weighted conformal prediction the
/// test point enters the normalised weights with its weight (Tibshirani et al.
/// 2019), so the p-value does not move when every weight is scaled, and at
/// unit weights it is `(count + 1) / (n + 1)`. A row of weight 0, scored and
/// not learned, takes the active entries' mean weight.
///
/// Bounded by `max_state_bytes` through atomic [`HeldCap`]: warns once past
/// half the cap and refuses atomically before exceeding it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalPRing {
    window: ConformalPWindow,
    cap_bytes: u64,
    entries: VecDeque<ConformalPEntry>,
    place: Place,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    warned: bool,
    #[serde(skip)]
    warning: Option<u64>,
}

impl ConformalPRing {
    /// Create a fresh ring with `window` and per-ring byte budget `cap_bytes`.
    pub fn new(window: ConformalPWindow, cap_bytes: u64) -> Self {
        Self {
            window,
            cap_bytes: cap_bytes.max(CONFORMAL_P_FIXED_BYTES),
            entries: VecDeque::new(),
            place: Place::default(),
            over: None,
            warned: false,
            warning: None,
        }
    }

    /// Accounting bytes for a ring holding `n` entries.
    pub fn bytes_for(n: usize) -> u64 {
        CONFORMAL_P_FIXED_BYTES.saturating_add((n as u64).saturating_mul(CONFORMAL_P_ENTRY_BYTES))
    }

    /// Current accounted bytes.
    pub fn state_bytes(&self) -> u64 {
        Self::bytes_for(self.entries.len())
    }

    /// Configured cap bytes for this ring (default [`DEFAULT_STATE_BYTES`]).
    pub fn cap_bytes(&self) -> u64 {
        self.cap_bytes
    }

    /// Whether the ring holds the scores inside a span of the clock, whose
    /// count the data decides (a ring of rows is sized by its setting).
    pub fn is_clocked(&self) -> bool {
        matches!(self.window, ConformalPWindow::Clock { .. })
    }

    /// The clock window span `(units, ns)`, `None` for the rows form.
    pub fn clock_span(&self) -> Option<(f64, Option<i128>)> {
        match self.window {
            ConformalPWindow::Clock { span, span_ns } => Some((span, span_ns)),
            ConformalPWindow::Rows(_) => None,
        }
    }

    /// Hold the ring to the caller's `cap_bytes` from here on, set again on
    /// a load (review 584, P5-1).
    pub fn set_cap(&mut self, cap_bytes: u64) {
        self.cap_bytes = cap_bytes.max(CONFORMAL_P_FIXED_BYTES);
    }

    /// Whether the half-cap warning was raised: the latch a group's notice
    /// reads.
    pub fn warned(&self) -> bool {
        self.warned
    }

    /// Set the half-cap latch with no warning of the ring's own: the caller
    /// said it for the group.
    pub fn mark_warned(&mut self) {
        self.warned = true;
    }

    /// Reset all stored scores and clock state, keeping window and cap.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.place = Place::default();
        self.over = None;
        self.warned = false;
        self.warning = None;
    }

    /// Number of stored scores currently in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no score is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Check deserialized invariants against a freshly constructed ring.
    pub fn matches_shape(&self, expected: &Self) -> bool {
        let valid_window = match self.window {
            ConformalPWindow::Rows(n) => n >= 1 && self.entries.len() <= n,
            ConformalPWindow::Clock { span, .. } => span.is_finite() && span > 0.0,
        };
        // As `ClockHac::has_shape` holds its ring: within the cap, `over`
        // only past it, each stamp finite and the stamps in order (a NaN
        // stamp read its age as 0 and never left a clock window).
        valid_window
            && self.window == expected.window
            // Held to the cap it was saved under, which is damage past it;
            // the caller's cap is set after ([`Self::set_cap`]): a cap is a
            // setting of the run (review 584, P5-1).
            && self.cap_bytes >= CONFORMAL_P_FIXED_BYTES
            && Self::bytes_for(self.entries.len()) <= self.cap_bytes
            && self.over.is_none_or(|b| b > self.cap_bytes)
            && self.entries.iter().all(|e| {
                e.score.is_finite()
                    && e.score >= 0.0
                    && e.weight.is_finite()
                    && e.weight > 0.0
                    && e.stamp.is_finite()
            })
            && self
                .entries
                .iter()
                .zip(self.entries.iter().skip(1))
                .all(|(a, b)| b.stamp.since(a.stamp) >= 0.0)
    }

    /// If a row would have taken this ring past its byte cap, returns
    /// `(attempted_bytes, cap_bytes)`.
    pub fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|b| (b, self.cap_bytes))
    }

    /// Drain the once-per-group warning raised when state crosses half of its cap.
    pub fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|b| (b, self.cap_bytes))
    }

    /// Whether entry `older` has expired at `now` under a clock window
    /// (`closed = "right"`: age `>= span` is outside).
    #[inline]
    fn expired(&self, now: Stamp, older: Stamp) -> bool {
        match self.window {
            ConformalPWindow::Rows(_) => false,
            ConformalPWindow::Clock { span, span_ns } => {
                now.cmp_span_ns(older, span, span_ns) != Ordering::Less
            }
        }
    }

    /// Evaluate the out-of-sample unsmoothed conformal p-value for scaled score
    /// `a_t = |resid_t| / σ_t` read at `now` (from `stamp` if provided, else
    /// `place.peek(d_clock)`), without mutating the ring.
    ///
    /// Returns `None` if `a_t` is not finite/non-negative or if no active
    /// calibration entry remains in the window.
    pub fn p_value_at(
        &self,
        a_t: f64,
        d_clock: f64,
        stamp: Option<Stamp>,
        decay: Decay,
        w_t: f64,
    ) -> Option<f64> {
        if !(a_t.is_finite() && a_t >= 0.0) || self.entries.is_empty() {
            return None;
        }
        let now = stamp.unwrap_or_else(|| self.place.peek(d_clock));
        let mut ge = 0.0;
        let mut total = 0.0;
        let mut active = 0usize;
        let mut weighed = 0usize;
        for e in &self.entries {
            if self.expired(now, e.stamp) {
                continue;
            }
            active += 1;
            let age = now.since(e.stamp).max(0.0);
            let om = e.weight * decay.factor(age);
            if om > 0.0 && om.is_finite() {
                total += om;
                weighed += 1;
                if e.score >= a_t {
                    ge += om;
                }
            }
        }
        if active == 0 {
            return None;
        }
        // The test row's own weight; a weightless row the entries' mean.
        let own = if w_t > 0.0 && w_t.is_finite() {
            w_t
        } else if weighed > 0 {
            total / weighed as f64
        } else {
            1.0
        };
        Some((ge + own) / (total + own))
    }

    /// Advance the ring's clock by `(d_clock, stamp)` and push a positive-weight
    /// score `a_t = |resid| / σ` if finite.
    ///
    /// - Zero-weight rows (`w <= 0.0`) do nothing and leave the clock where it
    ///   was (hard rule 9).
    /// - Non-finite scores (warmup / null target) advance the clock and expire
    ///   aged entries without storing a score.
    /// - Under `ConformalPWindow::Clock`, expiry and the [`HeldCap`] check run
    ///   atomically: if the new entry would exceed `cap_bytes`, `self.entries`
    ///   and `self.place` are NOT mutated and `self.over` records the attempted
    ///   size.
    pub fn push(&mut self, a_t: f64, d_clock: f64, stamp: Option<Stamp>, w: f64) {
        if !(w > 0.0 && w.is_finite()) {
            return;
        }
        if self.over.is_some() {
            return;
        }
        // A row older than the newest place (under `label_clock`, a row
        // whose label came after younger rows were learned) is held by its
        // own time, in its place among the entries, and leaves the place
        // where it stands: the window expires at the newest place, which
        // every later read is at or past, and a row already outside it
        // there is stored nowhere.
        let late = match (stamp, self.place.last()) {
            (Some(s), Some(last)) => s.cmp_span(last, 0.0) == Ordering::Less,
            _ => false,
        };
        let now = match (late, self.place.last()) {
            (true, Some(last)) => last,
            _ => stamp.unwrap_or_else(|| self.place.peek(d_clock)),
        };
        let scored =
            a_t.is_finite() && a_t >= 0.0 && !(late && stamp.is_some_and(|s| self.expired(now, s)));
        let drop_count = match self.window {
            ConformalPWindow::Rows(max_n) => {
                if scored && self.entries.len() >= max_n {
                    self.entries.len() - max_n + 1
                } else {
                    0
                }
            }
            ConformalPWindow::Clock { .. } => self
                .entries
                .iter()
                .take_while(|e| self.expired(now, e.stamp))
                .count(),
        };
        let add_one = usize::from(scored);
        let projected_len = self.entries.len() - drop_count + add_one;
        let with_bytes = Self::bytes_for(projected_len);
        let cap_bytes = self.cap_bytes;
        let mut hc = HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        };
        if add_one > 0 && !hc.admit(with_bytes, cap_bytes) {
            return;
        }
        // Admitted: commit expiry, clock advance, push, and warning check.
        for _ in 0..drop_count {
            self.entries.pop_front();
        }
        if let Some(s) = stamp.filter(|_| !late) {
            self.place.hand(s);
        }
        let stepped = self.place.step(d_clock);
        if add_one > 0 {
            let entry = ConformalPEntry {
                score: a_t,
                stamp: stamp.filter(|_| late).unwrap_or(stepped),
                weight: w,
            };
            if late {
                self.insert_late(entry);
            } else {
                self.entries.push_back(entry);
            }
            let bytes = Self::bytes_for(self.entries.len());
            let mut hc = HeldCap {
                over: &mut self.over,
                warned: &mut self.warned,
                warning: &mut self.warning,
            };
            hc.note(bytes, cap_bytes);
        }
    }

    /// A late row's entry, after every entry at or before its stamp: the
    /// entries stay in order of their stamps, as expiry reads them from the
    /// front. Out of [`Self::push`] and cold, so a row pushed in order pays
    /// one comparison.
    #[cold]
    #[inline(never)]
    fn insert_late(&mut self, entry: ConformalPEntry) {
        let at = self
            .entries
            .partition_point(|e| e.stamp.cmp_span(entry.stamp, 0.0) != Ordering::Greater);
        self.entries.insert(at, entry);
    }

    /// Default ring budget for a single-slot spec.
    pub fn default_cap_bytes() -> u64 {
        DEFAULT_STATE_BYTES
    }
}

#[cfg(test)]
#[path = "conformal_variants_coverage_tests.rs"]
mod coverage_tests;

#[cfg(test)]
#[path = "conformal_variants_recursion_tests.rs"]
mod recursion_tests;

#[cfg(test)]
#[path = "conformal_variants_ring_tests.rs"]
mod ring_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn slot_run(symmetric: bool, scale: f64, held: usize) -> ConformalSlot {
        let mut c = ConformalSlot::new(&[0.8, 0.9], 0.05, symmetric).unwrap();
        let mut s = 99u64;
        for i in 0..400 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let resid = (u - 0.4) * 3.0;
            let w = if i % 7 == 3 { 0.0 } else { (0.3 + u) * scale };
            let resid = if i % 13 == 5 { f64::NAN } else { resid };
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            c.raw_offsets(1.0, &mut lo, &mut hi);
            c.update_against(resid, 1.0, 0.99, w, None, Some((&lo, &hi)), held);
        }
        c
    }

    /// The multi-level trackers step by `w / w̄`, so scaling every weight
    /// by a power of two leaves every offset and coverage to the bit; a
    /// weightless or unusable row moves no offset (review 584 M18-10).
    #[test]
    fn a_conformal_slot_is_free_of_the_weights_scale() {
        for symmetric in [true, false] {
            let one = slot_run(symmetric, 1.0, 0);
            for k in [-6, 5] {
                let other = slot_run(symmetric, 2f64.powi(k), 0);
                let (mut a, mut b, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                one.raw_offsets(1.0, &mut a, &mut b);
                other.raw_offsets(1.0, &mut c, &mut d);
                assert_eq!(a, c, "{symmetric} 2^{k}");
                assert_eq!(b, d, "{symmetric} 2^{k}");
                for li in 0..2 {
                    assert_eq!(one.coverage(li), other.coverage(li));
                }
            }
            let mut c = slot_run(symmetric, 1.0, 0);
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            c.raw_offsets(1.0, &mut lo, &mut hi);
            for (r, w) in [(1.0, 0.0), (f64::NAN, 1.0), (1.0, f64::NAN)] {
                c.update_against(r, 1.0, 0.99, w, None, Some((&lo, &hi)), 0);
                let (mut l2, mut h2) = (Vec::new(), Vec::new());
                c.raw_offsets(1.0, &mut l2, &mut h2);
                assert_eq!((&lo, &hi), (&l2, &h2), "{symmetric} {r} {w}");
            }
        }
    }

    /// Rows waiting for their labels change the step (the delay-aware
    /// rate, and the start's wait): the same residuals with five rows held
    /// end on other offsets than with none, each a number.
    #[test]
    fn held_rows_change_the_conformal_step() {
        for symmetric in [true, false] {
            let offsets = |c: &ConformalSlot| {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                c.raw_offsets(1.0, &mut a, &mut b);
                a.into_iter().chain(b).collect::<Vec<f64>>()
            };
            let free = offsets(&slot_run(symmetric, 1.0, 0));
            let held = offsets(&slot_run(symmetric, 1.0, 5));
            assert!(
                free.iter().chain(&held).all(|v| v.is_finite()),
                "{symmetric}"
            );
            assert_ne!(free, held, "{symmetric}");
        }
    }

    /// A residual exactly at the emitted bound is inside the interval, and
    /// one exactly at the tracker's radius is no miss.
    #[test]
    fn the_bound_itself_is_a_hit() {
        let mut c = Conformal::new(0.9, 0.05).unwrap();
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        let mut slot = ConformalSlot::Symmetric(vec![c.clone()]);
        // Past the start, so the tracker steps.
        for _ in 0..3 {
            slot.raw_offsets(1.0, &mut lo, &mut hi);
            slot.update_against(0.1, 1.0, 1.0, 1.0, None, Some((&lo, &hi)), 0);
        }
        slot.raw_offsets(1.0, &mut lo, &mut hi);
        let ConformalSlot::Symmetric(v) = &mut slot else {
            unreachable!()
        };
        c = v[0].clone();
        let r = hi[0];
        let before = c.coverage();
        c.update_against_emitted(r, 1.0, 1.0, 1.0, None, Some((-lo[0], hi[0])), 0);
        assert!(
            c.coverage().unwrap() >= before.unwrap(),
            "at the bound: a hit"
        );
        let mut d = c.clone();
        let m0 = d.radius(1.0).unwrap();
        d.update_against_emitted(m0, 1.0, 1.0, 1.0, None, Some((-m0, m0)), 0);
        assert!(
            d.radius(1.0).unwrap() <= m0,
            "at the radius: no miss, the radius shrinks"
        );
    }

    #[test]
    fn signed_conformal_telescoping_identity_and_negative_multiplier() {
        let mut c = SignedConformal::new(0.9, 0.05).unwrap();
        assert!(c.has_shape());
        assert_eq!(c.offsets(1.0), None);
        assert_eq!(c.coverage(), None);

        // First row starts the tracker at z = Phi^-1(0.95).
        c.update(0.1, 1.0, 1.0, 1.0);
        let (m0_lo, m0_hi) = c.multipliers().unwrap();
        assert_eq!(m0_lo, m0_hi);
        assert!((m0_lo - 1.6448536269514722).abs() < 1e-8);

        // Feed strictly positive residuals (skewed right): m_lo drops below 0
        // (no 0-clamp!) while m_hi rises.
        let mut sum_lo = 0.0;
        let mut sum_hi = 0.0;
        for i in 0..800 {
            let r = 2.0 + (i % 5) as f64 * 0.5;
            let (q_lo, q_hi) = c.offsets(1.0).unwrap();
            let miss_lo = f64::from(-r > q_lo);
            let miss_hi = f64::from(r > q_hi);
            sum_lo += miss_lo - 0.05;
            sum_hi += miss_hi - 0.05;
            c.update(r, 1.0, 1.0, 1.0);
        }
        let (m_lo, m_hi) = c.multipliers().unwrap();
        assert!(m_lo < 0.0, "signed tracker must allow m_lo < 0: {m_lo}");
        assert!(m_hi > 2.0, "m_hi tracks upper tail: {m_hi}");
        assert!(
            ((m_lo - m0_lo) - 0.05 * sum_lo).abs() < 1e-11,
            "telescoping m_lo"
        );
        assert!(
            ((m_hi - m0_hi) - 0.05 * sum_hi).abs() < 1e-11,
            "telescoping m_hi"
        );
        assert!(c.has_shape());
    }

    #[test]
    fn sort_offsets_prevents_nested_crossing() {
        let mut q_lo = [2.1, 1.8, 2.5];
        let mut q_hi = [1.9, 2.4, 2.0];
        sort_offsets_non_crossing(&mut q_lo, &mut q_hi);
        assert_eq!(q_lo, [1.8, 2.1, 2.5]);
        assert_eq!(q_hi, [1.9, 2.0, 2.4]);
        // Lower bounds pred - q_lo are non-increasing; upper bounds pred + q_hi non-decreasing.
        let pred = 10.0;
        let los: Vec<f64> = q_lo.iter().map(|&q| pred - q).collect();
        let his: Vec<f64> = q_hi.iter().map(|&q| pred + q).collect();
        assert!(los.windows(2).all(|w| w[0] >= w[1]));
        assert!(his.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn conformal_p_ring_exact_rank_decay_and_rule9() {
        let mut ring = ConformalPRing::new(ConformalPWindow::Rows(100), DEFAULT_STATE_BYTES);
        let inf = Decay::Halflife(f64::INFINITY);
        assert_eq!(ring.p_value_at(1.0, 0.0, None, inf, 1.0), None);

        // Zero-weight first row leaves ring empty (Rule 9).
        ring.push(0.5, 0.0, None, 0.0);
        assert!(ring.is_empty());

        let scores = [0.2, 0.8, 1.5, 0.4, 2.0];
        for (i, &a) in scores.iter().enumerate() {
            ring.push(a, if i == 0 { 0.0 } else { 1.0 }, None, 1.0);
        }
        // Score 0.8: entries >= 0.8 are {0.8, 1.5, 2.0} (3 of 5) -> (3 + 1)/(5 + 1) = 4/6.
        let p = ring.p_value_at(0.8, 1.0, None, inf, 1.0).unwrap();
        assert!((p - 4.0 / 6.0).abs() < 1e-15);

        // Zero-weight row does not enter ring or advance clock.
        ring.push(99.0, 1.0, None, 0.0);
        assert_eq!(ring.len(), 5);
        assert!((ring.p_value_at(0.8, 1.0, None, inf, 1.0).unwrap() - 4.0 / 6.0).abs() < 1e-15);

        // Decayed weighted check against explicit sum.
        let hl = 5.0;
        let dec = Decay::Halflife(hl);
        let mut wring = ConformalPRing::new(ConformalPWindow::Rows(100), DEFAULT_STATE_BYTES);
        let ws = [1.0, 2.0, 0.5, 1.5, 0.8];
        for i in 0..5 {
            wring.push(scores[i], if i == 0 { 0.0 } else { 1.0 }, None, ws[i]);
        }
        let a_t = 0.8;
        let got = wring.p_value_at(a_t, 1.0, None, dec, 1.0).unwrap();
        let mut ge = 0.0;
        let mut tot = 0.0;
        for i in 0..5 {
            let age = (5 - i) as f64;
            let om = ws[i] * 0.5_f64.powf(age / hl);
            tot += om;
            if scores[i] >= a_t {
                ge += om;
            }
        }
        let want = (ge + 1.0) / (tot + 1.0);
        assert!((got - want).abs() < 1e-15, "{got} vs {want}");
    }

    /// Fable 2026-12-10, Q3: a row pushed after younger ones (under
    /// `label_clock`, a row whose label came late) is held by its own
    /// stamp, in its place, at its own weight: the p-value at each read is
    /// the direct sum over the rows pushed, by their own times, younger than
    /// the window there; the entries stay in order and the place does not
    /// step back; a row already outside the window at the newest place is
    /// stored nowhere.
    #[test]
    fn a_late_row_is_held_by_its_own_time() {
        let (span, hl) = (10.0, 6.0);
        let dec = Decay::Halflife(hl);
        let window = ConformalPWindow::Clock {
            span,
            span_ns: None,
        };
        let mut ring = ConformalPRing::new(window, DEFAULT_STATE_BYTES);
        let mut pushed: Vec<(f64, f64, f64)> = Vec::new();
        let mut newest: Option<f64> = None;
        let mut late = 0;
        // Each row at `t = i`, pushed in the order of `t + delay`.
        let mut order: Vec<(f64, f64, f64, f64)> = (0..60u32)
            .map(|i| {
                let t = f64::from(i);
                let delay = [1.0, 6.0, 2.0, 13.0, 3.0][i as usize % 5];
                let score = f64::from((i * 7) % 11) / 4.0;
                (t + delay, t, score, 0.5 + f64::from(i % 3))
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        for (_, t, score, w) in order {
            let d = newest.map_or(0.0, |n: f64| (t - n).max(0.0));
            late += usize::from(newest.is_some_and(|n| t < n));
            ring.push(score, d, Some(Stamp::from(t)), w);
            let now = newest.map_or(t, |n| n.max(t));
            newest = Some(now);
            if now - t < span {
                pushed.push((t, score, w));
            }
            assert!(ring.matches_shape(&ConformalPRing::new(window, DEFAULT_STATE_BYTES)));
            assert_eq!(ring.place.last(), Some(Stamp::from(now)));
            for a_t in [0.3, 1.0, 2.2] {
                let (mut ge, mut tot) = (0.0, 0.0);
                for &(ti, si, wi) in pushed.iter().filter(|(ti, ..)| now - ti < span) {
                    let om = wi * dec.factor(now - ti);
                    tot += om;
                    if si >= a_t {
                        ge += om;
                    }
                }
                let got = ring.p_value_at(a_t, 0.0, Some(Stamp::from(now)), dec, 1.0);
                let want = (ge + 1.0) / (tot + 1.0);
                let got = got.unwrap_or_else(|| panic!("a p-value at {now}"));
                assert!((got - want).abs() < 1e-14, "at {now}: {got} vs {want}");
            }
        }
        assert!(late > 20, "the fixture: rows pushed late, {late}");
        assert!(
            ring.len() < 20,
            "the rows past the window are gone: {}",
            ring.len()
        );
    }

    /// The test row enters at its own weight, so scaling every weight by
    /// `2^k` leaves the p-value to the bit (review 584 M18-1); at weights
    /// of 0.01 the old `+ 1` read no p below a third.
    #[test]
    fn conformal_p_value_is_free_of_the_weights_scale() {
        let hl = Decay::Halflife(7.0);
        let scores = [0.2, 0.8, 1.5, 0.4, 2.0, 0.1, 0.9];
        let ws = [1.0, 2.0, 0.5, 1.5, 0.8, 1.2, 0.3];
        let at = |scale: f64, w_t: f64| {
            let mut ring = ConformalPRing::new(ConformalPWindow::Rows(100), DEFAULT_STATE_BYTES);
            for (i, (&a, &w)) in scores.iter().zip(&ws).enumerate() {
                ring.push(a, if i == 0 { 0.0 } else { 1.0 }, None, w * scale);
            }
            ring.p_value_at(2.5, 1.0, None, hl, w_t * scale).unwrap()
        };
        let one = at(1.0, 0.7);
        for k in [-10, -3, 3, 10] {
            assert_eq!(at(2f64.powi(k), 0.7).to_bits(), one.to_bits(), "2^{k}");
        }
        // The largest score of the window at tiny weights reads below a third.
        assert!(at(0.01, 1.0) < 0.2);
        // A weightless row reads at the entries' mean weight: unit weights
        // give `(0 + 1) / (n + 1)`.
        let mut ring = ConformalPRing::new(ConformalPWindow::Rows(100), DEFAULT_STATE_BYTES);
        for i in 0..4 {
            ring.push(i as f64, 1.0, None, 1.0);
        }
        let inf = Decay::Halflife(f64::INFINITY);
        assert_eq!(ring.p_value_at(9.0, 1.0, None, inf, 0.0), Some(0.2));
    }

    /// A restored ring is held as `ClockHac`'s is, bound by bound (review
    /// 584 M18-13): within its cap, `over` only past it, finite stamps in
    /// order.
    #[test]
    fn conformal_p_ring_restore_is_held_bound_by_bound() {
        let window = ConformalPWindow::Clock {
            span: 10.0,
            span_ns: None,
        };
        let cap = ConformalPRing::bytes_for(3);
        let fresh = ConformalPRing::new(window, cap);
        let mut ring = fresh.clone();
        for i in 0..3 {
            ring.push(1.0, 1.0, Some(Stamp::from(i as f64)), 1.0);
        }
        assert!(ring.matches_shape(&fresh));
        let mut nan = ring.clone();
        nan.entries[1].stamp = Stamp::Raw(f64::NAN, 0.0);
        assert!(!nan.matches_shape(&fresh));
        let mut back = ring.clone();
        back.entries.swap(0, 2);
        assert!(!back.matches_shape(&fresh));
        let mut full = ring.clone();
        full.entries.push_back(full.entries[2]);
        assert!(!full.matches_shape(&fresh));
        let mut under = ring.clone();
        under.over = Some(cap);
        assert!(!under.matches_shape(&fresh));
        let mut past = ring.clone();
        past.over = Some(cap + 1);
        assert!(past.matches_shape(&fresh));
    }

    #[test]
    fn conformal_p_ring_clock_window_and_atomic_held_cap() {
        // Cap allows 4 entries: 64 + 4*24 = 160 bytes; half is 80 bytes (entry 1 = 88 > 80 warns!).
        let cap = ConformalPRing::bytes_for(4);
        let mut ring = ConformalPRing::new(
            ConformalPWindow::Clock {
                span: 10.0,
                span_ns: None,
            },
            cap,
        );
        let inf = Decay::Halflife(f64::INFINITY);
        for i in 0..4 {
            ring.push(i as f64, 1.0, Some(Stamp::from(i as f64)), 1.0);
        }
        assert!(ring.take_state_warning().is_some());
        assert_eq!(ring.state_over_cap(), None);
        assert_eq!(ring.len(), 4);

        // 5th entry within span 10 would exceed cap: refused atomically!
        let snapshot = ring.entries.clone();
        ring.push(4.0, 1.0, Some(Stamp::from(4.0)), 1.0);
        assert_eq!(
            ring.state_over_cap(),
            Some((ConformalPRing::bytes_for(5), cap))
        );
        assert_eq!(
            ring.entries, snapshot,
            "atomic refusal leaves entries unchanged"
        );

        // Fresh ring: stamp-aware read expires entries >= span old without mutating.
        let mut ring2 = ConformalPRing::new(
            ConformalPWindow::Clock {
                span: 10.0,
                span_ns: None,
            },
            DEFAULT_STATE_BYTES,
        );
        ring2.push(0.1, 0.0, Some(Stamp::from(0.0)), 1.0);
        ring2.push(2.0, 5.0, Some(Stamp::from(5.0)), 1.0);
        // At t = 10.0, t=0.0 is age 10.0 >= 10.0 (expired under right-closed), only t=5.0 (2.0) active.
        let p = ring2
            .p_value_at(1.0, 5.0, Some(Stamp::from(10.0)), inf, 1.0)
            .unwrap();
        assert!((p - (1.0 + 1.0) / (1.0 + 1.0)).abs() < 1e-15);
        assert_eq!(ring2.len(), 2, "read did not mutate ring");
        // At t = 15.0, both entries expired -> None.
        assert_eq!(
            ring2.p_value_at(1.0, 10.0, Some(Stamp::from(15.0)), inf, 1.0),
            None
        );
    }

    #[test]
    fn default_conformal_p_window_scales_with_row_clock_half_life() {
        let cap = DEFAULT_STATE_BYTES;
        // Explicit clock (None) or infinite half-life keeps 1,000.
        assert_eq!(
            default_conformal_p_window_rows(None, cap),
            DEFAULT_CONFORMAL_P_WINDOW_ROWS
        );
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Halflife(f64::INFINITY)), cap),
            DEFAULT_CONFORMAL_P_WINDOW_ROWS
        );
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Lam(1.0)), cap),
            DEFAULT_CONFORMAL_P_WINDOW_ROWS
        );
        // Row clock with finite half-life scales to ceil(10 * h), floored at 10.
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Halflife(50.0)), cap),
            500
        );
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Halflife(200.0)), cap),
            2_000
        );
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Halflife(0.5)), cap),
            MIN_CONFORMAL_P_WINDOW_ROWS
        );
        // Very long half-life is bounded to fit per_ring_cap.
        let max_fit = ((cap - CONFORMAL_P_FIXED_BYTES) / CONFORMAL_P_ENTRY_BYTES) as usize;
        assert_eq!(
            default_conformal_p_window_rows(Some(Decay::Halflife(100_000.0)), cap),
            max_fit
        );
        // Grid takes longest finite half-life, or 1,000 if any entry is infinite.
        assert_eq!(
            default_conformal_p_window_rows_for_grid(
                Some(&[Decay::Halflife(20.0), Decay::Halflife(150.0)]),
                cap
            ),
            1_500
        );
        assert_eq!(
            default_conformal_p_window_rows_for_grid(
                Some(&[Decay::Halflife(20.0), Decay::Halflife(f64::INFINITY)]),
                cap
            ),
            DEFAULT_CONFORMAL_P_WINDOW_ROWS
        );
    }

    #[test]
    fn slot_update_against_hits_decouples_clamped_coverage_from_multipliers() {
        for symmetric in [true, false] {
            let mut clamped = ConformalSlot::new(&[0.8, 0.95], 0.05, symmetric).unwrap();
            let mut raw = ConformalSlot::new(&[0.8, 0.95], 0.05, symmetric).unwrap();
            // Warmup row initializes multipliers.
            clamped.update_against_hits(0.2, 1.0, 1.0, 1.0, None, &[Some(true), Some(true)], 0);
            raw.update_against(0.2, 1.0, 1.0, 1.0, None, None, 0);

            // Step with clamped hits differing from raw unclamped intervals.
            clamped.update_against_hits(0.2, 1.0, 1.0, 1.0, None, &[Some(false), Some(true)], 0);
            raw.update_against(0.2, 1.0, 1.0, 1.0, None, None, 0);
            assert_eq!(clamped.coverage(0), Some(0.0));
            assert_eq!(clamped.coverage(1), Some(1.0));
            assert_eq!(raw.coverage(0), Some(1.0));
            assert_eq!(raw.coverage(1), Some(1.0));

            // Offsets (multipliers) match raw unclamped recursion bit-for-bit.
            let (mut c_lo, mut c_hi, mut r_lo, mut r_hi) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            clamped.raw_offsets(1.0, &mut c_lo, &mut c_hi);
            raw.raw_offsets(1.0, &mut r_lo, &mut r_hi);
            assert_eq!(c_lo, r_lo);
            assert_eq!(c_hi, r_hi);
        }
    }
}
