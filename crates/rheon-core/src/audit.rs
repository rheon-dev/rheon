//! `audit`: what a stream's columns hold, read in one pass (docs/PLAN.md task
//! 223 (b)).
//!
//! It learns nothing and predicts nothing. Per column it counts what the
//! models cannot learn from, and measures what makes a column hard to learn
//! from; per stream it measures the clock. Every statistic is over the rows
//! the model is stepped with, in the order they come, and each is held in
//! memory that does not grow with the stream: a column costs a few hundred
//! numbers, whatever the number of rows.
//!
//! **Per column**, on each row:
//!
//! - *what is not a number a model can take*: a null (the plumbing writes
//!   [`NULL`] for one), any other NaN, `+inf`, `-inf`, and a finite value
//!   past [`crate::INPUT_BOUND`], each counted apart. A null is told from a
//!   NaN by [`NULL`]'s payload alone, so a NaN in the data that carries
//!   exactly that payload (read from a file, since no arithmetic produces
//!   it) counts as a null. Every other value is *usable*, and the rest is
//!   over the usable values alone;
//! - *moments*: the count `n`, the mean, and the central sums `M2`, `M3`,
//!   `M4`, by Terriberry's one-pass update (Pébay 2008, eq. 2.1-2.3), the
//!   mean a compensated pair ([`crate::comp`]):
//!
//!   ```text
//!   n' = n + 1   d = x − m   e = d / n'   t = d·e·n
//!   M4' = M4 + t·e²·(n'² − 3n' + 3) + 6e²·M2 − 4e·M3
//!   M3' = M3 + t·e·(n' − 2) − 3e·M2
//!   M2' = M2 + t                      m' = m + e
//!   ```
//!
//!   read back as `std = √(M2 / (n − 1))`, `skew = √n·M3 / M2^1.5` and the
//!   excess kurtosis `n·M4 / M2² − 3` (both biased, scipy's defaults), with
//!   the smallest and largest values;
//! - *repeats*: the counts of the distinct values, exact while there are at
//!   most `distinct_cap` of them, so the distinct count is exact up to the
//!   cap. Past it the counts are a Misra-Gries summary (Misra & Gries 1982)
//!   of `distinct_cap` counters: a value not held decrements every counter,
//!   and each count is then at most `D` below its true one, `D` the number
//!   of decrements, which is at most `n / (distinct_cap + 1)`. The most
//!   repeated value and the next one's count are read from the counters,
//!   with `D` beside them;
//! - *runs*: the longest run of one value on consecutive rows, and how many
//!   rows hold the value of the row before, out of the rows whose row before
//!   was usable too, beside `Σ p_v²` over the counted values' shares, the
//!   share independent rows would give. A row that is not usable ends a
//!   run;
//! - *the smallest change*: the smallest nonzero `|x_t − x_{t−1}|` over
//!   consecutive usable rows, and how many changes sit at it (review 6,
//!   C-1). Two changes of one step of a grid differ in their doubles by
//!   the rounding of the values they are taken between, at most `2ε` of
//!   the larger magnitude each, so a change within `8ε·S` of the smallest
//!   ([`STEP_ROUNDING`]), `S` the largest magnitude seen, counts at it.
//!   Beside `equal_prev`, the changes at 0, it says whether a column's
//!   repeats are one of its steps (a value on a coarse grid, whose smallest
//!   step is common) or an atom a smooth column does not have (a stale
//!   feed, whose smallest change is one of a kind);
//! - *persistence*: the moments of the pairs `(x_{t-1}, x_t)` of consecutive
//!   usable rows, a bivariate Welford update, read back as the lag-1
//!   autocorrelation `S_ab / √(S_aa·S_bb)` and the Dickey-Fuller statistic of
//!   the regression of `x_t` on `x_{t-1}` with a constant, `τ = (ρ̂ − 1) /
//!   se(ρ̂)`, `ρ̂ = S_ab / S_aa`, `se² = (S_bb − S_ab²/S_aa) / ((n − 2)·S_aa)`
//!   (statsmodels' `adfuller` with no lags and a constant). An exact fit
//!   has `se = 0`, and reads `+inf` at `ρ̂ ≥ 1` (a counter, a clock in
//!   epoch seconds), `−inf` below;
//! - *location and spread, robustly*: the median and the median absolute
//!   deviation, exact from the counts while they are exact, and otherwise
//!   from a t-digest (Dunning & Ertl 2019) of uniform rank resolution:
//!   centroids of at most `2n / COMPRESSION` rows each, so a rank is known
//!   to within about `1 / COMPRESSION` of the stream. The largest robust z
//!   is `max(max − median, median − min) / (1.4826·MAD)`. [`crate::EwQuantile`]
//!   is a relative-error sketch: it resolves a value to `0.78%` of its own
//!   size, so a column at a level of 1e4 with a spread of 1 would read its
//!   median to within 78 of its spread, and the digest reads it to a rank.
//!
//! **Per pair of columns**, when `pairs` asks (`k(k − 1)/2` of them): over
//! the rows where both are usable, the bivariate moments and the
//! correlation, and the rows on which the two are equal.
//!
//! **The clock**, when the stream has one: each step between consecutive
//! rows is a *duplicate stamp* at 0, a *gap* at or past `gap_cap`, and
//! otherwise a *regular* step, whose mean, spread, coefficient of variation
//! and largest value are kept. The step is the time that passed, uncapped:
//! the plumbing hands an audit the stream's elapsed step where it hands a
//! model `d_clock`, the step after `gap_cap`, which an audit's largest step
//! read as the cap (review 6, C-5). Nothing decays, so nothing else reads
//! it.
//!
//! **A row's weight** goes into `n_eff`, the accumulated weight before the
//! row, undecayed (CLAUDE.md hard rule 8; `audit` has no decay). A row of
//! weight 0 counts in no clock and learns nothing (hard rule 9; the user,
//! 2026-11-21): its step goes to the next row's, and its values reach no
//! count, moment, counter, run, lag or pair, so every column, pair and the
//! clock read as the stream with that row left out. Any other weight moves
//! `n_eff` alone, and only where it is usable and above 0: a value is a
//! value whatever its row weighs, so a row of a weight that is not usable
//! (past the bound, not a number, or below 0) is counted with no weight. A bank's
//! `audit` takes no weight column, so every row it reads weighs 1. Nor does
//! `audit` refuse a value that is not usable, as every other model does
//! ([`OnlineModel`]): it counts it, which is the point.
//!
//! **Merging** ([`Audit::merge`]) two audits of different streams -- two
//! groups, or two runs over different files -- gives what one audit of both
//! would give for the counts, the moments (Pébay's pairwise formulas, exact
//! but for rounding), the longest run (the larger), the rows equal to the
//! row before, the lag pairs, the pair moments and the clock. Two are not
//! exact: the counters past the cap merge as Misra-Gries summaries do
//! (Agarwal et al. 2012), with the error bounds added, and the t-digests by
//! recompressing their centroids together. A run or a lag pair that would
//! have spanned the two streams is not counted, since they were not one.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasherDefault, Hasher};

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place, check_max_state_bytes};
use crate::{
    INPUT_BOUND, ModelState, OnlineModel, Stamp, State, StateError, Step, WindowClosed,
    check_schema, comp,
};

#[path = "audit/hll.rs"]
pub mod hll;
#[path = "audit/hll_tables.rs"]
mod hll_tables;

pub use hll::{
    HLL_CLOCK_ENTRY_BYTES, HLL_CLOCK_HEAP_ENTRY_BYTES, HLL_HEAP_SLACK, HLL_ROW_ENTRY_BYTES,
    HLL_ROW_HEAP_ENTRY_BYTES, Hll, MAX_DISTINCT_PRECISION, MIN_DISTINCT_PRECISION, splitmix64,
};

/// Base per-column bytes of an `audit` state excluding the counter map and
/// optional HLL++ sketch (~200 t-digest centroids + 256 buffer + moments/lag).
pub const AUDIT_COL_BASE_BYTES: u64 = 5_504;

/// Bytes per column pair when `pairs` is enabled.
pub const AUDIT_PAIR_BYTES: u64 = 72;

/// The NaN the plumbing writes for a null, so `audit` can count a null
/// apart from a NaN the data holds. A quiet NaN with a payload no arithmetic
/// produces (the bytes spell "NUL"); every other consumer reads it as the
/// NaN it is.
pub const NULL: f64 = f64::from_bits(0x7FF8_0000_004E_554C);

/// Is `v` the null [`NULL`] stands for?
#[inline]
pub fn is_null(v: f64) -> bool {
    v.to_bits() == NULL.to_bits()
}

/// The t-digest's compression: a centroid holds at most `2n / COMPRESSION`
/// rows, so a rank is resolved to about 1% of the stream.
pub const COMPRESSION: f64 = 200.0;

/// Values the t-digest holds before it compresses them into its centroids.
const DIGEST_BUFFER: usize = 256;

/// Halvings enough to close any bracket `[0, b]` of doubles to two
/// neighbours: the largest double is under `2^2098` times the smallest
/// positive one. With 200, a bracket wider than about `2^200` times the MAD
/// stopped short of it: one value at `1e70` beside a spread of 1 read a MAD
/// of `6e9` (task 234).
const BISECTIONS: usize = 2100;

/// The default `distinct_cap`: the counters per column, which bound the
/// error of the most repeated value's count by `n / 257`.
pub const DISTINCT_CAP: usize = 256;

/// The largest `distinct_cap`: `2^16` counters, 1 MiB a column.
pub const MAX_DISTINCT_CAP: usize = 1 << 16;

/// `1 / Φ⁻¹(3/4)`: the MAD of a normal sample over its standard deviation.
const MAD_SCALE: f64 = 1.482_602_218_505_602;

/// A change within this many `ε` of the largest magnitude a column has
/// held of its smallest change counts at it: the rounding of two pairs of
/// values on a grid, `2ε` of each value's magnitude, four values.
pub const STEP_ROUNDING: f64 = 8.0;

/// Configuration for `audit`'s optional HyperLogLog++ distinct-count sketch,
/// optional sliding window, and per-group state byte cap.
///
/// Carried as a single optional field on [`AuditCfg`] (omitted when `None`)
/// so audits without HLL++ or `max_state_bytes` keep the bytes they always
/// had.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditDistinctCfg {
    /// HyperLogLog++ precision `p` in `8..=16` (`2^p` registers per column).
    /// `None` when only `max_state_bytes` was set.
    #[serde(default)]
    pub precision: Option<u8>,
    /// Count distinct values over the last this many positive-weight rows.
    /// Requires `precision`; mutually exclusive with `window_clock`.
    #[serde(default)]
    pub window_rows: Option<usize>,
    /// Count distinct values over the last this many clock units.
    /// Requires `precision`; mutually exclusive with `window_rows`.
    #[serde(default, with = "crate::humanfloat::opt_f64_or_tag")]
    pub window_clock: Option<f64>,
    /// Which edge of `window_clock` holds a row exactly one window old:
    /// `Right` (default) or `Both`.
    #[serde(default)]
    pub closed: WindowClosed,
    /// Per-group byte cap for the audit's state (default 256 KB, at most the run's max_total_bytes).
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditCfg {
    pub n_columns: usize,
    /// Keep each pair of columns' moments and equal rows, `O(k²)`.
    pub pairs: bool,
    /// Counters per column: the distinct count is exact up to this many
    /// values, and the most repeated value's count within `n / (cap + 1)`
    /// past it. At least 1 and at most [`MAX_DISTINCT_CAP`].
    pub distinct_cap: usize,
    /// The stream's `gap_cap`: a step past it is a gap, as the clock caps
    /// only a step past it. `None` counts none.
    pub gap_cap: Option<f64>,
    /// Whether the stream has a clock column; without one every step is 1
    /// and nothing is said about the clock.
    pub has_clock: bool,
    /// Optional HyperLogLog++ sketch, sliding window, and state cap. Absent
    /// and skipped when neither HLL++ nor `max_state_bytes` is configured.
    /// Boxed so non-HLL `AuditCfg` keeps its compact pre-HLL size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distinct: Option<Box<AuditDistinctCfg>>,
}

impl AuditCfg {
    /// Configured HLL++ precision `p` (`8..=16`), or `None` when HLL++ is off.
    #[inline]
    pub fn distinct_precision(&self) -> Option<u8> {
        self.distinct.as_ref().and_then(|d| d.precision)
    }

    /// Configured sliding-HLL row window, if any.
    #[inline]
    pub fn distinct_window_rows(&self) -> Option<usize> {
        self.distinct.as_ref().and_then(|d| d.window_rows)
    }

    /// Configured sliding-HLL clock window span, if any.
    #[inline]
    pub fn distinct_window_clock(&self) -> Option<f64> {
        self.distinct.as_ref().and_then(|d| d.window_clock)
    }

    /// Configured clock-window boundary convention (`Right` default).
    #[inline]
    pub fn distinct_closed(&self) -> WindowClosed {
        self.distinct
            .as_ref()
            .map_or(WindowClosed::Right, |d| d.closed)
    }

    /// Effective per-group byte cap (default 256 KB).
    #[inline]
    pub fn cap(&self) -> u64 {
        self.distinct
            .as_ref()
            .and_then(|d| d.max_state_bytes)
            .unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Whether state bytes are enforced against `max_state_bytes` (whenever
    /// HLL++ is enabled or `max_state_bytes` is explicitly provided).
    #[inline]
    pub fn enforces_state_cap(&self) -> bool {
        self.distinct
            .as_ref()
            .is_some_and(|d| d.precision.is_some() || d.max_state_bytes.is_some())
    }

    /// Fixed/bounded bytes of `audit`'s non-HLL state (counters, t-digest,
    /// moments, and pairs).
    /// Checked fixed bytes of the base audit state, returning `None` on
    /// 64-bit integer overflow so a saturated count never passes `u64::MAX`.
    pub fn checked_base_audit_bytes(&self) -> Option<u64> {
        let k = self.n_columns as u64;
        let per_col = (self.distinct_cap as u64)
            .checked_mul(16)?
            .checked_add(AUDIT_COL_BASE_BYTES)?;
        let pairs = if self.pairs {
            (k.checked_mul(k.saturating_sub(1))? / 2).checked_mul(AUDIT_PAIR_BYTES)?
        } else {
            0
        };
        k.checked_mul(per_col)?.checked_add(pairs)
    }

    pub fn base_audit_bytes(&self) -> u64 {
        self.checked_base_audit_bytes().unwrap_or(u64::MAX)
    }

    /// Checked fixed bytes of the HLL++ register structures across all columns.
    pub fn checked_hll_fixed_bytes(&self) -> Option<u64> {
        let Some(p) = self.distinct_precision() else {
            return Some(0);
        };
        if !(MIN_DISTINCT_PRECISION..=MAX_DISTINCT_PRECISION).contains(&p) {
            return Some(0);
        }
        let k = self.n_columns as u64;
        let per_col = if self.distinct_window_rows().is_some() {
            (8u64 << p) + HLL_HEAP_SLACK * HLL_ROW_HEAP_ENTRY_BYTES
        } else if self.distinct_window_clock().is_some() {
            (8u64 << p) + HLL_HEAP_SLACK * HLL_CLOCK_HEAP_ENTRY_BYTES
        } else {
            1u64 << p
        };
        k.checked_mul(per_col)
    }

    /// Fixed bytes of the HLL++ register structures across all columns
    /// (excluding live Pareto entries of a sliding window).
    pub fn hll_fixed_bytes(&self) -> u64 {
        self.checked_hll_fixed_bytes().unwrap_or(u64::MAX)
    }

    /// Checked total fixed state bytes of this `audit` configuration.
    pub fn checked_fixed_state_bytes(&self) -> Option<u64> {
        self.checked_base_audit_bytes()?
            .checked_add(self.checked_hll_fixed_bytes()?)
    }

    /// Total fixed state bytes of this `audit` configuration.
    pub fn fixed_state_bytes(&self) -> u64 {
        self.checked_fixed_state_bytes().unwrap_or(u64::MAX)
    }

    /// Checked [`Self::capped_fixed_bytes`], returning `None` on overflow.
    pub fn checked_capped_fixed_bytes(&self) -> Option<u64> {
        if self
            .distinct
            .as_ref()
            .is_some_and(|d| d.max_state_bytes.is_some())
        {
            self.checked_fixed_state_bytes()
        } else {
            self.checked_hll_fixed_bytes()
        }
    }

    /// The fixed bytes `max_state_bytes` is held against: the whole state's
    /// when `max_state_bytes` is set, else the sketch's alone, the part the
    /// sketch adds (its registers, and as rows go in its window's entries).
    /// An audit without the sketch is sized by its settings, so the default
    /// cap holds only what the sketch adds, and setting
    /// `distinct_precision` refuses no audit that ran without it.
    pub fn capped_fixed_bytes(&self) -> u64 {
        if self
            .distinct
            .as_ref()
            .is_some_and(|d| d.max_state_bytes.is_some())
        {
            self.fixed_state_bytes()
        } else {
            self.hll_fixed_bytes()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if self.n_columns == 0 {
            no.refuse(
                "audit: columns must name at least one column, but it is empty. List the \
                 columns to audit in columns.",
            );
        }
        // Where `max_state_bytes` is written the whole state, `distinct_cap`'s
        // 16 bytes a value included, is held to it (`capped_fixed_bytes`),
        // so the cap is the count's bound and raising it raises the count;
        // where none is written the count is held to its own most, as
        // rheon 2.0.0 held it (PLAN 700).
        let cap_written = self
            .distinct
            .as_ref()
            .is_some_and(|d| d.max_state_bytes.is_some());
        if self.distinct_cap == 0 || (!cap_written && self.distinct_cap > MAX_DISTINCT_CAP) {
            no.refuse(format!(
                "audit: distinct_cap must be from 1 to {MAX_DISTINCT_CAP}, or above it under a \
                 max_state_bytes that holds it, but it is {}. Set distinct_cap to how many \
                 distinct values to count exactly in each column, such as the default \
                 {DISTINCT_CAP}, or write max_state_bytes to hold more.",
                self.distinct_cap
            ));
        }
        if let Some(c) = self.gap_cap
            && !(c.is_finite() && c > 0.0)
        {
            no.refuse(format!(
                "audit: gap_cap must be finite and above 0, but it is {c}. Set gap_cap to the \
                 shortest clock step to count as a gap, in clock units."
            ));
        }
        if let Some(d) = &self.distinct {
            let mut precision_ok = true;
            if let Some(p) = d.precision
                && !(MIN_DISTINCT_PRECISION..=MAX_DISTINCT_PRECISION).contains(&p)
            {
                precision_ok = false;
                no.refuse(format!(
                    "audit: distinct_precision must be from {MIN_DISTINCT_PRECISION} to \
                     {MAX_DISTINCT_PRECISION}, but it is {p}. Set distinct_precision to an \
                     integer from {MIN_DISTINCT_PRECISION} to {MAX_DISTINCT_PRECISION} (such as \
                     12), or leave it out."
                ));
            }
            if let Some(n) = d.window_rows {
                if d.precision.is_none() {
                    no.refuse(
                        "audit: distinct_window_rows applies only when distinct_precision is set, \
                         since it windows the HyperLogLog++ distinct-count sketch alone. Set \
                         distinct_precision, or leave distinct_window_rows out.",
                    );
                }
                if n == 0 {
                    no.refuse(
                        "audit: distinct_window_rows must be at least 1, but it is 0. Set \
                         distinct_window_rows to how many recent rows to count distinct values \
                         over, or leave it out.",
                    );
                }
            }
            if let Some(w) = d.window_clock {
                if d.precision.is_none() {
                    no.refuse(
                        "audit: distinct_window_size applies only when distinct_precision is set, \
                         since it windows the HyperLogLog++ distinct-count sketch alone. Set \
                         distinct_precision, or leave distinct_window_size out.",
                    );
                }
                if !(w.is_finite() && w > 0.0) {
                    no.refuse(format!(
                        "audit: distinct_window_size must be finite and above 0, but it is {w}. \
                         Set distinct_window_size to the clock span to count distinct values \
                         over, or leave it out."
                    ));
                }
            }
            if d.window_rows.is_some() && d.window_clock.is_some() {
                no.refuse(
                    "audit: distinct_window_rows and distinct_window_size are two windows, and \
                     the distinct-count sketch holds one. Leave one of them out.",
                );
            }
            if d.closed != WindowClosed::Right && d.window_clock.is_none() {
                no.refuse(
                    "audit: closed = \"both\" says which edge of distinct_window_size keeps the \
                     row exactly one window old, but distinct_window_size is not set. Set \
                     distinct_window_size, or leave closed out.",
                );
            }
            let cap_ok = check_max_state_bytes("audit", d.max_state_bytes).is_ok();
            no.take(check_max_state_bytes("audit", d.max_state_bytes));
            if precision_ok && cap_ok && self.enforces_state_cap() {
                let cap = self.cap();
                let Some(bytes) = self.checked_capped_fixed_bytes() else {
                    no.refuse(format!(
                        "audit: state size overflows a 64-bit byte count ({} columns, \
                         distinct_cap = {}). Lower distinct_cap or audit fewer columns.",
                        self.n_columns, self.distinct_cap
                    ));
                    return no.finish();
                };
                if bytes > cap {
                    let cap_label = if d.max_state_bytes.is_some() {
                        crate::cap_words::cap_of(cap)
                    } else {
                        format!(
                            "the default {cap_w1}",
                            cap_w1 = crate::cap_words::cap_of(cap)
                        )
                    };
                    if let Some(p) = d.precision {
                        // At the lowest precision there is none lower to name.
                        if p > MIN_DISTINCT_PRECISION {
                            no.refuse(format!(
                                "audit: state takes {bytes} bytes ({} columns, distinct_cap = \
                                 {}), past {cap_label}. Lower distinct_precision or \
                                 distinct_cap, or raise max_state_bytes.",
                                self.n_columns, self.distinct_cap
                            ));
                        } else {
                            no.refuse(format!(
                                "audit: state takes {bytes} bytes ({} columns, distinct_cap = \
                                 {}), past {cap_label}. Lower distinct_cap, audit fewer \
                                 columns, or raise max_state_bytes.",
                                self.n_columns, self.distinct_cap
                            ));
                        }
                    } else {
                        no.refuse(format!(
                            "audit: state takes {bytes} bytes ({} columns, distinct_cap = {}), \
                             past {cap_label}. Lower distinct_cap, audit fewer columns, or raise \
                             max_state_bytes.",
                            self.n_columns, self.distinct_cap
                        ));
                    }
                }
            }
        }
        no.finish()
    }
}

/// One-pass moments to the fourth, the mean a compensated pair, kept over a
/// power of two, `scale`.
///
/// The fourth power of a deviation of `1e100`, a value the input bound
/// allows, is `1e400`, past a double. So the moments are of `x / scale`:
/// `scale` is 1 until a value past `2^65` arrives, and `2^(e − 64)` from
/// then on, `e` the largest exponent seen, which keeps every value under
/// `2^65` and its fourth power finite. Dividing by a power of two is exact,
/// so every number is what the unscaled arithmetic gives wherever that
/// arithmetic stays finite, and a rescale when `scale` grows is exact too;
/// only a value below `2^-1022` times `scale` loses digits to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Moments {
    pub n: u64,
    pub mean: f64,
    pub mean_lo: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
    pub scale: f64,
}

impl Default for Moments {
    fn default() -> Self {
        Self {
            n: 0,
            mean: 0.0,
            mean_lo: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            scale: 1.0,
        }
    }
}

/// `2^k`, for `k` in a double's normal range.
fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The scale a value needs: 1 below `2^65`, else `2^(e − 64)`, `e` its
/// exponent.
fn scale_for(x: f64) -> f64 {
    let e = ((x.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    if e > 64 { pow2(e - 64) } else { 1.0 }
}

impl Moments {
    /// Keep the moments over `to`, a power of two, where it is larger than
    /// `scale`.
    fn rescale(&mut self, to: f64) {
        if to <= self.scale {
            return;
        }
        let k = self.scale / to;
        self.mean *= k;
        self.mean_lo *= k;
        self.m2 *= k * k;
        self.m3 *= k * k * k;
        self.m4 *= k * k * k * k;
        self.scale = to;
    }

    pub fn add(&mut self, x: f64) {
        self.rescale(scale_for(x));
        let x = x / self.scale;
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let d = comp::dev(x, self.mean, self.mean_lo);
        let e = d / n;
        let e2 = e * e;
        let t = d * e * n1;
        comp::add(&mut self.mean, &mut self.mean_lo, e);
        self.m4 += t * e2 * (n * n - 3.0 * n + 3.0) + 6.0 * e2 * self.m2 - 4.0 * e * self.m3;
        self.m3 += t * e * (n - 2.0) - 3.0 * e * self.m2;
        self.m2 += t;
    }

    /// Pébay's (2008) pairwise combination, eq. 3.1.
    pub fn merge(&mut self, o: &Moments) {
        if o.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = o.clone();
            return;
        }
        let mut o = o.clone();
        let to = self.scale.max(o.scale);
        self.rescale(to);
        o.rescale(to);
        let (na, nb) = (self.n as f64, o.n as f64);
        let n = na + nb;
        let d = (o.mean - self.mean) + (o.mean_lo - self.mean_lo);
        let (d2, d3, d4) = (d * d, d * d * d, d * d * d * d);
        let m4 = self.m4
            + o.m4
            + d4 * na * nb * (na * na - na * nb + nb * nb) / (n * n * n)
            + 6.0 * d2 * (na * na * o.m2 + nb * nb * self.m2) / (n * n)
            + 4.0 * d * (na * o.m3 - nb * self.m3) / n;
        let m3 = self.m3
            + o.m3
            + d3 * na * nb * (na - nb) / (n * n)
            + 3.0 * d * (na * o.m2 - nb * self.m2) / n;
        let m2 = self.m2 + o.m2 + d2 * na * nb / n;
        comp::add(&mut self.mean, &mut self.mean_lo, d * nb / n);
        self.n += o.n;
        (self.m2, self.m3, self.m4) = (m2, m3, m4);
    }

    fn mean(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            (self.mean + self.mean_lo) * self.scale
        }
    }

    /// The sample standard deviation, `ddof = 1`.
    fn std(&self) -> f64 {
        if self.n < 2 {
            f64::NAN
        } else {
            (self.m2.max(0.0) / (self.n as f64 - 1.0)).sqrt() * self.scale
        }
    }

    /// The population standard deviation, `ddof = 0`.
    fn pop_std(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            (self.m2.max(0.0) / self.n as f64).sqrt() * self.scale
        }
    }

    fn skew(&self) -> f64 {
        if self.n < 2 || self.m2 <= 0.0 {
            f64::NAN
        } else {
            (self.n as f64).sqrt() * self.m3 / (self.m2 * self.m2.sqrt())
        }
    }

    fn kurtosis(&self) -> f64 {
        if self.n < 2 || self.m2 <= 0.0 {
            f64::NAN
        } else {
            self.n as f64 * self.m4 / (self.m2 * self.m2) - 3.0
        }
    }

    fn finite(&self) -> bool {
        let power_of_two = self.scale.to_bits() & ((1u64 << 52) - 1) == 0;
        [self.mean, self.mean_lo, self.m2, self.m3, self.m4]
            .iter()
            .all(|v| v.is_finite())
            && self.scale.is_finite()
            && self.scale >= 1.0
            && power_of_two
    }
}

/// One-pass co-moments of two series, the means compensated pairs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoMoments {
    pub n: u64,
    pub ma: f64,
    pub ma_lo: f64,
    pub mb: f64,
    pub mb_lo: f64,
    pub saa: f64,
    pub sbb: f64,
    pub sab: f64,
}

impl CoMoments {
    pub fn add(&mut self, a: f64, b: f64) {
        self.n += 1;
        let n = self.n as f64;
        let da = comp::dev(a, self.ma, self.ma_lo);
        let db = comp::dev(b, self.mb, self.mb_lo);
        comp::add(&mut self.ma, &mut self.ma_lo, da / n);
        comp::add(&mut self.mb, &mut self.mb_lo, db / n);
        let ea = comp::dev(a, self.ma, self.ma_lo);
        let eb = comp::dev(b, self.mb, self.mb_lo);
        self.saa += da * ea;
        self.sbb += db * eb;
        self.sab += da * eb;
    }

    /// Chan, Golub & LeVeque's pairwise combination.
    pub fn merge(&mut self, o: &CoMoments) {
        if o.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = o.clone();
            return;
        }
        let (na, nb) = (self.n as f64, o.n as f64);
        let n = na + nb;
        let da = (o.ma - self.ma) + (o.ma_lo - self.ma_lo);
        let db = (o.mb - self.mb) + (o.mb_lo - self.mb_lo);
        self.saa += o.saa + da * da * na * nb / n;
        self.sbb += o.sbb + db * db * na * nb / n;
        self.sab += o.sab + da * db * na * nb / n;
        comp::add(&mut self.ma, &mut self.ma_lo, da * nb / n);
        comp::add(&mut self.mb, &mut self.mb_lo, db * nb / n);
        self.n += o.n;
    }

    pub fn corr(&self) -> f64 {
        if self.n < 2 || self.saa <= 0.0 || self.sbb <= 0.0 {
            return f64::NAN;
        }
        (self.sab / (self.saa.sqrt() * self.sbb.sqrt())).clamp(-1.0, 1.0)
    }

    /// The Dickey-Fuller `τ` of `b` on `a` with a constant: `(ρ̂ − 1) /
    /// se(ρ̂)`. Where the fit is exact `se(ρ̂)` is 0 and `τ` infinite:
    /// `+inf` at `ρ̂ ≥ 1` (a counter, a clock in epoch seconds, where `ρ̂ −
    /// 1` is 0 too and the quotient would be NaN), `−inf` below.
    fn unit_root_t(&self) -> f64 {
        if self.n < 3 || self.saa <= 0.0 {
            return f64::NAN;
        }
        let rho = self.sab / self.saa;
        let ss = (self.sbb - self.sab * rho).max(0.0);
        let den = (self.n as f64 - 2.0) * self.saa;
        // Where the denominator or the ratio leaves the normal doubles (a
        // lagged spread near the smallest of them beside a large one,
        // `[0, 1e-155, 0, 1]`), the ratio is taken in its square roots: in
        // one step `se` read infinite and the statistic `-0.0`.
        let q = ss / den;
        let se = if den.is_normal() && (q == 0.0 || q.is_normal()) {
            q.sqrt()
        } else {
            (ss / (self.n as f64 - 2.0)).sqrt() / self.saa.sqrt()
        };
        if se == 0.0 {
            return if rho >= 1.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        (rho - 1.0) / se
    }

    fn finite(&self) -> bool {
        [
            self.ma, self.ma_lo, self.mb, self.mb_lo, self.saa, self.sbb, self.sab,
        ]
        .iter()
        .all(|v| v.is_finite())
    }
}

/// Exact counts of up to `cap` distinct values, a Misra-Gries summary past
/// them. Keys are a value's bits, `-0` read as `0`.
///
/// A hash map under a fixed hash, so a value costs `O(1)` held or not: a
/// sorted `Vec` took one `insert` a row on a continuous column, a shift of
/// half the table, 75 / 214 / 3,183 ns a row at caps of 256 / 4,096 /
/// 65,536, a `BTreeMap` 98 / 111 / 131, this map 59 / 52 / 58 (review
/// 2026-10-23, F-2; `Audit::step` alone, one continuous column). The
/// file keeps the `Vec`'s form, the `(key, count)` pairs ascending by key, so
/// a state's bytes are what they were (`CountsFile`),
/// and whatever is summed over the counters is summed in that order. A file
/// whose pairs are out of order or repeat a key loads with `unordered` set,
/// and `has_shape` refuses it, as it did the `Vec`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "CountsFile")]
pub struct Counts {
    #[serde(serialize_with = "pairs")]
    pub counts: HashMap<u64, u64, BuildHasherDefault<KeyHasher>>,
    /// The decrements so far: no count is more than this below its true
    /// one, and a value not held has a true count of at most this.
    pub decrements: u64,
    /// More than `cap` distinct values were seen: the counts are a summary.
    pub over: bool,
    /// The file's pairs were not strictly ascending by key: not state, and
    /// never set by a stream.
    #[serde(skip_serializing)]
    pub unordered: bool,
}

/// The counters' hash of a key, a value's bits: SplitMix64's finalizer, so
/// values that share their low bits (small integers, whose mantissas end in
/// zeros) spread over the table. Fixed, so a run's cost does not depend on a
/// random seed; nothing observable depends on the table's order.
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    #[inline]
    fn write_u64(&mut self, k: u64) {
        self.0 = splitmix64(k);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// `Counts` as the file holds it, the counters a sorted `Vec<(u64, u64)>`:
/// what a state is read through.
#[derive(Deserialize)]
struct CountsFile {
    counts: Vec<(u64, u64)>,
    decrements: u64,
    over: bool,
}

impl From<CountsFile> for Counts {
    /// A repeated key keeps its first count; the file is flagged either way.
    fn from(f: CountsFile) -> Self {
        let unordered = f.counts.windows(2).any(|w| w[0].0 >= w[1].0);
        let mut counts = HashMap::with_capacity_and_hasher(f.counts.len(), Default::default());
        for (k, c) in f.counts {
            counts.entry(k).or_insert(c);
        }
        Counts {
            counts,
            decrements: f.decrements,
            over: f.over,
            unordered,
        }
    }
}

/// `Counts::counts` written as the ascending `(key, count)` pairs the
/// `Vec` was.
fn pairs<S: serde::Serializer>(
    m: &HashMap<u64, u64, BuildHasherDefault<KeyHasher>>,
    s: S,
) -> Result<S::Ok, S::Error> {
    let mut v: Vec<(u64, u64)> = m.iter().map(|(&k, &c)| (k, c)).collect();
    v.sort_unstable_by_key(|e| e.0);
    s.collect_seq(v)
}

#[inline]
fn key(v: f64) -> u64 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// The counters' cap from which a table a decrement pass emptied is replaced
/// by a new one rather than kept.
const FRESH_TABLE_CAP: usize = 32;

impl Counts {
    fn add(&mut self, v: f64, cap: usize) {
        let k = key(v);
        let len = self.counts.len();
        match self.counts.entry(k) {
            Entry::Occupied(mut e) => *e.get_mut() += 1,
            Entry::Vacant(e) if len < cap => {
                e.insert(1);
            }
            Entry::Vacant(_) => {
                self.over = true;
                self.decrements += 1;
                self.counts.retain(|_, c| {
                    *c -= 1;
                    *c > 0
                });
                // On a continuous column every counter is 1, and every
                // pass erases every entry. The table that leaves is slower
                // to fill again than a new one of the same size (a pass
                // over its slots in `reserve` and `erase`, measured at 860
                // against 600 ns a row over 20 such columns at the default
                // cap), and `clear` returns at once on a table with no
                // entries. A table of a few slots is cheaper to keep than
                // to allocate. Entries and bits are the same; only the
                // slots' order, which nothing reads, can differ.
                if self.counts.is_empty() && cap >= FRESH_TABLE_CAP {
                    self.counts =
                        HashMap::with_capacity_and_hasher(cap, BuildHasherDefault::default());
                }
            }
        }
    }

    /// Agarwal et al.'s (2012) merge: add the counters, then take the
    /// `(cap + 1)`-th largest count from every counter.
    fn merge(&mut self, o: &Counts, cap: usize) {
        for (&k, &c) in &o.counts {
            *self.counts.entry(k).or_insert(0) += c;
        }
        self.decrements += o.decrements;
        self.over |= o.over;
        self.unordered |= o.unordered;
        if self.counts.len() > cap {
            let mut c: Vec<u64> = self.counts.values().copied().collect();
            c.sort_unstable_by(|a, b| b.cmp(a));
            let cut = c[cap];
            // A counter below the cut goes with those at it: none is less
            // than nothing.
            self.counts
                .values_mut()
                .for_each(|e| *e = e.saturating_sub(cut));
            self.counts.retain(|_, e| *e > 0);
            self.decrements += cut;
            self.over = true;
        }
    }

    /// The counters ascending by key: the order the file holds them in, and
    /// the one a sum over them is taken in.
    fn sorted(&self) -> Vec<(u64, u64)> {
        let mut v: Vec<(u64, u64)> = self.counts.iter().map(|(&k, &c)| (k, c)).collect();
        v.sort_unstable_by_key(|e| e.0);
        v
    }

    /// The most repeated value and its count, and the next count: ties go
    /// to the smaller value. `None` before a value.
    fn top(&self) -> Option<(f64, u64, u64)> {
        let mut best: Option<(f64, u64)> = None;
        let mut second = 0;
        for (k, c) in self.sorted() {
            let v = f64::from_bits(k);
            match best {
                Some((bv, bc)) if c > bc || (c == bc && v < bv) => {
                    second = bc;
                    best = Some((v, c));
                }
                Some(_) => second = second.max(c),
                None => best = Some((v, c)),
            }
        }
        best.map(|(v, c)| (v, c, second))
    }

    /// `Σ (c / n)²` over the counters: the share of rows equal to the row
    /// before that independent rows of these frequencies would give. Exact
    /// while the counts are; past the cap a lower bound, each count being
    /// at most the decrements short.
    fn equal_by_chance(&self, n: u64) -> f64 {
        if n == 0 {
            return f64::NAN;
        }
        let n = n as f64;
        self.sorted()
            .iter()
            .map(|&(_, c)| {
                let p = c as f64 / n;
                p * p
            })
            .sum()
    }

    /// The exact values and counts, ascending by value; `None` past the cap.
    fn exact(&self) -> Option<Vec<(f64, u64)>> {
        if self.over {
            return None;
        }
        let mut v: Vec<(f64, u64)> = self
            .counts
            .iter()
            .map(|(&k, &c)| (f64::from_bits(k), c))
            .collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(v)
    }

    fn has_shape(&self, cap: usize) -> bool {
        self.counts.len() <= cap
            && !self.unordered
            && self.counts.iter().all(|(&k, &c)| {
                let v = f64::from_bits(k);
                c > 0 && v.abs() <= INPUT_BOUND && k != (-0.0f64).to_bits()
            })
    }
}

/// A merging t-digest of uniform rank resolution (Dunning & Ertl 2019, the
/// `k_0` scale): centroids `(mean, weight)` ascending, and the values not
/// yet folded into them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Digest {
    pub centroids: Vec<(f64, f64)>,
    pub buffer: Vec<f64>,
}

impl Digest {
    fn add(&mut self, v: f64) {
        self.buffer.push(v);
        if self.buffer.len() >= DIGEST_BUFFER {
            self.compress();
        }
    }

    /// Fold the buffer into the centroids: sort the buffered values, merge
    /// them into the sorted centroids, then merge neighbours while a
    /// centroid stays within `2n / COMPRESSION` rows.
    fn compress(&mut self) {
        let centroids = std::mem::take(&mut self.centroids);
        self.centroids = Self::fold(centroids, &mut self.buffer);
        self.buffer.clear();
    }

    /// Merge `fresh` (one row each, weight 1) into `centroids`, both ending
    /// up in the order a stable sort of `centroids` followed by `fresh`
    /// gives: only `fresh` is sorted, and a tie keeps the centroid first, as
    /// the stable sort did. Two values that tie under `total_cmp` are the
    /// same bits and both weigh 1, so the sort of `fresh` cannot show whether
    /// it was stable. The merge picks its side with a select, not a branch:
    /// which side is next is as unpredictable as the data.
    fn fold(mut centroids: Vec<(f64, f64)>, fresh: &mut [f64]) -> Vec<(f64, f64)> {
        if !centroids
            .windows(2)
            .all(|w| w[0].0.total_cmp(&w[1].0).is_le())
        {
            centroids.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        fresh.sort_unstable_by(f64::total_cmp);
        let mut all: Vec<(f64, f64)> = Vec::with_capacity(centroids.len() + fresh.len());
        let (mut i, mut j) = (0, 0);
        while i < centroids.len() && j < fresh.len() {
            let c = centroids[i];
            let f = fresh[j];
            let take_centroid = c.0.total_cmp(&f).is_le();
            all.push(if take_centroid { c } else { (f, 1.0) });
            i += usize::from(take_centroid);
            j += usize::from(!take_centroid);
        }
        all.extend_from_slice(&centroids[i..]);
        all.extend(fresh[j..].iter().map(|&v| (v, 1.0)));
        let total: f64 = all.iter().map(|c| c.1).sum();
        let cap = (2.0 * total / COMPRESSION).max(1.0);
        Self::join_neighbours(&all, cap)
    }

    /// Fold each centroid of `all` into the one before it while the one
    /// before stays within `cap` rows: `m ← m + (m' − m) · w' / (w + w')`.
    /// The centroid being grown is held in two locals, written to `out`
    /// when the next one starts, where it was `out`'s last entry, loaded and
    /// stored on every centroid: that round trip through memory was the
    /// chain the loop waited on (each centroid's mean needs the last one's
    /// stored). The same operations on the same numbers in the same order.
    fn join_neighbours(all: &[(f64, f64)], cap: f64) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = Vec::with_capacity(all.len());
        let Some((&(mut mean, mut weight), rest)) = all.split_first() else {
            return out;
        };
        for &(m, w) in rest {
            if weight + w <= cap {
                let s = weight + w;
                mean += (m - mean) * (w / s);
                weight = s;
            } else {
                out.push((mean, weight));
                (mean, weight) = (m, w);
            }
        }
        out.push((mean, weight));
        out
    }

    fn merge(&mut self, o: &Digest) {
        let mut centroids = self.centroids.clone();
        centroids.extend(o.centroids.iter().copied());
        let mut fresh: Vec<f64> = self.buffer.iter().chain(&o.buffer).copied().collect();
        self.buffer.clear();
        self.centroids = Self::fold(centroids, &mut fresh);
    }

    /// The centroids with the buffer folded in, the state untouched.
    fn settled(&self) -> Vec<(f64, f64)> {
        Self::fold(self.centroids.clone(), &mut self.buffer.clone())
    }

    fn has_shape(&self) -> bool {
        // Two neighbouring centroids of a fold weigh more than its cap of
        // `2n / COMPRESSION` rows together, so a fold holds at most
        // `COMPRESSION + 1` of them.
        self.buffer.len() < DIGEST_BUFFER
            && self.centroids.len() <= COMPRESSION as usize + 1
            && self.centroids.windows(2).all(|w| w[0].0 <= w[1].0)
            && self
                .centroids
                .iter()
                .all(|c| c.0.abs() <= INPUT_BOUND && c.1 >= 1.0 && c.1.is_finite())
            && self.buffer.iter().all(|v| v.abs() <= INPUT_BOUND)
    }
}

/// The distribution a column's median and MAD are read from: the exact
/// values, or the digest's centroids, each a point `(value, rank)` at the
/// middle of its weight, with the extremes at ranks 0 and `n`.
struct Cdf {
    points: Vec<(f64, f64)>,
    n: f64,
}

impl Cdf {
    fn of(centroids: &[(f64, f64)], lo: f64, hi: f64) -> Self {
        let n: f64 = centroids.iter().map(|c| c.1).sum();
        let mut points = vec![(lo, 0.0)];
        let mut below = 0.0;
        for &(m, w) in centroids {
            points.push((m, below + w / 2.0));
            below += w;
        }
        points.push((hi, n));
        Self { points, n }
    }

    /// The rank at or below `x`, interpolated linearly between points.
    fn rank(&self, x: f64) -> f64 {
        let p = &self.points;
        if x < p[0].0 {
            return 0.0;
        }
        // The last point at or below `x`.
        let i = p.partition_point(|q| q.0 <= x) - 1;
        if i + 1 == p.len() {
            return self.n;
        }
        let (a, b) = (p[i], p[i + 1]);
        if b.0 > a.0 {
            a.1 + (b.1 - a.1) * ((x - a.0) / (b.0 - a.0))
        } else {
            a.1
        }
    }

    /// The value at rank `q·n`, the inverse of [`Cdf::rank`].
    fn quantile(&self, q: f64) -> f64 {
        let r = q * self.n;
        let p = &self.points;
        let i = p.partition_point(|pt| pt.1 < r).clamp(1, p.len() - 1);
        let (a, b) = (p[i - 1], p[i]);
        if b.1 > a.1 {
            a.0 + (b.0 - a.0) * ((r - a.1) / (b.1 - a.1))
        } else {
            b.0
        }
    }

    /// The median absolute deviation about `m`: the smallest `d` with half
    /// the rows inside `[m − d, m + d]`, by bisection down to two
    /// neighbouring doubles ([`BISECTIONS`]).
    fn mad(&self, m: f64) -> f64 {
        let (lo, hi) = (self.points[0].0, self.points[self.points.len() - 1].0);
        let mut b = (hi - m).max(m - lo);
        let mut a = 0.0;
        if self.rank(m) - self.rank_below(m) >= self.n / 2.0 {
            return 0.0;
        }
        for _ in 0..BISECTIONS {
            let d = a + (b - a) / 2.0;
            if d <= a || d >= b {
                break;
            }
            if self.rank(m + d) - self.rank_below(m - d) >= self.n / 2.0 {
                b = d;
            } else {
                a = d;
            }
        }
        b
    }

    /// The rank strictly below `x`: [`Cdf::rank`] approached from the left.
    fn rank_below(&self, x: f64) -> f64 {
        let p = &self.points;
        let i = p.partition_point(|q| q.0 < x);
        if i == 0 {
            return 0.0;
        }
        if i == p.len() {
            return self.n;
        }
        let (a, b) = (p[i - 1], p[i]);
        if b.0 > a.0 {
            a.1 + (b.1 - a.1) * ((x - a.0) / (b.0 - a.0))
        } else {
            a.1
        }
    }
}

/// The median of values with counts, ascending by value, numpy's: the mean
/// of the two middle values for an even count.
fn weighted_median(v: &[(f64, u64)]) -> f64 {
    let n: u64 = v.iter().map(|e| e.1).sum();
    if n == 0 {
        return f64::NAN;
    }
    // The values at 0-based ranks (n − 1) / 2 and n / 2.
    let at = |r: u64| {
        let mut below = 0;
        for &(x, c) in v {
            below += c;
            if r < below {
                return x;
            }
        }
        v[v.len() - 1].0
    };
    let (a, b) = (at((n - 1) / 2), at(n / 2));
    a + (b - a) / 2.0
}

/// One column's counts and measurements.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ColumnAudit {
    pub null: u64,
    pub nan: u64,
    pub pos_inf: u64,
    pub neg_inf: u64,
    pub beyond: u64,
    pub moments: Moments,
    pub min: f64,
    pub max: f64,
    pub counts: Counts,
    pub digest: Digest,
    /// The previous row's value, when it was usable and the run goes on.
    pub prev: Option<f64>,
    pub run: u64,
    pub longest_run: u64,
    pub equal_prev: u64,
    pub adjacent: u64,
    pub lag: CoMoments,
    /// The smallest nonzero change between consecutive usable rows; 0
    /// before one.
    #[serde(default)]
    pub min_change: f64,
    /// The changes at `min_change`, to the rounding of a grid's values.
    #[serde(default)]
    pub min_change_count: u64,
}

impl ColumnAudit {
    /// The rounding two changes of one grid step can differ by, at the
    /// largest magnitude the column has held.
    fn step_rounding(&self) -> f64 {
        STEP_ROUNDING * f64::EPSILON * self.min.abs().max(self.max.abs())
    }

    /// Count a nonzero change `d` at the smallest one, or start the count
    /// over at it when it is smaller by more than the rounding.
    fn add_change(&mut self, d: f64) {
        let tol = self.step_rounding();
        if self.min_change_count == 0 || d < self.min_change - tol {
            (self.min_change, self.min_change_count) = (d, 1);
        } else if d <= self.min_change + tol {
            self.min_change = self.min_change.min(d);
            self.min_change_count += 1;
        }
    }

    fn add(&mut self, v: f64, cap: usize) {
        if !crate::usable(v) {
            if is_null(v) {
                self.null += 1;
            } else if v.is_nan() {
                self.nan += 1;
            } else if v == f64::INFINITY {
                self.pos_inf += 1;
            } else if v == f64::NEG_INFINITY {
                self.neg_inf += 1;
            } else {
                self.beyond += 1;
            }
            self.prev = None;
            self.run = 0;
            return;
        }
        if self.moments.n == 0 {
            (self.min, self.max) = (v, v);
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
        self.moments.add(v);
        self.counts.add(v, cap);
        self.digest.add(v);
        match self.prev {
            Some(p) => {
                self.adjacent += 1;
                if p == v {
                    self.equal_prev += 1;
                    self.run += 1;
                } else {
                    self.run = 1;
                    self.add_change((v - p).abs());
                }
                self.lag.add(p, v);
            }
            None => self.run = 1,
        }
        self.longest_run = self.longest_run.max(self.run);
        self.prev = Some(v);
    }

    fn merge(&mut self, o: &ColumnAudit, cap: usize) {
        self.null += o.null;
        self.nan += o.nan;
        self.pos_inf += o.pos_inf;
        self.neg_inf += o.neg_inf;
        self.beyond += o.beyond;
        if o.moments.n > 0 {
            if self.moments.n == 0 {
                (self.min, self.max) = (o.min, o.max);
            } else {
                self.min = self.min.min(o.min);
                self.max = self.max.max(o.max);
            }
        }
        self.moments.merge(&o.moments);
        self.counts.merge(&o.counts, cap);
        self.digest.merge(&o.digest);
        self.longest_run = self.longest_run.max(o.longest_run);
        self.equal_prev += o.equal_prev;
        self.adjacent += o.adjacent;
        self.lag.merge(&o.lag);
        // The min and max have merged, so the rounding is the two streams'.
        if o.min_change_count > 0 {
            let tol = self.step_rounding();
            if self.min_change_count == 0 || o.min_change < self.min_change - tol {
                (self.min_change, self.min_change_count) = (o.min_change, o.min_change_count);
            } else if o.min_change <= self.min_change + tol {
                self.min_change = self.min_change.min(o.min_change);
                self.min_change_count += o.min_change_count;
            }
        }
        // The two were not one stream: no run goes on across them.
        self.prev = None;
        self.run = 0;
    }

    fn report(&self, approx_distinct: Option<f64>) -> ColumnReport {
        let m = &self.moments;
        let usable = m.n > 0;
        let (median, mad) = if !usable {
            (f64::NAN, f64::NAN)
        } else if let Some(exact) = self.counts.exact() {
            let med = weighted_median(&exact);
            let mut dev: Vec<(f64, u64)> =
                exact.iter().map(|&(x, c)| ((x - med).abs(), c)).collect();
            dev.sort_by(|a, b| a.0.total_cmp(&b.0));
            (med, weighted_median(&dev))
        } else {
            let cdf = Cdf::of(&self.digest.settled(), self.min, self.max);
            let med = cdf.quantile(0.5).clamp(self.min, self.max);
            (med, cdf.mad(med))
        };
        let robust_z = if usable && mad > 0.0 {
            (self.max - median).max(median - self.min) / (MAD_SCALE * mad)
        } else {
            f64::NAN
        };
        let top = self.counts.top();
        ColumnReport {
            rows: self.null + self.nan + self.pos_inf + self.neg_inf + self.beyond + m.n,
            null: self.null,
            nan: self.nan,
            pos_inf: self.pos_inf,
            neg_inf: self.neg_inf,
            beyond: self.beyond,
            count: m.n,
            mean: m.mean(),
            std: m.std(),
            skew: m.skew(),
            kurtosis: m.kurtosis(),
            min: if usable { self.min } else { f64::NAN },
            max: if usable { self.max } else { f64::NAN },
            median,
            mad,
            robust_z,
            distinct: (!self.counts.over).then_some(self.counts.counts.len() as u64),
            approx_distinct,
            top_value: top.map_or(f64::NAN, |t| t.0),
            top_count: top.map_or(0, |t| t.1),
            second_count: top.map_or(0, |t| t.2),
            count_error: self.counts.decrements,
            longest_run: self.longest_run,
            equal_prev: self.equal_prev,
            adjacent: self.adjacent,
            equal_by_chance: self.counts.equal_by_chance(m.n),
            min_change: if self.min_change_count > 0 {
                self.min_change
            } else {
                f64::NAN
            },
            min_change_count: self.min_change_count,
            autocorr: self.lag.corr(),
            unit_root_t: self.lag.unit_root_t(),
        }
    }

    fn has_shape(&self, cap: usize) -> bool {
        let m = &self.moments;
        m.finite()
            && self.lag.finite()
            && (m.n == 0
                || (self.min.abs() <= INPUT_BOUND
                    && self.max.abs() <= INPUT_BOUND
                    && self.min <= self.max))
            && self.counts.has_shape(cap)
            && self.digest.has_shape()
            && self.prev.is_none_or(|p| p.abs() <= INPUT_BOUND)
            && self.run <= self.longest_run
            && self.equal_prev <= self.adjacent
            && self.min_change.is_finite()
            && self.min_change >= 0.0
            && (self.min_change_count > 0) == (self.min_change > 0.0)
            && self.min_change_count <= self.adjacent - self.equal_prev
    }
}

/// What a column held, as [`Audit::column`] reads it. NaN where a
/// statistic is undefined: no usable value, a single one, or no spread.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnReport {
    /// Rows read: every kind below, and the usable ones.
    pub rows: u64,
    pub null: u64,
    pub nan: u64,
    pub pos_inf: u64,
    pub neg_inf: u64,
    /// Finite, but past [`crate::INPUT_BOUND`].
    pub beyond: u64,
    /// Usable values.
    pub count: u64,
    pub mean: f64,
    pub std: f64,
    pub skew: f64,
    pub kurtosis: f64,
    pub min: f64,
    pub max: f64,
    pub median: f64,
    pub mad: f64,
    pub robust_z: f64,
    /// The distinct usable values, `None` past `distinct_cap`.
    pub distinct: Option<u64>,
    /// HyperLogLog++ estimated distinct usable values (over the stream or the
    /// active sliding window), `None` when `distinct_precision` is not set.
    pub approx_distinct: Option<f64>,
    pub top_value: f64,
    /// The most repeated value's count, at most `count_error` short of the
    /// truth, and the next value's.
    pub top_count: u64,
    pub second_count: u64,
    pub count_error: u64,
    pub longest_run: u64,
    pub equal_prev: u64,
    /// Rows whose row before was usable too: `equal_prev`'s denominator.
    pub adjacent: u64,
    /// `Σ p_v²` over the values' shares: the share of `adjacent` rows that
    /// would equal the row before by chance, were the rows independent.
    /// Exact while `distinct` is; past the cap a lower bound.
    pub equal_by_chance: f64,
    /// The smallest nonzero change between consecutive usable rows; NaN
    /// before one.
    pub min_change: f64,
    /// The changes at it, to the rounding of a grid's values: beside
    /// `equal_prev`, the changes at 0.
    pub min_change_count: u64,
    pub autocorr: f64,
    pub unit_root_t: f64,
}

/// A pair of columns, over the rows where both are usable.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PairAudit {
    pub moments: CoMoments,
    pub equal: u64,
}

/// What a pair of columns held, as [`Audit::pair`] reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct PairReport {
    pub count: u64,
    pub corr: f64,
    pub equal: u64,
}

/// The steps between consecutive rows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClockAudit {
    pub steps: u64,
    pub duplicates: u64,
    pub gaps: u64,
    /// The regular steps: neither a duplicate nor a gap.
    pub regular: Moments,
    pub max_step: f64,
}

/// The clock, as [`Audit::clock`] reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockReport {
    pub steps: u64,
    pub duplicates: u64,
    /// `None` without a `gap_cap`.
    pub gaps: Option<u64>,
    pub regular: u64,
    pub step_mean: f64,
    pub step_std: f64,
    /// `step_std / step_mean`, the population spread of the regular steps.
    pub step_cv: f64,
    pub max_step: f64,
}

/// The per-column HyperLogLog++ sketches held by an [`Audit`]: plain,
/// row-windowed sliding HLL++, or clock-windowed sliding HLL++.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum HllSketches {
    Plain(Vec<Hll>),
    SlidingRows {
        cols: Vec<hll::SlidingHll<u64>>,
        row_count: u64,
    },
    SlidingClock {
        cols: Vec<hll::SlidingHll<Stamp>>,
        place: Place,
        last_stamp: Option<Stamp>,
        #[serde(default)]
        on_rows: bool,
    },
}

/// Optional HLL++ and runtime cap state stored as a single trailing optional
/// field on [`Audit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AuditHllState {
    sketches: HllSketches,
    /// Bytes a row would have taken the state to past `max_state_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    /// Whether the half-of-cap warning has already been raised.
    #[serde(default, skip_serializing_if = "is_false")]
    warned: bool,
    /// Pending half-of-cap warning not yet taken by the caller.
    #[serde(skip)]
    warning: Option<u64>,
    /// The stamp handed for the next row ([`OnlineModel::stamp_next`], into
    /// the window's [`Place`]) was the row clock's
    /// ([`OnlineModel::stamp_next_on_rows`]). Never persisted.
    #[serde(skip)]
    next_on_rows: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl PartialEq for AuditHllState {
    fn eq(&self, other: &Self) -> bool {
        self.sketches == other.sketches && self.over == other.over && self.warned == other.warned
    }
}

impl AuditHllState {
    fn new(cfg: &AuditCfg) -> Option<Self> {
        let p = cfg.distinct_precision()?;
        let k = cfg.n_columns;
        let sketches = if cfg.distinct_window_rows().is_some() {
            HllSketches::SlidingRows {
                cols: (0..k).map(|_| hll::SlidingHll::new(p)).collect(),
                row_count: 0,
            }
        } else if cfg.distinct_window_clock().is_some() {
            HllSketches::SlidingClock {
                cols: (0..k).map(|_| hll::SlidingHll::new(p)).collect(),
                place: Place::default(),
                last_stamp: None,
                on_rows: false,
            }
        } else {
            HllSketches::Plain((0..k).map(|_| Hll::new(p)).collect())
        };
        Some(Self {
            sketches,
            over: None,
            warned: false,
            warning: None,
            next_on_rows: false,
        })
    }

    /// Drop the stamp handed for the next row, if any.
    fn discard_next(&mut self) {
        self.next_on_rows = false;
        if let HllSketches::SlidingClock { place, .. } = &mut self.sketches {
            place.discard_next();
        }
    }

    fn live_entry_bytes(&self) -> u64 {
        match &self.sketches {
            HllSketches::Plain(_) => 0,
            HllSketches::SlidingRows { cols, .. } => {
                let n: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
                (n as u64).saturating_mul(HLL_ROW_ENTRY_BYTES)
            }
            HllSketches::SlidingClock { cols, .. } => {
                let n: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
                (n as u64).saturating_mul(HLL_CLOCK_ENTRY_BYTES)
            }
        }
    }

    fn column_estimate(&self, j: usize, p: u8) -> f64 {
        match &self.sketches {
            HllSketches::Plain(cols) => cols[j].count(p),
            HllSketches::SlidingRows { cols, .. } => cols[j].count_current(),
            HllSketches::SlidingClock { cols, .. } => cols[j].count_current(),
        }
    }

    fn has_shape(&self, cfg: &AuditCfg) -> bool {
        let Some(p) = cfg.distinct_precision() else {
            return false;
        };
        let k = cfg.n_columns;
        let cap = cfg.cap();
        if self.over.is_some_and(|b| b <= cap) {
            return false;
        }
        let total_bytes = cfg
            .capped_fixed_bytes()
            .saturating_add(self.live_entry_bytes());
        if total_bytes > cap {
            return false;
        }
        match (
            &self.sketches,
            cfg.distinct_window_rows(),
            cfg.distinct_window_clock(),
        ) {
            (HllSketches::Plain(cols), None, None) => {
                cols.len() == k && cols.iter().all(|c| c.has_shape(p))
            }
            (HllSketches::SlidingRows { cols, row_count }, Some(w), None) => {
                let cutoff = row_count.saturating_sub(w as u64);
                cols.len() == k
                    && cols
                        .iter()
                        .all(|c| c.has_shape(p, |seq| seq <= *row_count && seq > cutoff))
            }
            (
                HllSketches::SlidingClock {
                    cols,
                    place,
                    last_stamp,
                    ..
                },
                None,
                Some(span),
            ) => {
                if cols.len() != k || !hll::stamp_is_finite(place.peek(0.0)) {
                    return false;
                }
                let closed = cfg.distinct_closed();
                match *last_stamp {
                    None => cols
                        .iter()
                        .all(|c| c.live_entries() == 0 && c.has_shape(p, |_| false)),
                    Some(now) => {
                        if !hll::stamp_is_finite(now) {
                            return false;
                        }
                        let disc = std::mem::discriminant(&now);
                        cols.iter().all(|c| {
                            c.has_shape(p, |s| {
                                std::mem::discriminant(&s) == disc
                                    && hll::stamp_ord(s, now) != Ordering::Greater
                                    && !closed.has_left(now, s, span)
                            })
                        })
                    }
                }
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Audit {
    pub cfg: AuditCfg,
    /// The weight before this row, undecayed.
    n_eff: f64,
    columns: Vec<ColumnAudit>,
    /// `k(k − 1)/2` pairs, `(0, 1), (0, 2), .., (k − 2, k − 1)`, when
    /// `pairs`; none otherwise.
    pairs: Vec<PairAudit>,
    clock: ClockAudit,
    /// The next row starts afresh: no step before it, no row before it.
    fresh: bool,
    /// Optional HLL++ sketches and sliding-window state. Omitted when
    /// `distinct_precision` is `None`, preserving every existing audit
    /// fixture byte for byte. Boxed so
    /// non-HLL `Audit` stays compact and `step_into` tests one pointer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hll: Option<Box<AuditHllState>>,
}

impl Audit {
    pub fn new(cfg: AuditCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.n_columns;
        let hll = AuditHllState::new(&cfg).map(Box::new);
        Ok(Self {
            columns: vec![ColumnAudit::default(); k],
            pairs: if cfg.pairs {
                vec![PairAudit::default(); k * k.saturating_sub(1) / 2]
            } else {
                Vec::new()
            },
            cfg,
            n_eff: 0.0,
            clock: ClockAudit::default(),
            fresh: true,
            hll,
        })
    }

    pub fn cfg(&self) -> &AuditCfg {
        &self.cfg
    }

    /// The accumulated weight before the next row: every row's, undecayed.
    pub fn n_eff(&self) -> f64 {
        self.n_eff
    }

    /// Total state bytes held by this audit (fixed base + HLL++ register
    /// tables + live sliding-window entries).
    pub fn state_bytes(&self) -> u64 {
        let dynamic = self
            .hll
            .as_deref()
            .map_or(0, AuditHllState::live_entry_bytes);
        self.cfg.fixed_state_bytes().saturating_add(dynamic)
    }

    /// The stamp of the last row a clock window took: the one a read ahead
    /// with no stamp handed moves on from. `None` without a clock window or
    /// before its first row.
    pub fn window_stamp(&self) -> Option<Stamp> {
        match &self.hll.as_deref()?.sketches {
            HllSketches::SlidingClock { last_stamp, .. } => *last_stamp,
            _ => None,
        }
    }

    /// Raw plain HLL++ registers for column `j`, when plain (unwindowed) HLL++
    /// is enabled.
    pub fn hll_registers(&self, j: usize) -> Option<&[u8]> {
        match &self.hll.as_ref()?.sketches {
            HllSketches::Plain(cols) => cols.get(j).map(Hll::registers),
            _ => None,
        }
    }

    /// Start a new run: the next row has no step and no row before it, so
    /// it is neither a duplicate stamp nor equal to the row before. The
    /// stream calls it where it would rebuild another model (a restart at a
    /// step back or a session gap): an audit keeps what it has read, its
    /// clock window included, since the window is over the clock as fed.
    /// Where that clock went back, the window empties at the row that
    /// stepped back, whose stamp is the first before the last one held.
    pub fn restart(&mut self) {
        self.fresh = true;
        for c in &mut self.columns {
            c.prev = None;
            c.run = 0;
        }
        if let Some(h) = self.hll.as_mut() {
            h.discard_next();
        }
    }

    /// Column `j`'s counts and measurements.
    pub fn column(&self, j: usize) -> ColumnReport {
        let approx = self
            .hll
            .as_ref()
            .zip(self.cfg.distinct_precision())
            .map(|(h, p)| h.column_estimate(j, p));
        self.columns[j].report(approx)
    }

    /// The pair `(i, j)`, `i < j`, when the audit keeps pairs.
    pub fn pair(&self, i: usize, j: usize) -> Option<PairReport> {
        let p = self.pairs.get(self.pair_index(i, j)?)?;
        Some(PairReport {
            count: p.moments.n,
            corr: p.moments.corr(),
            equal: p.equal,
        })
    }

    fn pair_index(&self, i: usize, j: usize) -> Option<usize> {
        let k = self.cfg.n_columns;
        (self.cfg.pairs && i < j && j < k).then(|| i * (2 * k - i - 1) / 2 + (j - i - 1))
    }

    /// The clock's steps; `None` for a stream without a clock column.
    pub fn clock(&self) -> Option<ClockReport> {
        if !self.cfg.has_clock {
            return None;
        }
        let r = &self.clock.regular;
        let mean = r.mean();
        let pop = r.pop_std();
        Some(ClockReport {
            steps: self.clock.steps,
            duplicates: self.clock.duplicates,
            gaps: self.cfg.gap_cap.map(|_| self.clock.gaps),
            regular: r.n,
            step_mean: mean,
            step_std: pop,
            step_cv: if mean > 0.0 { pop / mean } else { f64::NAN },
            max_step: if self.clock.steps > 0 {
                self.clock.max_step
            } else {
                f64::NAN
            },
        })
    }

    /// Read the per-column HLL++ estimates at `stamp` (or advancing by
    /// `d_clock` when `stamp` is `None`), without mutating `self`.
    fn read_hll_into(&self, stamp: Option<Stamp>, d_clock: f64, out: &mut Vec<f64>) {
        out.clear();
        let (Some(h), Some(p)) = (&self.hll, self.cfg.distinct_precision()) else {
            return;
        };
        match &h.sketches {
            HllSketches::Plain(cols) => {
                out.extend(cols.iter().map(|c| c.count(p)));
            }
            HllSketches::SlidingRows { cols, .. } => {
                out.extend(cols.iter().map(hll::SlidingHll::count_current));
            }
            HllSketches::SlidingClock {
                cols,
                place,
                last_stamp,
                ..
            } => {
                let span = self.cfg.distinct_window_clock().expect("clock window");
                let closed = self.cfg.distinct_closed();
                let now = match stamp {
                    Some(s) => s,
                    None => Self::clock_ahead(place, *last_stamp, d_clock),
                };
                out.extend(
                    cols.iter()
                        .map(|c| c.count_excluding(|s| closed.has_left(now, s, span))),
                );
            }
        }
    }

    /// The place a read `d_clock` ahead of the last row stands at: the
    /// window's [`Place`] read ahead ([`Place::peek`]: the stamp handed,
    /// else the last moved on by `d_clock`, else the summed clock), with no
    /// step before the window's first row, as the step reads it.
    fn clock_ahead(place: &Place, last_stamp: Option<Stamp>, d_clock: f64) -> Stamp {
        let dt = if last_stamp.is_some() && d_clock.is_finite() && d_clock >= 0.0 {
            d_clock
        } else {
            0.0
        };
        place.peek(dt)
    }

    /// Out-of-sample read at an explicit [`Stamp`] (for `ModelBank`'s scored
    /// and zero-weight rows under `distinct_window_size`).
    pub fn predict_at(&self, _x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        let mut pred = Vec::new();
        self.read_hll_into(Some(stamp), d_clock, &mut pred);
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.n_eff,
            extra: None,
        }
    }

    /// Fold another audit of the same columns into this one, as if one
    /// audit had read both streams (the module's doc says which parts are
    /// exact). Refused, with `self` untouched, where the two read other
    /// settings or where the distinct-count sketch cannot pool
    /// ([`Self::merge_pooled`] pools the rest and drops the sketch there).
    pub fn merge(&mut self, o: &Audit) -> Result<(), String> {
        self.merge_with(o, false)
    }

    /// Exact permutation-invariant multi-shard merge for unordered `Audit`
    /// states (no sliding windows, no clock-step merging).
    pub(crate) fn merge_many_exact(shards: &[&Audit]) -> Result<Audit, String> {
        let Some((&first, rest)) = shards.split_first() else {
            return Err(
                "audit: cannot merge an empty slice of shards. Pass at least one shard.".into(),
            );
        };
        if first.cfg.has_clock {
            return Err(
                "audit: cannot shard-merge unordered audits with a clock because clock step \
                 statistics require ordered streams. Leave out the clock."
                    .into(),
            );
        }
        if first.cfg.distinct_window_rows().is_some() || first.cfg.distinct_window_clock().is_some()
        {
            return Err(
                "audit: cannot shard-merge audits with windowed distinct-count sketches. Leave \
                 out the distinct window."
                    .into(),
            );
        }
        for &o in rest {
            if (
                o.cfg.n_columns,
                o.cfg.pairs,
                o.cfg.distinct_cap,
                o.cfg.has_clock,
            ) != (
                first.cfg.n_columns,
                first.cfg.pairs,
                first.cfg.distinct_cap,
                first.cfg.has_clock,
            ) || o.cfg.distinct_precision() != first.cfg.distinct_precision()
                || o.cfg.distinct_window_rows() != first.cfg.distinct_window_rows()
                || o.cfg.distinct_window_clock().map(f64::to_bits)
                    != first.cfg.distinct_window_clock().map(f64::to_bits)
            {
                return Err(
                    "audit: shards have different settings. Pass shards built with matching \
                     audit settings."
                        .into(),
                );
            }
        }
        let k = first.cfg.n_columns;
        let cap = first.cfg.distinct_cap;
        let mut out = Audit::new(first.cfg.clone())?;
        let mut w_exp = crate::exact::Expansion::new();
        for &s in shards {
            w_exp.add(s.n_eff);
        }
        out.n_eff = w_exp.value();
        for c in 0..k {
            let dst = &mut out.columns[c];
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut any_usable = false;
            for &s in shards {
                let col = &s.columns[c];
                dst.null += col.null;
                dst.nan += col.nan;
                dst.pos_inf += col.pos_inf;
                dst.neg_inf += col.neg_inf;
                dst.beyond += col.beyond;
                if col.moments.n > 0 {
                    any_usable = true;
                    min_v = min_v.min(col.min);
                    max_v = max_v.max(col.max);
                }
            }
            if any_usable {
                dst.min = min_v;
                dst.max = max_v;
            }
            let moms: Vec<&Moments> = shards.iter().map(|s| &s.columns[c].moments).collect();
            dst.moments = crate::shard_merge::merge_audit_moments(&moms);
            // Exact permutation-invariant Agarwal et al. (2012) Misra-Gries merge:
            // sum all shard counts in a sorted BTreeMap, then apply one decrement pass.
            let mut sum_counts = std::collections::BTreeMap::<u64, u64>::new();
            let mut decrements: u64 = 0;
            let mut over = false;
            for &s in shards {
                let sc = &s.columns[c].counts;
                decrements += sc.decrements;
                over |= sc.over;
                for (&key_bits, &cnt) in &sc.counts {
                    *sum_counts.entry(key_bits).or_insert(0) += cnt;
                }
            }
            if sum_counts.len() > cap {
                over = true;
                let mut vals: Vec<u64> = sum_counts.values().copied().collect();
                vals.sort_unstable_by(|a, b| b.cmp(a));
                let drop_by = vals[cap];
                decrements += drop_by;
                sum_counts.retain(|_, v| {
                    if *v > drop_by {
                        *v -= drop_by;
                        true
                    } else {
                        false
                    }
                });
            }
            dst.counts.counts.clear();
            for (k_bits, cnt) in sum_counts {
                dst.counts.counts.insert(k_bits, cnt);
            }
            dst.counts.decrements = decrements;
            dst.counts.over = over;
            // Exact permutation-invariant single-pass t-digest merge over all centroids.
            let mut all_c: Vec<(f64, f64)> = Vec::new();
            for &s in shards {
                all_c.extend_from_slice(&s.columns[c].digest.centroids);
                all_c.extend(s.columns[c].digest.buffer.iter().map(|&v| (v, 1.0)));
            }
            all_c.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            let mut total_exp = crate::exact::Expansion::new();
            for &(_, w) in &all_c {
                total_exp.add(w);
            }
            let total = total_exp.value();
            let dcap = (2.0 * total / COMPRESSION).max(1.0);
            dst.digest.centroids = Digest::join_neighbours(&all_c, dcap);
            dst.digest.buffer.clear();
            dst.prev = None;
            dst.run = 0;
            dst.longest_run = 0;
            dst.equal_prev = 0;
            dst.adjacent = 0;
            dst.lag = CoMoments::default();
            dst.min_change = 0.0;
            dst.min_change_count = 0;
        }
        for p in 0..out.pairs.len() {
            let coms: Vec<&CoMoments> = shards.iter().map(|s| &s.pairs[p].moments).collect();
            out.pairs[p].moments = crate::shard_merge::merge_audit_comoments(&coms);
            out.pairs[p].equal = shards.iter().map(|s| s.pairs[p].equal).sum();
        }
        if let Some(dst_hll) = out.hll.as_deref_mut()
            && let HllSketches::Plain(dst_cols) = &mut dst_hll.sketches
        {
            for &s in shards {
                if let Some(src_hll) = s.hll.as_deref()
                    && let HllSketches::Plain(src_cols) = &src_hll.sketches
                {
                    for (d, src) in dst_cols.iter_mut().zip(src_cols) {
                        d.merge(src);
                    }
                }
            }
        }
        out.fresh = true;
        Ok(out)
    }

    /// [`Self::merge`], except that where the distinct-count sketch cannot
    /// pool (a row window, a window on the row clock, or a union past
    /// `max_state_bytes`) the counts, moments, pairs and clock pool as
    /// ever and the sketch is dropped, so the pooled table reads no
    /// estimate. The counts pool exactly whatever the sketch does. A
    /// pooled audit without its sketch is a report, not a state to save.
    pub fn merge_pooled(&mut self, o: &Audit) -> Result<(), String> {
        self.merge_with(o, true)
    }

    /// Why the two audits' sketches cannot pool, if they cannot.
    fn sketch_refusal(&self, o: &Audit) -> Option<String> {
        if self.cfg.distinct_window_rows().is_some() {
            return Some(
                "audit: two audits with distinct_window_rows cannot be merged, since each group \
                 counts its own rows with no shared clock. Use distinct_window_size on a clock \
                 column to pool windowed counts across groups, or read bank.audit(pooled=False)."
                    .into(),
            );
        }
        let on_rows = |a: &Audit| {
            matches!(
                a.hll.as_deref(),
                Some(AuditHllState {
                    sketches: HllSketches::SlidingClock { on_rows: true, .. },
                    ..
                })
            )
        };
        if self.cfg.distinct_window_clock().is_some()
            && (!self.cfg.has_clock || on_rows(self) || on_rows(o))
        {
            return Some(
                "audit: two audits with distinct_window_size on a stream without a clock column \
                 cannot be merged, since each group counts its own rows with no shared clock. \
                 Give the bank a clock column to pool windowed counts across groups, or read \
                 bank.audit(pooled=False)."
                    .into(),
            );
        }
        if let (
            Some(AuditHllState {
                sketches:
                    HllSketches::SlidingClock {
                        last_stamp: Some(sa),
                        ..
                    },
                ..
            }),
            Some(AuditHllState {
                sketches:
                    HllSketches::SlidingClock {
                        last_stamp: Some(sb),
                        ..
                    },
                ..
            }),
        ) = (self.hll.as_deref(), o.hll.as_deref())
            && std::mem::discriminant(sa) != std::mem::discriminant(sb)
        {
            return Some(
                "audit: two audits with distinct_window_size cannot be merged when their clocks \
                 have different stamp types. Merge audits fed from the same clock."
                    .into(),
            );
        }
        None
    }

    /// The union of the two sketches, `None` where either has none.
    fn merged_sketch(&self, o: &Audit) -> Option<Box<AuditHllState>> {
        let (ha, hb) = (self.hll.as_deref()?, o.hll.as_deref()?);
        let mut ha = Box::new(ha.clone());
        match (&mut ha.sketches, &hb.sketches) {
            (HllSketches::Plain(ca), HllSketches::Plain(cb)) => {
                for (a, b) in ca.iter_mut().zip(cb) {
                    a.merge(b);
                }
            }
            (
                HllSketches::SlidingClock {
                    cols: ca,
                    place: pa,
                    last_stamp: la,
                    on_rows: ra,
                },
                HllSketches::SlidingClock {
                    cols: cb,
                    place: pb,
                    last_stamp: lb,
                    on_rows: rb,
                },
            ) => {
                let span = self.cfg.distinct_window_clock().expect("clock window");
                let closed = self.cfg.distinct_closed();
                match (*la, *lb) {
                    (_, None) => {}
                    (None, Some(sb)) => {
                        *ca = cb.clone();
                        *pa = pb.clone();
                        *la = Some(sb);
                        *ra = *rb;
                    }
                    (Some(sa), Some(sb)) => {
                        // Both stamps are points on the one clock the column
                        // keeps, so the union's window ends at the later.
                        let later = hll::stamp_ord(sa, sb) == Ordering::Less;
                        let merged_now = if later { sb } else { sa };
                        for (a, b) in ca.iter_mut().zip(cb) {
                            a.merge(b, |s| !closed.has_left(merged_now, s, span));
                        }
                        if later {
                            *pa = pb.clone();
                        }
                        *la = Some(merged_now);
                        *ra |= *rb;
                    }
                }
            }
            _ => {}
        }
        ha.discard_next();
        ha.over = ha.over.or(hb.over);
        ha.warned |= hb.warned;
        Some(ha)
    }

    fn merge_with(&mut self, o: &Audit, drop_sketch: bool) -> Result<(), String> {
        let clock = |c: &AuditCfg| (c.has_clock, c.gap_cap.map(f64::to_bits));
        let hll_key = |c: &AuditCfg| {
            (
                c.distinct_precision(),
                c.distinct_window_rows(),
                c.distinct_window_clock().map(f64::to_bits),
                c.distinct_closed(),
            )
        };
        if (o.cfg.n_columns, o.cfg.pairs, o.cfg.distinct_cap)
            != (self.cfg.n_columns, self.cfg.pairs, self.cfg.distinct_cap)
            || clock(&o.cfg) != clock(&self.cfg)
            || hll_key(&o.cfg) != hll_key(&self.cfg)
        {
            return Err(
                "audit: two audits merge only when they read the same columns under the same \
                 settings, but these two differ. Merge the audits of one spec."
                    .into(),
            );
        }
        // The sketch first, on a copy, so a refusal leaves `self` as it was.
        let sketch = match self.sketch_refusal(o) {
            Some(why) if !drop_sketch => return Err(why),
            Some(_) => None,
            None => match self.merged_sketch(o) {
                Some(h) => {
                    let bytes = self
                        .cfg
                        .capped_fixed_bytes()
                        .saturating_add(h.live_entry_bytes());
                    if bytes <= self.cfg.cap() {
                        Some(h)
                    } else if drop_sketch {
                        None
                    } else {
                        return Err(format!(
                            "audit: the two audits' distinct-count sketches together hold \
                             {bytes} bytes, past max_state_bytes of {}. Raise max_state_bytes, \
                             or read bank.audit(pooled=False).",
                            self.cfg.cap()
                        ));
                    }
                }
                None => None,
            },
        };
        self.hll = sketch;
        let cap = self.cfg.distinct_cap;
        self.n_eff += o.n_eff;
        for (a, b) in self.columns.iter_mut().zip(&o.columns) {
            a.merge(b, cap);
        }
        for (a, b) in self.pairs.iter_mut().zip(&o.pairs) {
            a.moments.merge(&b.moments);
            a.equal += b.equal;
        }
        let (c, d) = (&mut self.clock, &o.clock);
        if d.steps > 0 {
            c.max_step = if c.steps > 0 {
                c.max_step.max(d.max_step)
            } else {
                d.max_step
            };
        }
        c.steps += d.steps;
        c.duplicates += d.duplicates;
        c.gaps += d.gaps;
        c.regular.merge(&d.regular);
        self.fresh = true;
        for col in &mut self.columns {
            col.prev = None;
            col.run = 0;
        }
        Ok(())
    }

    fn has_shape(&self) -> bool {
        let k = self.cfg.n_columns;
        let cap = self.cfg.distinct_cap;
        let pairs = if self.cfg.pairs {
            k * k.saturating_sub(1) / 2
        } else {
            0
        };
        let hll_ok = match (&self.hll, self.cfg.distinct_precision()) {
            (None, None) => true,
            (Some(h), Some(_)) => h.has_shape(&self.cfg),
            _ => false,
        };
        hll_ok
            && self.columns.len() == k
            && self.pairs.len() == pairs
            && self.columns.iter().all(|c| c.has_shape(cap))
            && self
                .pairs
                .iter()
                .all(|p| p.moments.finite() && p.equal <= p.moments.n)
            && self.clock.regular.finite()
            && self.n_eff.is_finite()
            && self.n_eff >= 0.0
            && (self.clock.steps == 0 || self.clock.max_step.is_finite())
    }

    fn step_clock(&mut self, d_clock: f64) {
        if !self.cfg.has_clock {
            return;
        }
        let c = &mut self.clock;
        c.max_step = if c.steps == 0 {
            d_clock
        } else {
            c.max_step.max(d_clock)
        };
        c.steps += 1;
        if d_clock == 0.0 {
            c.duplicates += 1;
        } else if self.cfg.gap_cap.is_some_and(|cap| d_clock > cap) {
            c.gaps += 1;
        } else {
            c.regular.add(d_clock);
        }
    }

    /// Update the non-HLL columns, pairs, and clock statistics for a committed row.
    #[inline(always)]
    fn record_base_row(&mut self, x: &[f64], d_clock: f64) {
        let cap = self.cfg.distinct_cap;
        if !self.fresh && d_clock.is_finite() && d_clock >= 0.0 {
            self.step_clock(d_clock);
        }
        self.fresh = false;
        for (c, &v) in self.columns.iter_mut().zip(x) {
            c.add(v, cap);
        }
        if self.cfg.pairs {
            let k = self.cfg.n_columns;
            let mut p = 0;
            for i in 0..k {
                for j in (i + 1)..k {
                    let (a, b) = (x[i], x[j]);
                    if a.abs() <= INPUT_BOUND && b.abs() <= INPUT_BOUND {
                        let pair = &mut self.pairs[p];
                        pair.moments.add(a, b);
                        if a == b {
                            pair.equal += 1;
                        }
                    }
                    p += 1;
                }
            }
        }
    }

    /// Outlined HLL++ step path so the non-HLL fast path in `step_into`
    /// keeps a minimal stack frame and spills no extra registers.
    #[cold]
    #[inline(never)]
    fn step_with_hll(&mut self, p: u8, x: &[f64], d_clock: f64, weight: f64, out: &mut Step) {
        // A value is a value whatever its row weighs: a row the counters
        // take (any weight but 0) reaches the registers too, and only
        // `n_eff` reads the weight, a usable one above 0.
        let weight_counts = weight.abs() <= INPUT_BOUND && weight > 0.0;
        let k = self.cfg.n_columns;
        let base_bytes = self.cfg.capped_fixed_bytes();
        let state_cap = self.cfg.cap();
        let window_rows = self.cfg.distinct_window_rows();
        let window_clock = self.cfg.distinct_window_clock();
        let closed = self.cfg.distinct_closed();

        // The stamp handed for the row, read once: whether it was the row
        // clock's goes with it, so a refused row leaves neither behind.
        let rows_handed = self
            .hll
            .as_mut()
            .is_some_and(|h| std::mem::take(&mut h.next_on_rows));

        // Plain HLL++ (no sliding window, fixed size checked at validation).
        if window_rows.is_none() && window_clock.is_none() {
            if let Some(AuditHllState {
                sketches: HllSketches::Plain(cols),
                ..
            }) = self.hll.as_deref_mut()
            {
                for c in cols.iter_mut() {
                    out.pred.push(c.count_cached(p));
                }
            }
            if weight == 0.0 {
                return;
            }
            self.record_base_row(x, d_clock);
            if let Some(AuditHllState {
                sketches: HllSketches::Plain(cols),
                ..
            }) = self.hll.as_deref_mut()
            {
                for (c, &v) in cols.iter_mut().zip(x) {
                    if crate::usable(v) {
                        c.add_key(key(v), p);
                    }
                }
            }
            if weight_counts {
                self.n_eff += weight;
            }
            return;
        }

        // Sliding row-window HLL++ (`distinct_window_rows`).
        if let Some(w_rows) = window_rows {
            let mut already_over = false;
            if let Some(h) = self.hll.as_mut() {
                already_over = h.over.is_some();
                if let HllSketches::SlidingRows { cols, .. } = &mut h.sketches {
                    for c in cols.iter_mut() {
                        out.pred.push(c.count_current_cached());
                    }
                }
            }
            if weight == 0.0 || already_over {
                return;
            }
            {
                // Atomic HeldCap check before mutating ANY field of `self`.
                let h = self.hll.as_mut().expect("hll enabled");
                let HllSketches::SlidingRows { cols, row_count } = &h.sketches else {
                    unreachable!("window_rows uses SlidingRows");
                };
                let live_total: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
                let fast_max = base_bytes
                    .saturating_add(((live_total + k) as u64).saturating_mul(HLL_ROW_ENTRY_BYTES));
                if fast_max > state_cap {
                    let next_seq = *row_count + 1;
                    let cutoff = next_seq.saturating_sub(w_rows as u64);
                    let next_live: usize = cols
                        .iter()
                        .zip(x)
                        .map(|(c, &v)| {
                            c.entries_after(crate::usable(v).then(|| (key(v), next_seq)), |s| {
                                s <= cutoff
                            })
                        })
                        .sum();
                    let exact_bytes = base_bytes
                        .saturating_add((next_live as u64).saturating_mul(HLL_ROW_ENTRY_BYTES));
                    let mut hc = HeldCap {
                        over: &mut h.over,
                        warned: &mut h.warned,
                        warning: &mut h.warning,
                    };
                    if !hc.admit(exact_bytes, state_cap) {
                        return;
                    }
                }
            }
            self.record_base_row(x, d_clock);
            {
                let h = self.hll.as_mut().expect("hll enabled");
                let HllSketches::SlidingRows { cols, row_count } = &mut h.sketches else {
                    unreachable!("window_rows uses SlidingRows");
                };
                *row_count += 1;
                let seq = *row_count;
                let cutoff = seq.saturating_sub(w_rows as u64);
                for (c, &v) in cols.iter_mut().zip(x) {
                    c.trim(|s| s <= cutoff);
                    if crate::usable(v) {
                        c.add_key(key(v), seq);
                    }
                }
                let live_total: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
                let exact_bytes = base_bytes
                    .saturating_add((live_total as u64).saturating_mul(HLL_ROW_ENTRY_BYTES));
                let mut hc = HeldCap {
                    over: &mut h.over,
                    warned: &mut h.warned,
                    warning: &mut h.warning,
                };
                hc.note(exact_bytes, state_cap);
            }
            if weight_counts {
                self.n_eff += weight;
            }
            return;
        }

        // Sliding clock-window HLL++ (`distinct_window_size`).
        let span = window_clock.expect("window_clock set");
        let step_dt = if !self.fresh && d_clock.is_finite() && d_clock >= 0.0 {
            d_clock
        } else {
            0.0
        };
        let (now, already_over, handed) = {
            let h = self.hll.as_ref().expect("hll enabled");
            let HllSketches::SlidingClock {
                place, last_stamp, ..
            } = &h.sketches
            else {
                unreachable!("window_clock uses SlidingClock");
            };
            let handed = place.handed().is_some();
            let now = place.peek(if last_stamp.is_none() { 0.0 } else { step_dt });
            (now, h.over.is_some(), handed)
        };
        // The clock as fed went back (a reset at a step back): the window's
        // entries are not before this row, so it starts empty here. Only a
        // handed stamp is the clock as fed.
        if weight != 0.0 && !already_over && handed {
            let h = self.hll.as_mut().expect("hll enabled");
            if let HllSketches::SlidingClock {
                cols, last_stamp, ..
            } = &mut h.sketches
                && last_stamp.is_some_and(|l| now.cmp_span(l, 0.0) == Ordering::Less)
            {
                for c in cols.iter_mut() {
                    c.clear();
                }
            }
        }

        if weight == 0.0 || already_over {
            self.read_hll_into(Some(now), d_clock, &mut out.pred);
            // A row of weight 0 leaves the audit as it was, its window's
            // place included (hard rule 9: it counts in no clock); past the
            // cap nothing moves.
            if let Some(h) = self.hll.as_mut() {
                h.discard_next();
            }
            return;
        }

        // Positive usable weight: check fast path vs exact atomic boundary path.
        let fast_admitted = {
            let h = self.hll.as_mut().expect("hll enabled");
            let HllSketches::SlidingClock { cols, .. } = &mut h.sketches else {
                unreachable!("window_clock uses SlidingClock");
            };
            let live_total: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
            let fast_max = base_bytes
                .saturating_add(((live_total + k) as u64).saturating_mul(HLL_CLOCK_ENTRY_BYTES));
            if fast_max <= state_cap {
                for c in cols.iter_mut() {
                    c.trim(|s| closed.has_left(now, s, span));
                    out.pred.push(c.count_current_cached());
                }
                true
            } else {
                for c in cols.iter() {
                    out.pred
                        .push(c.count_excluding(|s| closed.has_left(now, s, span)));
                }
                let next_live: usize = cols
                    .iter()
                    .zip(x)
                    .map(|(c, &v)| {
                        c.entries_after(crate::usable(v).then(|| (key(v), now)), |s| {
                            closed.has_left(now, s, span)
                        })
                    })
                    .sum();
                let exact_bytes = base_bytes
                    .saturating_add((next_live as u64).saturating_mul(HLL_CLOCK_ENTRY_BYTES));
                let mut hc = HeldCap {
                    over: &mut h.over,
                    warned: &mut h.warned,
                    warning: &mut h.warning,
                };
                if !hc.admit(exact_bytes, state_cap) {
                    if let HllSketches::SlidingClock { place, .. } = &mut h.sketches {
                        place.discard_next();
                    }
                    return;
                }
                false
            }
        };

        // Committed: update base audit state, trim (if boundary path), advance
        // clock place, insert row into sliding HLL, and check half-cap notice.
        self.record_base_row(x, d_clock);
        let h = self.hll.as_mut().expect("hll enabled");
        let HllSketches::SlidingClock {
            cols,
            place,
            last_stamp,
            on_rows,
        } = &mut h.sketches
        else {
            unreachable!("window_clock uses SlidingClock");
        };
        if !fast_admitted {
            for c in cols.iter_mut() {
                c.trim(|s| closed.has_left(now, s, span));
            }
        }
        let dt_for_place = if last_stamp.is_none() { 0.0 } else { step_dt };
        *last_stamp = Some(place.step(dt_for_place));
        if handed {
            *on_rows = rows_handed;
        }
        for (c, &v) in cols.iter_mut().zip(x) {
            if crate::usable(v) {
                c.add_key(key(v), now);
            }
        }
        let live_total: usize = cols.iter().map(hll::SlidingHll::live_entries).sum();
        let exact_bytes =
            base_bytes.saturating_add((live_total as u64).saturating_mul(HLL_CLOCK_ENTRY_BYTES));
        let mut hc = HeldCap {
            over: &mut h.over,
            warned: &mut h.warned,
            warning: &mut h.warning,
        };
        hc.note(exact_bytes, state_cap);
        if weight_counts {
            self.n_eff += weight;
        }
    }
}

impl OnlineModel for Audit {
    /// The state as it stands: its sketches and their live entries.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.state_bytes())
    }

    /// Count the row: every column's value, the pairs', the clock's step, and
    /// any enabled HyperLogLog++ sketch. A row of weight 0 counts nothing,
    /// its clock step included (hard rule 9: it is still predicted, counts in
    /// no clock, and reaches no HLL register); any other weight goes into
    /// `n_eff` alone (and a non-positive or unusable weight reaches no HLL
    /// register), while a value that is not usable is counted, not refused.
    fn step_row_into(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        out.pred.clear();
        out.n_eff = self.n_eff;
        out.extra = None;

        // Fast path: HLL++ off (single null-pointer test on boxed `hll`).
        if self.hll.is_none() {
            if weight == 0.0 {
                return;
            }
            self.record_base_row(x, d_clock);
            if weight.abs() <= INPUT_BOUND && weight > 0.0 {
                self.n_eff += weight;
            }
            return;
        }
        let p = self.cfg.distinct_precision().expect("hll enabled");
        self.step_with_hll(p, x, d_clock, weight, out);
    }

    fn predict(&self, _x: &[f64], d_clock: f64) -> Step {
        let mut pred = Vec::new();
        self.read_hll_into(None, d_clock, &mut pred);
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.n_eff,
            extra: None,
        }
    }

    fn stamp_next(&mut self, stamp: Stamp) {
        if let Some(h) = self.hll.as_mut()
            && let HllSketches::SlidingClock { place, .. } = &mut h.sketches
        {
            place.hand(stamp);
            h.next_on_rows = false;
        }
    }

    fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        if let Some(h) = self.hll.as_mut()
            && let HllSketches::SlidingClock { place, .. } = &mut h.sketches
        {
            place.hand(stamp);
            h.next_on_rows = true;
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        let cap = self.cfg.cap();
        self.hll
            .as_mut()
            .and_then(|h| h.warning.take())
            .map(|bytes| (bytes, cap))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        let cap = self.cfg.cap();
        self.hll
            .as_ref()
            .and_then(|h| h.over)
            .map(|bytes| (bytes, cap))
    }

    fn state_warned(&self) -> bool {
        self.hll.as_ref().is_some_and(|h| h.warned)
    }

    fn mark_state_warned(&mut self) {
        if let Some(h) = self.hll.as_mut() {
            h.warned = true;
        }
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        if let Some(d) = self.cfg.distinct.as_mut() {
            d.max_state_bytes = cap;
        }
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        let (live, entry): (usize, u64) = match &self.hll.as_deref()?.sketches {
            HllSketches::SlidingRows { cols, .. } => (
                cols.iter().map(hll::SlidingHll::live_entries).sum(),
                HLL_ROW_ENTRY_BYTES,
            ),
            HllSketches::SlidingClock { cols, .. } => (
                cols.iter().map(hll::SlidingHll::live_entries).sum(),
                HLL_CLOCK_ENTRY_BYTES,
            ),
            HllSketches::Plain(_) => return None,
        };
        Some((
            self.cfg
                .capped_fixed_bytes()
                .saturating_add((live as u64).saturating_mul(entry)),
            self.cfg.cap(),
        ))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        // A row adds at most one entry a column.
        let entry = match &self.hll.as_deref()?.sketches {
            HllSketches::SlidingRows { .. } => HLL_ROW_ENTRY_BYTES,
            HllSketches::SlidingClock { .. } => HLL_CLOCK_ENTRY_BYTES,
            HllSketches::Plain(_) => return None,
        };
        Some((self.cfg.n_columns as u64).saturating_mul(entry))
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        let h = self.hll.as_deref()?;
        let d = self.cfg.distinct.as_ref()?;
        matches!(h.sketches, HllSketches::SlidingClock { .. })
            .then_some(d.window_clock)
            .flatten()
            .map(|span| crate::ClockSpanBound {
                span,
                span_ns: None,
                inclusive: d.closed == WindowClosed::Both,
                clears_on_gap: false,
            })
    }

    fn state(&self) -> State {
        State::new(ModelState::Audit(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Audit(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("audit", m.cfg.validate())?;
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "audit",
                        "its saved values have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "audit",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_columns
    }

    /// Zero when HLL++ is off; `n_columns` (`approx_n_unique_<col>` per
    /// audited column) when `distinct_precision` is set.
    fn n_outputs(&self) -> usize {
        if self.cfg.distinct_precision().is_some() {
            self.cfg.n_columns
        } else {
            0
        }
    }
}

#[cfg(test)]
#[path = "audit/audit_sweep_tests.rs"]
mod audit_sweep_tests;
#[cfg(test)]
#[path = "audit/hll_tests.rs"]
mod hll_tests;
#[cfg(test)]
#[path = "audit/mutant_tests.rs"]
mod mutant_tests;
#[cfg(test)]
#[path = "audit/tests.rs"]
mod tests;
