//! `DdSketch`: Masson, Rim and Lee's DDSketch (C. Masson, J. E. Rim and
//! H. K. Lee, "DDSketch: a fast and fully-mergeable quantile sketch with
//! relative-error guarantees", PVLDB 12(12), 2019), with the logarithmic
//! mapping of the `ddsketch` package (Datadog, Apache-2.0) and dense stores,
//! for a quantile and a tail mean within the relative accuracy `relative_accuracy` of the
//! values themselves.
//!
//! **The mapping.** With `g = 2 relative_accuracy / (1 - relative_accuracy)` and
//! `gamma = 1 + g = (1 + relative_accuracy) / (1 - relative_accuracy)`, the multiplier is
//! `mu = ln 2 / ln(1 + g)` and a value `x > 0` goes to the bucket
//!
//! ```text
//! key(x)   = ceil(log2(x) mu)                 covering (gamma^(k-1), gamma^k]
//! value(k) = 2^(k / mu) 2 / (1 + gamma)       its representative
//! ```
//!
//! `value(k) / gamma^k = 1 - relative_accuracy` and `value(k) / gamma^(k-1) = 1 + relative_accuracy`,
//! so `|value(key(x)) - x| <= relative_accuracy x` for every `x` in the bucket. A value
//! below `-m` goes to a second store by `key(-x)`, read as `-value(k)`, and
//! one within `m = f64::MIN_POSITIVE gamma` of 0 to a count of its own, read
//! as 0: so the buckets sort in value order. These are the package's rules,
//! its `LogarithmicMapping` with no offset and its `DDSketch.add`.
//!
//! **No math library decides a bucket.** `log2`, `ln(1 + g)` and `2^y` are
//! computed here from their series in plain arithmetic (`ln m = 2 atanh s`
//! with `s = (m - 1)/(m + 1)` on a mantissa in `[sqrt(1/2), sqrt(2))`, and
//! `2^f = exp(f ln 2)` on `f` in `[0, 1)`), each within a few ulps of the
//! correctly rounded result (4 at most, measured against the platform's), so a bucket's key and its representative are
//! the same bits on every OS. A key differs from the package's only for a
//! value within a few ulps of a bucket's edge, where the package's own key
//! depends on the platform's `log`. Band-bounded collapse uses `libm::log` in
//! its Bernoulli-KL divergence so the discrete bucket-collapse threshold
//! agrees to the bit across platforms.
//!
//! **Weights.** A row of positive weight `w` adds `w` to its bucket; a row of
//! weight 0, or one that is not a positive finite number, or a value that
//! is not finite, is not seen. A windowed sketch takes a row out again by
//! subtracting its weight from its bucket and counting the bucket's rows,
//! so a bucket whose rows have all left holds exactly 0 and is dropped from
//! the ends.
//!
//! **Size.** Each store keeps its live buckets alone, sparse: a 32-bit key
//! and an `f64` weight each (and a `u32` row count under a window), 12 or
//! 16 bytes. The buckets are the data's distinct ones, at most its
//! log-range over `ln gamma` (about 1,470 a store for values spanning
//! `10^-5` to `10^5` at the default `relative_accuracy`), never the stream's length; the
//! range finite doubles span is about `744 / relative_accuracy` keys a store, so the
//! bound is the data's, checked as the rows go in.
//!
//! **At a cap: the paper's collapse** (section 2.3, the bounded form; the
//! package's collapsing-lowest stores). Where its owner's cap leaves room
//! for no more buckets, a store merges its lowest two buckets, the
//! smallest magnitudes, into the higher, and from then on a key below that
//! one, its *floor*, goes to the floor's bucket ([`Store::collapse_lowest`]).
//! The weights are kept, so every rank is exact still; a bucket above the
//! floor holds only its own values, so a quantile read from it keeps its
//! relative accuracy, while the floor's bucket holds values of any smaller
//! magnitude, read at its representative, and no accuracy is stated for a
//! quantile read from it or a tail that takes in any of its weight: the
//! read says so ([`DdSketch::reads`]). A window's row leaving takes its
//! weight from the bucket its key goes to now; once the floor's bucket has
//! no row left, no row below the floor is held, and the floor goes.

use serde::{Deserialize, Serialize};

/// The default relative accuracy, `tanh(1/128)`: `gamma = e^(1/64)`, 64
/// buckets to a factor of `e`, so `|value(key(x)) - x| <= 0.78% x`. The one
/// definition: `ewm_quantile`'s, which the bank's default reads, and the
/// value the Python builder takes from here rather than computing
/// `math.tanh` with the platform's library (the literal here was 1.94e-12
/// above `tanh(1/128)`; review 584, M21-11).
pub const DDSKETCH_RELATIVE_ACCURACY: f64 = crate::EW_QUANTILE_ALPHA;

/// The smallest `relative_accuracy` taken: below it a key past `2^29` in magnitude
/// would not fit the 32 bits a window's ring keeps a key in.
pub const DDSKETCH_MIN_RELATIVE_ACCURACY: f64 = 1e-6;

const SQRT_HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// `ln m` for `m` in `[sqrt(1/2), sqrt(2)]`: `2 atanh s`, `s = (m-1)/(m+1)`,
/// `|s| <= 0.1716`, so `s^2 <= 0.0295` and 15 terms pass the last bit.
fn ln_near_one(m: f64) -> f64 {
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    let mut k = 1.0;
    for _ in 0..15 {
        sum += term / k;
        term *= s2;
        k += 2.0;
    }
    2.0 * sum
}

/// `x = m 2^e` with `m` in `[sqrt(1/2), sqrt(2))`, for a positive finite
/// `x`, subnormal ones included.
fn split(x: f64) -> (f64, i32) {
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * 18_014_398_509_481_984.0, -54) // 2^54
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= std::f64::consts::SQRT_2 {
        (m / 2.0, e + 1 + shift)
    } else {
        (m, e + shift)
    }
}

/// `log2 x` for a positive finite `x`, in plain arithmetic.
pub fn log2(x: f64) -> f64 {
    let (m, e) = split(x);
    debug_assert!(m >= SQRT_HALF);
    f64::from(e) + ln_near_one(m) * std::f64::consts::LOG2_E
}

/// `ln(1 + g)` for `g > 0`, in plain arithmetic.
pub fn ln_1p(g: f64) -> f64 {
    if g <= 0.4 {
        // `2 atanh(g / (2 + g))`, the argument at most 1/6, without the
        // rounding of forming `1 + g`.
        let s = g / (2.0 + g);
        let s2 = s * s;
        let mut term = s;
        let mut sum = 0.0;
        let mut k = 1.0;
        for _ in 0..20 {
            sum += term / k;
            term *= s2;
            k += 2.0;
        }
        2.0 * sum
    } else {
        log2(1.0 + g) * std::f64::consts::LN_2
    }
}

/// `2^y` for a finite `y`, in plain arithmetic: `2^f` from the series of
/// `exp(f ln 2)`, `f` in `[0, 1)`, then scaled by `2^n` exactly (in two
/// steps where `2^n` alone would leave the doubles).
pub fn exp2(y: f64) -> f64 {
    let n = y.floor();
    let t = (y - n) * std::f64::consts::LN_2;
    // Horner's form, from the 22nd term in (`0.7^22 / 22!` is under 1e-24).
    let mut sum = 1.0;
    for k in (1..=22).rev() {
        sum = 1.0 + sum * t / f64::from(k);
    }
    let pow = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    let n = n.clamp(-2_100.0, 2_100.0) as i32;
    match n {
        -1022..=1023 => sum * pow(n),
        _ if n > 1023 => sum * pow(1023) * pow((n - 1023).min(1023)),
        _ => sum * pow(-1022) * pow((n + 1022).max(-1022)),
    }
}

/// The logarithmic mapping of a relative accuracy (the module's).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mapping {
    relative_accuracy: f64,
    gamma: f64,
    /// `ln 2 / ln gamma`.
    multiplier: f64,
    /// `f64::MIN_POSITIVE gamma`: a magnitude at or below it counts as 0.
    min_possible: f64,
}

impl Mapping {
    pub fn new(relative_accuracy: f64) -> Result<Self, String> {
        if !(DDSKETCH_MIN_RELATIVE_ACCURACY..1.0).contains(&relative_accuracy) {
            return Err(format!(
                "DdSketch: relative_accuracy must be at least {DDSKETCH_MIN_RELATIVE_ACCURACY} and below 1, but it is \
                 {relative_accuracy}. A relative_accuracy of 0.01 reads every quantile within \
                 1% of a value in its bucket. Give a value in that range, or leave relative_accuracy out \
                 for tanh(1/128), about 0.0078."
            ));
        }
        let g = 2.0 * relative_accuracy / (1.0 - relative_accuracy);
        let gamma = 1.0 + g;
        Ok(Self {
            relative_accuracy,
            gamma,
            multiplier: std::f64::consts::LN_2 / ln_1p(g),
            min_possible: f64::MIN_POSITIVE * gamma,
        })
    }

    pub fn relative_accuracy(&self) -> f64 {
        self.relative_accuracy
    }

    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// `ln 2 / ln gamma`, the multiplier [`Self::key`] and [`Self::value`]
    /// read: from the crate's own `ln_1p`, the same bits on every OS.
    pub fn multiplier(&self) -> f64 {
        self.multiplier
    }

    /// The bucket of a magnitude above [`Self::min_possible`].
    pub fn key(&self, x: f64) -> i32 {
        (log2(x) * self.multiplier).ceil() as i32
    }

    /// The representative of bucket `k`.
    pub fn value(&self, k: i32) -> f64 {
        exp2(f64::from(k) / self.multiplier) * (2.0 / (1.0 + self.gamma))
    }

    pub fn min_possible(&self) -> f64 {
        self.min_possible
    }

    /// The representative a sketch reads for a finite value `x`: its
    /// bucket's, signed, or 0 within [`Self::min_possible`] of 0.
    pub fn value_of(&self, x: f64) -> f64 {
        match Slot::of(self, x) {
            Slot::Pos(k) => self.value(k),
            Slot::Neg(k) => -self.value(k),
            Slot::Zero => 0.0,
        }
    }

    /// Whether a restored mapping is the one its `relative_accuracy` gives.
    pub fn is_own(&self) -> bool {
        Self::new(self.relative_accuracy).is_ok_and(|m| {
            m.gamma.to_bits() == self.gamma.to_bits()
                && m.multiplier.to_bits() == self.multiplier.to_bits()
                && m.min_possible.to_bits() == self.min_possible.to_bits()
        })
    }
}

/// Sentinel for an absent `floor` or `ceiling` bound in [`Store`].
/// Every valid DDSketch key satisfies `|k| < 2^29` (`relative_accuracy >= 1e-6`),
/// so `i32::MIN` is never a live bucket key. Packing both bounds into two `i32`
/// fields keeps `size_of::<Store>()` unchanged at 104 bytes.
const NO_BOUND: i32 = i32::MIN;

#[inline]
const fn no_bound() -> i32 {
    NO_BOUND
}

#[inline]
const fn is_no_bound(k: &i32) -> bool {
    *k == NO_BOUND
}

#[inline]
const fn opt_of_bound(k: i32) -> Option<i32> {
    if k == NO_BOUND { None } else { Some(k) }
}

mod opt_bound {
    use serde::{Deserialize, Deserializer, Serializer};

    use super::{NO_BOUND, opt_of_bound};

    pub fn serialize<S: Serializer>(k: &i32, s: S) -> Result<S::Ok, S::Error> {
        match opt_of_bound(*k) {
            Some(v) => s.serialize_some(&v),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<i32, D::Error> {
        match Option::<i32>::deserialize(d)? {
            None => Ok(NO_BOUND),
            Some(v) if v == NO_BOUND => Err(serde::de::Error::custom("invalid DDSketch bound key")),
            Some(v) => Ok(v),
        }
    }
}

/// Bernoulli Kullback-Leibler divergence `D_KL(q || p)` via pure-Rust `libm`:
/// the Sanov large-deviations rate for an empirical tail/center mass `q`
/// crossing a requested quantile probability `p`.
#[inline]
fn kl_bernoulli(q: f64, p: f64) -> f64 {
    let mut d = 0.0;
    if q > 0.0 {
        d += q * libm::log(q / p);
    }
    if q < 1.0 {
        d += (1.0 - q) * libm::log((1.0 - q) / (1.0 - p));
    }
    d.max(0.0)
}

/// One sign's live buckets, ascending by key: a key, a weight and, under a
/// window, a count of rows each. A bucket whose rows have all left is
/// removed, so the store holds only the buckets the rows occupy: sparse, as
/// the data's distinct buckets, not the range between its smallest and
/// largest magnitude (two values `1e-80` apart in scale are two buckets).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Store {
    keys: Vec<i32>,
    w: Vec<f64>,
    /// The rows a bucket holds: under a window only, else empty.
    n: Vec<u32>,
    /// Each bucket's representative, `Mapping::value` of its key: worked
    /// out once, as the bucket is made, so a read walks no series. Not
    /// state: [`DdSketch::refill`] works them out again after a load.
    #[serde(skip)]
    reps: Vec<f64>,
    /// The collapsed bucket's key, where the store has collapsed: a key
    /// below it goes to its bucket, which is the store's lowest
    /// ([`Self::collapse_lowest`]). Not written while none.
    #[serde(
        default = "no_bound",
        skip_serializing_if = "is_no_bound",
        with = "opt_bound"
    )]
    floor: i32,
    /// The upper collapsed bucket's key, where the store has collapsed its
    /// extreme tail: a key above it goes to its bucket, which is the store's
    /// highest ([`Self::collapse_highest`]). Not written while none.
    #[serde(
        default = "no_bound",
        skip_serializing_if = "is_no_bound",
        with = "opt_bound"
    )]
    ceiling: i32,
}

impl Default for Store {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            w: Vec::new(),
            n: Vec::new(),
            reps: Vec::new(),
            floor: NO_BOUND,
            ceiling: NO_BOUND,
        }
    }
}

impl Store {
    /// The key a value of key `k` is held under: its own, clamped to the
    /// floor below and the ceiling above where either has collapsed.
    fn held_key(&self, k: i32) -> i32 {
        let k = if self.floor == NO_BOUND {
            k
        } else {
            k.max(self.floor)
        };
        if self.ceiling == NO_BOUND {
            k
        } else {
            k.min(self.ceiling)
        }
    }

    /// The collapsed bucket's key, where the store has collapsed.
    pub fn floor(&self) -> Option<i32> {
        opt_of_bound(self.floor)
    }

    /// The upper collapsed bucket's key, where the store has collapsed its tail.
    pub fn ceiling(&self) -> Option<i32> {
        opt_of_bound(self.ceiling)
    }

    /// Merge the lowest two buckets into the higher, which becomes the
    /// floor: one bucket fewer, every weight kept. `false`, and nothing
    /// done, with fewer than two buckets.
    pub fn collapse_lowest(&mut self) -> bool {
        if self.keys.len() < 2 {
            return false;
        }
        let w = self.w.remove(0);
        self.w[0] += w;
        if !self.n.is_empty() {
            let n = self.n.remove(0);
            self.n[0] += n;
        }
        self.keys.remove(0);
        self.reps.remove(0);
        self.floor = self.keys[0];
        true
    }

    /// Merge the highest two buckets into the lower, which becomes the
    /// ceiling: one bucket fewer, every weight kept. `false`, and nothing
    /// done, with fewer than two buckets.
    pub fn collapse_highest(&mut self) -> bool {
        let len = self.keys.len();
        if len < 2 {
            return false;
        }
        let w = self.w.pop().unwrap();
        self.w[len - 2] += w;
        if !self.n.is_empty() {
            let n = self.n.pop().unwrap();
            self.n[len - 2] += n;
        }
        self.keys.pop();
        self.reps.pop();
        self.ceiling = self.keys[len - 2];
        true
    }

    /// A collapsed bound goes where its bucket has: no value past it is held.
    fn settle_floor(&mut self) {
        if self.floor != NO_BOUND && self.keys.first().copied() != Some(self.floor) {
            self.floor = NO_BOUND;
        }
        if self.ceiling != NO_BOUND && self.keys.last().copied() != Some(self.ceiling) {
            self.ceiling = NO_BOUND;
        }
    }

    /// The live buckets held.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The bytes a bucket holds: its key and weight, a count under a
    /// window, and the representative a read takes, which is not state but
    /// is memory held as long as the bucket (review 584, M21-12: at the
    /// 256 KB cap an unwindowed target held about 21,000 buckets and
    /// 170 KB the count never saw).
    pub fn bucket_bytes(counted: bool) -> u64 {
        if counted { 24 } else { 20 }
    }

    /// The bytes the buckets take.
    pub fn bytes(&self, counted: bool) -> u64 {
        self.keys.len() as u64 * Self::bucket_bytes(counted)
    }

    /// The buckets the store would hold with key `k` in it.
    pub fn len_with(&self, k: i32) -> usize {
        let k = self.held_key(k);
        self.keys.len() + usize::from(self.keys.binary_search(&k).is_err())
    }

    /// Add `w` to bucket `k`, making it where it is not held.
    pub fn add(&mut self, map: &Mapping, k: i32, w: f64, counted: bool) {
        let k = self.held_key(k);
        let i = match self.keys.binary_search(&k) {
            Ok(i) => i,
            Err(i) => {
                self.keys.insert(i, k);
                self.reps.insert(i, map.value(k));
                self.w.insert(i, 0.0);
                if counted {
                    self.n.insert(i, 0);
                }
                i
            }
        };
        self.w[i] += w;
        if counted {
            self.n[i] += 1;
        }
    }

    /// Take a row of weight `w` out of bucket `k` (a windowed store): the
    /// last row out removes the bucket, so it holds exactly nothing.
    pub fn remove(&mut self, k: i32, w: f64) {
        let Ok(i) = self.keys.binary_search(&self.held_key(k)) else {
            return;
        };
        self.n[i] -= 1;
        if self.n[i] == 0 {
            self.keys.remove(i);
            self.reps.remove(i);
            self.w.remove(i);
            self.n.remove(i);
            self.settle_floor();
        } else {
            // The rest of the bucket's rows keep a positive weight; a
            // subtraction's rounding could leave a hair under 0, which is 0.
            self.w[i] = (self.w[i] - w).max(0.0);
        }
    }

    /// The buckets as `(key, weight)`, ascending by key, empty ones skipped.
    pub fn buckets(&self) -> impl DoubleEndedIterator<Item = (i32, f64)> + '_ {
        self.keys
            .iter()
            .zip(&self.w)
            .filter(|(_, w)| **w > 0.0)
            .map(|(&k, &w)| (k, w))
    }

    /// The buckets as `(representative, weight)`, ascending by key, empty
    /// ones skipped.
    /// The buckets as `(representative, weight, collapsed)`, ascending by
    /// key, empty ones skipped: `collapsed` for the floor's or ceiling's bucket.
    fn reps_and_weights(&self) -> impl DoubleEndedIterator<Item = (f64, f64, bool)> + '_ {
        debug_assert_eq!(self.reps.len(), self.keys.len());
        // Keys ascend, so only the first bucket can be the floor's and only the
        // last can be the ceiling's: each bucket is marked by its place.
        let floor_at = match (opt_of_bound(self.floor), self.keys.first()) {
            (Some(f), Some(&k)) if f == k => 0,
            _ => usize::MAX,
        };
        let ceil_at = match (opt_of_bound(self.ceiling), self.keys.last()) {
            (Some(c), Some(&k)) if c == k => self.keys.len() - 1,
            _ => usize::MAX,
        };
        self.reps
            .iter()
            .zip(&self.w)
            .enumerate()
            .filter(|(_, (_, w))| **w > 0.0)
            .map(move |(i, (&r, &w))| (r, w, i == floor_at || i == ceil_at))
    }

    /// The buckets as `(representative, weight)`, ascending by key, empty
    /// ones skipped: [`Self::reps_and_weights`] for a store with no floor or
    /// ceiling, whose buckets none of them are collapsed, read without their keys.
    fn reps_and_weights_whole(&self) -> impl DoubleEndedIterator<Item = (f64, f64)> + '_ {
        debug_assert!(self.floor == NO_BOUND && self.ceiling == NO_BOUND);
        self.reps
            .iter()
            .zip(&self.w)
            .filter(|(_, w)| **w > 0.0)
            .map(|(&r, &w)| (r, w))
    }

    /// Every bucket's weight times `f` in `(0, 1)`, one rounding each; a
    /// bucket whose weight underflows to 0 is removed (a store without a
    /// window, which holds no row counts).
    fn scale(&mut self, f: f64) {
        for w in &mut self.w {
            *w *= f;
        }
        if self.w.contains(&0.0) {
            let mut i = 0;
            while i < self.w.len() {
                if self.w[i] == 0.0 {
                    self.keys.remove(i);
                    self.w.remove(i);
                    self.reps.remove(i);
                } else {
                    i += 1;
                }
            }
            self.settle_floor();
        }
    }

    /// Work each bucket's representative out again, as after a load.
    fn refill(&mut self, map: &Mapping) {
        self.reps = self.keys.iter().map(|&k| map.value(k)).collect();
    }

    /// Whether a restored store has the shape a sketch gives it: keys
    /// strictly ascending, a finite weight each, positive without a window,
    /// and under one a positive count each.
    fn has_shape(&self, counted: bool) -> bool {
        let counts = if counted {
            self.n.len() == self.keys.len() && self.n.iter().all(|&c| c > 0)
        } else {
            self.n.is_empty()
        };
        self.w.len() == self.keys.len()
            && counts
            && (self.floor == NO_BOUND || self.keys.first().copied() == Some(self.floor))
            && (self.ceiling == NO_BOUND || self.keys.last().copied() == Some(self.ceiling))
            && self.keys.iter().all(|&k| k != NO_BOUND)
            && self.keys.windows(2).all(|p| p[0] < p[1])
            && self
                .w
                .iter()
                .all(|w| w.is_finite() && (*w > 0.0 || (counted && *w == 0.0)))
    }
}

/// A DDSketch over one column: the two stores and the zero count (the
/// module's).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DdSketch {
    pos: Store,
    neg: Store,
    zero_w: f64,
    /// The rows in the zero count, under a window; else 0.
    zero_n: u64,
}

/// Where a value goes in a sketch: a store's key, or the zero count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Neg(i32),
    Zero,
    Pos(i32),
}

impl Slot {
    /// The slot of a finite value under `map`.
    pub fn of(map: &Mapping, x: f64) -> Slot {
        if x > map.min_possible {
            Slot::Pos(map.key(x))
        } else if x < -map.min_possible {
            Slot::Neg(map.key(-x))
        } else {
            Slot::Zero
        }
    }

    /// The 32 bits a window's ring keeps a slot in: the key times 4 and a
    /// tag (keys are under `2^29` in magnitude at `relative_accuracy >= 1e-6`), and
    /// [`Slot::ABSENT`] for a row without the value.
    pub fn code(self) -> i32 {
        match self {
            Slot::Pos(k) => k << 2,
            Slot::Neg(k) => (k << 2) | 1,
            Slot::Zero => 2,
        }
    }

    /// A row the column was absent from.
    pub const ABSENT: i32 = 3;

    /// The slot a [`Slot::code`] names, `None` for [`Slot::ABSENT`].
    pub fn decode(code: i32) -> Option<Slot> {
        match code & 3 {
            0 => Some(Slot::Pos(code >> 2)),
            1 => Some(Slot::Neg(code >> 2)),
            2 => Some(Slot::Zero),
            _ => None,
        }
    }
}

impl DdSketch {
    /// The total weight, summed in value order (the negative store from
    /// its largest magnitude, the zero count, the positive store up).
    pub fn weight(&self) -> f64 {
        let mut total = 0.0;
        for (_, w) in self.neg.buckets().rev() {
            total += w;
        }
        total += self.zero_w;
        for (_, w) in self.pos.buckets() {
            total += w;
        }
        total
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty() && self.neg.is_empty() && self.zero_w == 0.0
    }

    pub fn positive(&self) -> &Store {
        &self.pos
    }

    pub fn negative(&self) -> &Store {
        &self.neg
    }

    pub fn zero_weight(&self) -> f64 {
        self.zero_w
    }

    /// The slot a value of `slot` is held in: its own, or a collapsed
    /// store's floor where its key is below it.
    pub fn held(&self, slot: Slot) -> Slot {
        match slot {
            Slot::Pos(k) => Slot::Pos(self.pos.held_key(k)),
            Slot::Neg(k) => Slot::Neg(self.neg.held_key(k)),
            Slot::Zero => Slot::Zero,
        }
    }

    /// Whether either store has collapsed.
    pub fn collapsed(&self) -> bool {
        self.pos.floor != NO_BOUND
            || self.pos.ceiling != NO_BOUND
            || self.neg.floor != NO_BOUND
            || self.neg.ceiling != NO_BOUND
    }

    /// Collapse the store with more buckets once ([`Store::collapse_lowest`];
    /// the positive one where they hold as many): `false`, and nothing done,
    /// where neither holds two.
    pub fn collapse_once(&mut self) -> bool {
        if self.neg.len() > self.pos.len() {
            self.neg.collapse_lowest()
        } else {
            self.pos.collapse_lowest() || self.neg.collapse_lowest()
        }
    }

    /// Collapse one extreme bucket pair, preferring pairs strictly outside the
    /// requested quantile bands `[p_lo_outer, p_lo_inner]` and
    /// `[p_hi_inner, p_hi_outer]` with the largest Bernoulli KL-divergence
    /// (Sanov large-deviations rate) to the nearest requested quantile.
    /// Equalizing `D_KL` prevents thin extreme tails from collapsing close to
    /// `p_lo_outer` / `p_hi_outer` while large center gaps still have orders
    /// of magnitude more sampling headroom. Falls back to [`Self::collapse_once`]
    /// when no candidate merge sits strictly outside the requested bands.
    pub fn collapse_outside_band(
        &mut self,
        p_lo_outer: f64,
        p_lo_inner: f64,
        p_hi_inner: f64,
        p_hi_outer: f64,
    ) -> bool {
        const BOUND_GUARD: f64 = 1.0 - 1.0e-9;
        let neg_w: f64 = self.neg.w.iter().copied().sum();
        let pos_w: f64 = self.pos.w.iter().copied().sum();
        let total = neg_w + self.zero_w + pos_w;
        if !(total > 0.0 && total.is_finite()) {
            return self.collapse_once();
        }
        let inv_total = 1.0 / total;
        let safety = |cum_lo: f64, cum_hi: f64| -> Option<f64> {
            let a = (cum_lo * inv_total).clamp(0.0, 1.0);
            let b = (cum_hi * inv_total).clamp(0.0, 1.0);
            // Strictly in the lower outer tail [0, p_lo_outer).
            if p_lo_outer > 0.0 && p_lo_outer < 1.0 && b < p_lo_outer * BOUND_GUARD {
                return Some(kl_bernoulli(b, p_lo_outer));
            }
            // Strictly in the upper outer tail (p_hi_outer, 1].
            let hi_room = 1.0 - p_hi_outer;
            if p_hi_outer > 0.0 && hi_room > 0.0 && (1.0 - a) < hi_room * BOUND_GUARD {
                return Some(kl_bernoulli(a, p_hi_outer));
            }
            // Strictly in the unqueried center gap (p_lo_inner, p_hi_inner).
            if p_lo_inner > 0.0 && p_hi_inner < 1.0 && a > p_lo_inner && b < p_hi_inner {
                let d_lo = kl_bernoulli(a, p_lo_inner);
                let d_hi = kl_bernoulli(b, p_hi_inner);
                let d = d_lo.min(d_hi);
                if d > 0.0 {
                    return Some(d);
                }
            }
            None
        };
        #[derive(Clone, Copy)]
        enum End {
            PosHigh,
            NegHigh,
            PosLow,
            NegLow,
        }
        let mut best: Option<(f64, End)> = None;
        let mut consider = |end: End, s: Option<f64>| {
            if let Some(v) = s
                && best.is_none_or(|(bv, _)| v > bv)
            {
                best = Some((v, end));
            }
        };
        let n_pos = self.pos.len();
        if n_pos >= 2 {
            let m_hi = self.pos.w[n_pos - 2] + self.pos.w[n_pos - 1];
            consider(End::PosHigh, safety(total - m_hi, total));
            let m_lo = self.pos.w[0] + self.pos.w[1];
            let base = neg_w + self.zero_w;
            consider(End::PosLow, safety(base, base + m_lo));
        }
        let n_neg = self.neg.len();
        if n_neg >= 2 {
            let m_hi = self.neg.w[n_neg - 2] + self.neg.w[n_neg - 1];
            consider(End::NegHigh, safety(0.0, m_hi));
            let m_lo = self.neg.w[0] + self.neg.w[1];
            consider(End::NegLow, safety(neg_w - m_lo, neg_w));
        }
        match best {
            Some((_, End::PosHigh)) => self.pos.collapse_highest(),
            Some((_, End::NegHigh)) => self.neg.collapse_highest(),
            Some((_, End::PosLow)) => self.pos.collapse_lowest(),
            Some((_, End::NegLow)) => self.neg.collapse_lowest(),
            None => self.collapse_once(),
        }
    }

    /// The buckets it holds with `slot` (if any) added once every store
    /// has collapsed as far as it can: one a store that holds any or takes
    /// the slot, and one more where the slot's key is above every one its
    /// store holds (unless capped by a ceiling).
    pub fn least_len_with(&self, slot: Option<Slot>) -> usize {
        let least = |st: &Store, k: Option<i32>| match (st.keys.last(), k) {
            (None, None) => 0,
            (None, Some(_)) => 1,
            (Some(_), None) => 1,
            (Some(&top), Some(k)) => 1 + usize::from(st.ceiling == NO_BOUND && k > top),
        };
        let (p, n) = match slot {
            Some(Slot::Pos(k)) => (Some(k), None),
            Some(Slot::Neg(k)) => (None, Some(k)),
            Some(Slot::Zero) | None => (None, None),
        };
        least(&self.pos, p) + least(&self.neg, n)
    }

    /// An empty sketch that collapses as this one has: its stores' bounds
    /// and no rows, for a window's sums taken again from its ring; the
    /// bounds that no row then reaches go ([`Self::settle_floors`]).
    pub fn emptied(&self) -> Self {
        let mut out = Self::default();
        out.pos.floor = self.pos.floor;
        out.pos.ceiling = self.pos.ceiling;
        out.neg.floor = self.neg.floor;
        out.neg.ceiling = self.neg.ceiling;
        out
    }

    /// Drop each floor whose bucket holds no row.
    pub fn settle_floors(&mut self) {
        self.pos.settle_floor();
        self.neg.settle_floor();
    }

    /// The buckets it would hold, both stores, with `slot` added.
    pub fn len_with(&self, slot: Slot) -> usize {
        match slot {
            Slot::Pos(k) => self.pos.len_with(k) + self.neg.len(),
            Slot::Neg(k) => self.neg.len_with(k) + self.pos.len(),
            Slot::Zero => self.pos.len() + self.neg.len(),
        }
    }

    pub fn buckets_len(&self) -> usize {
        self.pos.len() + self.neg.len()
    }

    /// Construct a sketch directly from exact merged bucket vectors and floors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_merged_parts(
        map: &Mapping,
        pos_keys: Vec<i32>,
        pos_w: Vec<f64>,
        pos_floor: Option<i32>,
        neg_keys: Vec<i32>,
        neg_w: Vec<f64>,
        neg_floor: Option<i32>,
        zero_w: f64,
    ) -> Self {
        let mut out = Self {
            pos: Store {
                keys: pos_keys,
                w: pos_w,
                n: Vec::new(),
                reps: Vec::new(),
                floor: pos_floor.unwrap_or(NO_BOUND),
                ceiling: NO_BOUND,
            },
            neg: Store {
                keys: neg_keys,
                w: neg_w,
                n: Vec::new(),
                reps: Vec::new(),
                floor: neg_floor.unwrap_or(NO_BOUND),
                ceiling: NO_BOUND,
            },
            zero_w,
            zero_n: 0,
        };
        out.refill(map);
        out
    }

    /// A row of weight `w > 0` in `slot`; `counted` under a window.
    pub fn add(&mut self, map: &Mapping, slot: Slot, w: f64, counted: bool) {
        match slot {
            Slot::Pos(k) => self.pos.add(map, k, w, counted),
            Slot::Neg(k) => self.neg.add(map, k, w, counted),
            Slot::Zero => {
                self.zero_w += w;
                if counted {
                    self.zero_n += 1;
                }
            }
        }
    }

    /// The weight `slot` holds: its bucket's, or the zero count's; 0 where
    /// no bucket is held.
    pub fn weight_at(&self, slot: Slot) -> f64 {
        let of = |st: &Store, k: i32| {
            st.keys
                .binary_search(&st.held_key(k))
                .map_or(0.0, |i| st.w[i])
        };
        match slot {
            Slot::Pos(k) => of(&self.pos, k),
            Slot::Neg(k) => of(&self.neg, k),
            Slot::Zero => self.zero_w,
        }
    }

    /// The rows `slot` holds under a window: its bucket's count, or the
    /// zero count's; 0 where no bucket is held.
    pub fn rows_at(&self, slot: Slot) -> u64 {
        let of = |st: &Store, k: i32| {
            st.keys
                .binary_search(&st.held_key(k))
                .ok()
                .and_then(|i| st.n.get(i))
                .map_or(0, |&n| u64::from(n))
        };
        match slot {
            Slot::Pos(k) => of(&self.pos, k),
            Slot::Neg(k) => of(&self.neg, k),
            Slot::Zero => self.zero_n,
        }
    }

    /// Take a row of weight `w` out of `slot` (a windowed sketch).
    pub fn remove(&mut self, slot: Slot, w: f64) {
        match slot {
            Slot::Pos(k) => self.pos.remove(k, w),
            Slot::Neg(k) => self.neg.remove(k, w),
            Slot::Zero => {
                self.zero_n -= 1;
                self.zero_w = if self.zero_n == 0 {
                    0.0
                } else {
                    (self.zero_w - w).max(0.0)
                };
            }
        }
    }

    /// The buckets in value order as `(representative, weight)`.
    /// The buckets in value order as `(representative, weight,
    /// collapsed)`.
    fn ascending(&self) -> impl Iterator<Item = (f64, f64, bool)> + '_ {
        let neg = self
            .neg
            .reps_and_weights()
            .rev()
            .map(|(r, w, c)| (-r, w, c));
        let zero = (self.zero_w > 0.0).then_some((0.0, self.zero_w, false));
        neg.chain(zero).chain(self.pos.reps_and_weights())
    }

    /// The buckets from the largest value down.
    fn descending(&self) -> impl Iterator<Item = (f64, f64, bool)> + '_ {
        let zero = (self.zero_w > 0.0).then_some((0.0, self.zero_w, false));
        let neg = self.neg.reps_and_weights().map(|(r, w, c)| (-r, w, c));
        self.pos.reps_and_weights().rev().chain(zero).chain(neg)
    }

    /// [`Self::ascending`] for a sketch that never collapsed, without the
    /// mark no bucket carries.
    fn ascending_whole(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let neg = self
            .neg
            .reps_and_weights_whole()
            .rev()
            .map(|(r, w)| (-r, w));
        let zero = (self.zero_w > 0.0).then_some((0.0, self.zero_w));
        neg.chain(zero).chain(self.pos.reps_and_weights_whole())
    }

    /// [`Self::descending`] for a sketch that never collapsed.
    fn descending_whole(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let zero = (self.zero_w > 0.0).then_some((0.0, self.zero_w));
        let neg = self.neg.reps_and_weights_whole().map(|(r, w)| (-r, w));
        self.pos
            .reps_and_weights_whole()
            .rev()
            .chain(zero)
            .chain(neg)
    }

    /// Decay the sketch by `f` in `(0, 1)`: every bucket's weight and the
    /// zero count times `f`, each rounded once (the decayed form; a windowed
    /// sketch takes no decay).
    pub fn decay(&mut self, f: f64) {
        self.pos.scale(f);
        self.neg.scale(f);
        self.zero_w *= f;
    }

    /// Work every bucket's representative out again from `map`: after a
    /// load, which keeps the keys and weights alone.
    pub fn refill(&mut self, map: &Mapping) {
        self.pos.refill(map);
        self.neg.refill(map);
    }

    /// The quantile and the tail mean at each of `levels` (each in (0, 1);
    /// 0.5, the median, reads the upper by convention), `None` while the
    /// sketch is empty: the module's reads.
    ///
    /// The quantile at `p` is the representative of the first bucket, in
    /// value order, whose cumulative weight reaches `p W`. The tail is the
    /// lower one below 0.5, the mass `m = p W` from the smallest value,
    /// and the upper one above it, `m = (1 - p) W` from the largest; its
    /// mean takes every bucket wholly inside it and, of the bucket it ends
    /// in, only the weight it still needs:
    ///
    /// ```text
    /// ES = (sum_{k<j} c_k r_k + (m - C_{j-1}) r_j) / m
    /// ```
    ///
    /// In a collapsed sketch a quantile read from the floor's bucket is NaN,
    /// and so is a tail mean whose tail takes in any of its weight: the
    /// bucket holds values of every smaller magnitude, so neither is within
    /// any stated accuracy (the module's collapse).
    pub fn reads(&self, levels: &[f64]) -> Vec<Option<(f64, f64)>> {
        if self.is_empty() {
            return vec![None; levels.len()];
        }
        let total = self.weight();
        // A sketch that never collapsed has no bucket to mark, so its walks
        // read no key and carry no mark: every read is the one below with
        // each mark false, to the bit, at a fifth of the instructions less
        // a row (`ddsketch`'s instruction-count case).
        if !self.collapsed() {
            return levels
                .iter()
                .map(|&p| {
                    let (q, es_lower) = Self::walk_whole(self.ascending_whole(), p * total);
                    let es = if p < 0.5 {
                        es_lower
                    } else {
                        Self::walk_whole(self.descending_whole(), (1.0 - p) * total).1
                    };
                    Some((q, es))
                })
                .collect();
        }
        let stated = |(v, collapsed): (f64, bool)| if collapsed { f64::NAN } else { v };
        levels
            .iter()
            .map(|&p| {
                let lower = p < 0.5;
                let (q, es_lower, end, any) = Self::walk(self.ascending(), p * total);
                let es = if lower {
                    (es_lower, any)
                } else {
                    let (_, es, _, any) = Self::walk(self.descending(), (1.0 - p) * total);
                    (es, any)
                };
                Some((stated((q, end)), stated(es)))
            })
            .collect()
    }

    /// Walk `buckets` until their weight reaches `m`: the bucket it ends in
    /// and the mean of the first `m` of weight, the end bucket's in part;
    /// whether the end bucket is a collapsed one, and whether any it took
    /// weight from is.
    /// [`Self::walk`] over buckets none of which is collapsed.
    fn walk_whole(buckets: impl Iterator<Item = (f64, f64)>, m: f64) -> (f64, f64) {
        let (mut before, mut sum, mut last) = (0.0, 0.0, 0.0);
        for (r, c) in buckets {
            last = r;
            if before + c >= m {
                return (r, (sum + (m - before) * r) / m);
            }
            before += c;
            sum += c * r;
        }
        (last, sum / before)
    }

    fn walk(buckets: impl Iterator<Item = (f64, f64, bool)>, m: f64) -> (f64, f64, bool, bool) {
        let (mut before, mut sum, mut last, mut any) = (0.0, 0.0, (0.0, false), false);
        for (r, c, collapsed) in buckets {
            last = (r, collapsed);
            any |= collapsed;
            if before + c >= m {
                return (r, (sum + (m - before) * r) / m, collapsed, any);
            }
            before += c;
            sum += c * r;
        }
        (last.0, sum / before, last.1, any)
    }

    /// Back to no rows.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The bytes it takes beside its own fields.
    pub fn heap_bytes(&self, counted: bool) -> u64 {
        self.pos.bytes(counted) + self.neg.bytes(counted)
    }

    /// Whether a restored sketch has the shape `add` and `remove` give it.
    pub fn has_shape(&self, counted: bool) -> bool {
        self.pos.has_shape(counted)
            && self.neg.has_shape(counted)
            && self.zero_w.is_finite()
            && self.zero_w >= 0.0
            && (counted || self.zero_n == 0)
            && (!counted || self.zero_n > 0 || self.zero_w == 0.0)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod arithmetic_tests;

#[cfg(test)]
mod collapse_edge_tests;

#[cfg(test)]
mod collapse_tests;

#[cfg(test)]
mod read_tests;

#[cfg(test)]
mod store_tests;
