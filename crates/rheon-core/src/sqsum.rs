//! A sum of squared weights kept at a power of two of its own: `Q = q ·
//! 4^s` (review 2026-11-23, REG-12).
//!
//! Kish's count `(Σw)² / Σw²` is the same at every scale of the weights,
//! but `w²` is not a double below `2^-537` (and is subnormal below
//! `2^-511`): at weights of `1e-200` every square was 0, so the count was
//! 0 for good. The sum is kept as `q` beside an exponent `s`, each row's
//! weight entering as `(w · 2^-s)²`. While the weights are near 1 the
//! exponent is 0 and every operation is the plain one, to the bit, and a
//! state writes no exponent, so its bytes are as before. Where a weight
//! taken to the sum's scale leaves `[2^-256, 2^256]` the scale moves to it
//! first, by an exact power of two: unless the sum then held is past the
//! doubles at the new scale, which makes the row's square too small beside
//! it to add anything.

/// `2^-256` and `2^256`: a weight at the sum's scale inside these squares
/// to a normal double with room to spare.
const LO: f64 = 8.636_168_555_094_445e-78;
const HI: f64 = 1.157_920_892_373_162e77;

/// `x · 2^n`, exactly where the result is a normal double: in steps of at
/// most `2^1000`, so no step leaves the doubles on its own.
pub(crate) fn ldexp(mut x: f64, mut n: i64) -> f64 {
    while n != 0 && x != 0.0 && x.is_finite() {
        let step = n.clamp(-1000, 1000);
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        n -= step;
    }
    x
}

/// The sum after a row: `λ² Q + w²`, `lam` the decay (1 for an undecayed
/// sum), `w` the row's weight at its own scale.
///
/// Every row of a model that keeps such a sum runs this, so the path of a
/// sum at its own scale 0 and a weight inside `[2^-256, 2^256]` (or 0,
/// which moves no scale either) is the plain operation, inlined
/// where it is called; [`add_scaled`] takes the rest, the same arithmetic
/// it ran before the split, to the bit.
#[inline]
pub(crate) fn add(q: &mut f64, s: &mut i32, lam: f64, w: f64) {
    // A positive double's bits order as its value does, so one unsigned
    // comparison of the bits tells `[LO, HI]`; 0 and a weight that is not
    // finite move no scale either, and `add_scaled` gives them the same sum.
    let in_range = w.to_bits().wrapping_sub(LO.to_bits()) <= HI.to_bits() - LO.to_bits();
    let held = lam * lam * *q;
    // A decay that takes the sum held below the normal doubles is taken by
    // the scale (`add_scaled`): a step of no weight across 538 half-lives
    // made `λ²` 0, and Kish's size, which no decay moves, absent (review
    // 2026-11-23, COV-4).
    if *s == 0 && (in_range || w == 0.0) && (held >= f64::MIN_POSITIVE || *q == 0.0) {
        *q = held + w * w;
    } else {
        add_scaled(q, s, lam, w);
    }
}

#[cfg(test)]
thread_local! {
    /// The calls of [`add_scaled`] on this thread: the rows [`add`]'s
    /// inlined path does not take.
    static SCALED_ADDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`add`] where the sum's scale is not 0 or the weight leaves the range
/// at it: rare, so out of line.
#[cold]
#[inline(never)]
fn add_scaled(q: &mut f64, s: &mut i32, lam: f64, w: f64) {
    #[cfg(test)]
    SCALED_ADDS.with(|c| c.set(c.get() + 1));
    let mut held = lam * lam * *q;
    // Where the decay would take the sum held below the normal doubles, the
    // scale takes the decay's power of two and the sum's own: `λ = f · 2^e`
    // and `q = g · 4^t`, `g` in `[1/2, 2)`, so `λ² · q · 4^s = (f² · g) ·
    // 4^(s + e + t)`, exactly, and the part kept is near 1. Only while the
    // weight the sum is of can still be a normal double, `Σw² ≤ (Σw)²`, so
    // to a scale of `2^-1022`: past it the weight itself is subnormal, and
    // the sum fades as before ([`count`] reads no size there).
    if *q > 0.0 && lam > 0.0 && lam.is_finite() && held < f64::MIN_POSITIVE {
        let (f, e) = crate::held_median::frexp(lam);
        let (_, eq) = crate::held_median::frexp(*q);
        let t = eq.div_euclid(2);
        let moved = i64::from(*s) + e + t;
        if moved >= MIN_DECAYED_SCALE && scale_fits_i64(moved) {
            held = f * f * ldexp(*q, -2 * t);
            *s = moved as i32;
        }
    }
    // A sum held at 0 is of no scale: the row starts it afresh, at scale 0,
    // as a fresh sum would. Kept at the old scale, a row far below it (a
    // weight of `1e-250` after one of `1e100` and a step of `λ = 0`) is 0
    // at `2^-s`, so it added nothing and moved no scale, and the sum stayed
    // `(0, s)`, its count absent, for good.
    if held == 0.0 {
        *s = 0;
    }
    let mut ws = ldexp(w, -i64::from(*s));
    // `ws` is infinite where a finite weight is past the doubles at this
    // scale (a weight of 1 at a scale of 2^-1073): the scale moves to the
    // weight's own, read from the weight, not from its scaled value.
    if w.is_finite() && ws != 0.0 && !(LO..=HI).contains(&ws) {
        let (_, e) = crate::held_median::frexp(w.abs());
        // Back to scale 0 where the weight is in range there and the sum
        // held is a double at it, so that after a gap or one tiny row the
        // sum returns to the plain form and `add`'s inlined path; else to
        // the weight's own exponent. Either is exact where the sum held is
        // a double at the new scale.
        let home = (LO..=HI).contains(&w.abs()) && ldexp(held, 2 * i64::from(*s)).is_finite();
        let (t, at) = if home {
            (-i64::from(*s), 0)
        } else {
            (e - i64::from(*s), e)
        };
        let moved = ldexp(held, -2 * t);
        if moved.is_finite() {
            held = moved;
            ws = ldexp(w, -at);
            *s += t as i32;
        } else {
            // The sum held is more than `2^512` times the row's square at
            // any scale both are doubles at: the row adds nothing.
            *q = held;
            return;
        }
    }
    *q = held + ws * ws;
}

/// [`add`], and the rounding it left out added to `lo`: the sum is then
/// `q + lo` to a rounding of `lo` a row, where `q` alone is the plain sum,
/// to the bit, that [`add`] keeps.
///
/// **Why.** A window without decay reads its own sum of squared weights as
/// the live sum less the boundary snapshot's, `Q − Q_u`. Each is rounded
/// to the live sum's scale, so the difference loses every digit of a window
/// far lighter than the history (a row of weight `1e8` gone from a window of
/// 40 unit rows leaves `1e16 + 39`, which is `1e16` in doubles). Kept as a
/// pair, `(Q − Q_u) + (lo − lo_u)` is the window's own sum to a rounding of
/// itself ([`window_q`]): the rows before the snapshot are in both pairs
/// alike, each row's square with its own rounding, so they cancel exactly,
/// and what is left is the window's rows' squares and the pair's error
/// since the snapshot, about `u·|lo|` a row.
///
/// The error of each add is Knuth's TwoSum, exact in binary floating point
/// whatever the order of the two terms. Under a decay (`lam` other than 1)
/// the pair is decayed as the sum is and no window reads it ([`window_q`]
/// reads it only at `f = 1`); where the scale moves, `lo` moves with it by
/// the same power of two.
///
/// Out of line: only a window without decay keeps a pair, and inlined
/// beside [`add`] at its callers it took [`add`]'s plain path out of line
/// with it, a call on every row of every model that keeps no pair (21
/// instructions a row of `ew_cov` on arm64).
#[cold]
#[inline(never)]
pub(crate) fn add_pair(q: &mut f64, s: &mut i32, lo: &mut f64, lam: f64, w: f64) {
    let (q0, s0) = (*q, *s);
    add(q, s, lam, w);
    if lam == 1.0 && *s == 0 && s0 == 0 {
        // `add`'s plain path: `q = q0 + w²`, or `q0` where the square adds
        // nothing at all beside it.
        let e = two_sum_err(q0, w * w, *q);
        if e.is_finite() {
            *lo += e;
        }
    } else {
        pair_moved(q0, s0, *q, *s, lo, lam, w);
    }
}

/// [`add_pair`] for a sum kept at no power of two of its own:
/// `Q' = λ² Q + w²`, the plain operation to the bit, and its rounding
/// added to `lo` (under a decay, `lo` decayed as the sum is).
#[inline]
pub(crate) fn add_pair_plain(q: &mut f64, lo: &mut f64, lam: f64, w: f64) {
    let q0 = *q;
    *q = lam * lam * q0 + w * w;
    if lam == 1.0 {
        let e = two_sum_err(q0, w * w, *q);
        if e.is_finite() {
            *lo += e;
        }
    } else {
        *lo *= lam * lam;
    }
}

/// The error of `a + b` rounded to `sum`: `a + b − sum`, exactly (Knuth).
#[inline]
pub(crate) fn two_sum_err(a: f64, b: f64, sum: f64) -> f64 {
    let bb = sum - a;
    (a - (sum - bb)) + (b - bb)
}

/// [`add_pair`]'s low part where the add decayed or moved the scale: rare,
/// so out of line.
#[cold]
#[inline(never)]
fn pair_moved(q0: f64, s0: i32, q: f64, s: i32, lo: &mut f64, lam: f64, w: f64) {
    let to_new = -2 * (i64::from(s) - i64::from(s0));
    if lam != 1.0 {
        *lo = ldexp(*lo * lam * lam, to_new);
        return;
    }
    // The sum held, and the row's square, at the new scale: exact powers of
    // two of the old ones (a sum held at 0 starts afresh at any scale).
    let held = ldexp(q0, to_new);
    let ws = ldexp(w, -i64::from(s));
    let e = two_sum_err(held, ws * ws, q);
    *lo = ldexp(*lo, to_new) + if e.is_finite() { e } else { 0.0 };
}

/// A window's sum of squared weights from the live sum `q_now` (low part
/// `lo_now`, [`add_pair`]) less the boundary snapshot's `q_then` (low part
/// `lo_then`) decayed forward by `f`, `rows` the rows learned since, and
/// whether it keeps a digit of the window's own sum.
///
/// **With the pairs, at `f = 1`:** `(Q − Q_u) + (lo − lo_u)`. Its error is
/// the rounding of each low part's add since the snapshot, at most `u·|lo|`
/// a row with `|lo|` growing by at most `u·Q` a row (`u = ε/2`), so at most
/// `k·u·|lo_u| + k²·u²·Q` over `k` rows, and a rounding of each of the two
/// differences and their sum. It keeps a digit where it is above `64 ε` of
/// that bound over `u`, which puts its error under a hundredth of itself:
/// the window's rows' size to the last bits wherever the history's sum is
/// within about `1/(k² u)` of the window's (`1e26` beside a window of 40
/// unit rows).
///
/// **Otherwise** (a decay since the snapshot, whose `f²·Q_u` is rounded at
/// the live sum's scale, so no low part recovers the digits it lost; or a
/// pair or a count missing, as in a state saved before them):
/// `Q − f²·Q_u`, held to [`window_keeps_digit`]. Where neither keeps a
/// digit, the caller reads the window's count of rows ([`window_rows`]),
/// the last resort.
#[inline]
pub(crate) fn window_q(
    q_now: f64,
    lo_now: Option<f64>,
    q_then: f64,
    lo_then: Option<f64>,
    f: f64,
    rows: Option<u64>,
) -> (f64, bool) {
    if let Some((q, bound)) = window_pair(q_now, lo_now, q_then, lo_then, f, rows) {
        return (q, pair_keeps_digit(q, bound));
    }
    let q = q_now - f * f * q_then;
    (q, window_keeps_digit(q, q_now))
}

/// [`window_q`]'s sum from the pairs, and the bound its error is under
/// over `u`: `None` where it does not apply (a decay since the snapshot, or
/// a low part or the count missing). Sums of several accumulators (a
/// classifier's classes) add each one's sums and bounds.
#[inline]
pub(crate) fn window_pair(
    q_now: f64,
    lo_now: Option<f64>,
    q_then: f64,
    lo_then: Option<f64>,
    f: f64,
    rows: Option<u64>,
) -> Option<(f64, f64)> {
    let (Some(a), Some(b), Some(k), true) = (lo_now, lo_then, rows, f == 1.0) else {
        return None;
    };
    let (dh, dl) = (q_now - q_then, a - b);
    let k = k as f64;
    let bound = k * b.abs() + k * k * (f64::EPSILON / 2.0) * q_now + dh.abs() + dl.abs();
    Some((dh + dl, bound))
}

/// Whether a window's sum from the pairs keeps a digit: above `64 ε` of the
/// bound [`window_pair`] gives, so its error is under a hundredth of it.
#[inline]
pub(crate) fn pair_keeps_digit(q: f64, bound: f64) -> bool {
    q > 64.0 * f64::EPSILON * bound
}

/// The least scale a decay takes the sum to ([`add_scaled`]): `4^-1022`,
/// the square of the least normal double.
const MIN_DECAYED_SCALE: i64 = -1022;

/// `Q`, a double: 0 where it is below the doubles. A sum at its own scale 0,
/// every ordinary one, is itself and calls nothing.
#[inline]
pub(crate) fn value(q: f64, s: i32) -> f64 {
    if s == 0 {
        q
    } else {
        ldexp(q, 2 * i64::from(s))
    }
}

/// Kish's count `W² / Q` from `W` and the sum in parts; `None` where the
/// sum is not above 0, and 0 where `W` is a subnormal double.
#[inline]
pub(crate) fn count(w: f64, q: f64, s: i32) -> Option<f64> {
    if q > 0.0 && w > 0.0 && w < f64::MIN_POSITIVE {
        // A weight past the normal doubles has lost its last bits (one
        // decayed there sticks at the least subnormal while the sum, kept
        // at its own scale, decays on): read against the sum it was a size
        // of `1e292` (review 2026-11-23, COV-4). It counts as none, as its
        // square, 0 in the doubles, always made it.
        Some(0.0)
    } else if q > 0.0 && s == 0 {
        Some(w * w / q)
    } else if q > 0.0 {
        let ws = ldexp(w, -i64::from(s));
        Some(ws * ws / q)
    } else {
        None
    }
}

/// Whether a window's sum of squared weights `q = Q − f²·Q_u`, taken from
/// the live sum `q_now = Q` less the boundary snapshot's decayed forward,
/// keeps a digit of the window's own `Q_R`: more than `64 ε` of the sum it
/// was taken from.
///
/// **Why that bound.** The live sum and the snapshot share every row up to
/// the snapshot, so `q`'s error is the rounding since: each row's add onto
/// the running sum (at most half an ulp of `Q`, `u·Q` with `u = ε/2`), the
/// product `f·f·Q_u` and the subtraction (a few `u·Q`). Those are all
/// measured against `Q`, not against `Q_R`, so a remainder of at most
/// `64 ε·Q = 128 u·Q` cannot be told from them: a row of weight `1e8`
/// gone from a window of 40 unit rows leaves `Q = 1e16 + 39`, which is
/// `1e16` in doubles, and `q` reads 0 (or a few ulps of `1e16`).
///
/// **What is read where it keeps none** ([`window_rows`]). The window's
/// weight `W_R = W − f·W_u` loses its digits only at the square root of the
/// ratio at which `Q_R` does (`Q_R / Q ≈ (W_R / W)²` beside a heavy row
/// gone), so where `q` keeps none `W_R` can still be a weight the window
/// holds. Its Kish size is then read from the count of rows learned since
/// the snapshot, which the state holds exactly.
#[inline]
pub(crate) fn window_keeps_digit(q: f64, q_now: f64) -> bool {
    q > 64.0 * f64::EPSILON * q_now
}

/// Kish's size of a window whose sum of squares keeps no digit
/// ([`window_keeps_digit`]) while its weight does: the count of rows of
/// weight above 0 learned since the boundary snapshot, `rows_now −
/// rows_then`, exact in the state. `None` where the snapshot holds no count
/// (a state saved before the counts were kept), which keeps no size.
///
/// The count is Kish's size `(Σw)² / Σw²` of those rows where they weigh
/// alike, and never below it (Cauchy-Schwarz: `(Σw)² ≤ n·Σw²`). That is
/// the last resort: without decay the pair of [`window_q`] keeps the
/// window's digits, and the count is read only past what it keeps (a
/// history's sum some `1/(k² u)` times the window's) or where a state saved
/// before the pairs holds none. Under decay the gone row's square fades
/// from `Q` and the subtraction's digits come back. Where the window's rows
/// weigh unevenly the count overstates the size.
#[inline]
pub(crate) fn window_rows(rows_now: u64, rows_then: Option<u64>) -> Option<f64> {
    rows_then.map(|r| rows_now.saturating_sub(r) as f64)
}

/// The window's sum of squared weights for a view of its moments to carry:
/// `q`, [`window_q`]'s, where it keeps a digit, else
/// `W_R² / n` with `n` the window's count of rows ([`window_rows`]), the sum
/// whose Kish size is that count, and 0 (no size) where there is no count
/// or no row. `w` is the window's weight, `W_R`, which the caller has found
/// to hold rows.
#[inline]
pub(crate) fn window_sum(
    w: f64,
    (q, keeps): (f64, bool),
    rows_now: u64,
    rows_then: Option<u64>,
) -> f64 {
    if keeps {
        q
    } else {
        match window_rows(rows_now, rows_then) {
            Some(n) if n > 0.0 => w * w / n,
            _ => 0.0,
        }
    }
}

/// `Q / W`, the weight of a row in Kish's sense; `None` where either is not
/// above 0, or `W` is a subnormal double.
#[inline]
pub(crate) fn per_weight(w: f64, q: f64, s: i32) -> Option<f64> {
    if !(w > 0.0 && q > 0.0) {
        None
    } else if w < f64::MIN_POSITIVE {
        // As [`count`]: a subnormal weight has lost its last bits.
        None
    } else if s == 0 {
        Some(q / w)
    } else {
        Some(ldexp(q / ldexp(w, -i64::from(s)), i64::from(s)))
    }
}

/// `Q / W` from the sum in parts `(q, s)` and `W`: [`Squares::share`].
#[inline]
fn share_of(q: f64, s: i32, w: f64) -> Option<f64> {
    if !(q > 0.0 && w > 0.0) {
        return None;
    }
    // `q 4^s / w = (q / (w 2^-s)) 2^s`, each a double where the ratio is.
    let r = if s == 0 {
        q / w
    } else {
        ldexp(q / ldexp(w, -i64::from(s)), i64::from(s))
    };
    (r > 0.0 && r.is_finite()).then_some(r)
}

/// Whether a loaded exponent is one a weight in the doubles makes: within
/// the doubles' exponents, `2^±1100`, with room for the steps that move it.
pub(crate) fn scale_fits(s: i32) -> bool {
    scale_fits_i64(i64::from(s))
}

fn scale_fits_i64(s: i64) -> bool {
    (-1200..=1200).contains(&s)
}

/// Serde's `skip_serializing_if` for an exponent: 0 is written by no state.
pub(crate) fn is_zero(s: &i32) -> bool {
    *s == 0
}

/// A sum of squared weights that may be absent (a state written before Kish
/// sums were kept), with its power of two: `Σw² = q · 4^s`. Written as the
/// plain `q` while `s` is 0 -- the bytes it had before the power was kept,
/// -- and as `[q, s]` otherwise, which a load reads either way.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct KishSum {
    pub(crate) q: Option<f64>,
    pub(crate) s: i32,
}

impl KishSum {
    pub(crate) fn of(q: Option<f64>) -> Self {
        Self { q, s: 0 }
    }
}

impl serde::Serialize for KishSum {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        // Under its name, which msgpack leaves out, so that a count of the
        // bytes knows the number that may become a pair
        // ([`crate::encoded_len`]).
        match (self.q, self.s) {
            (q, 0) | (q @ None, _) => ser.serialize_newtype_struct(KISH_SUM, &q),
            (Some(q), s) => ser.serialize_newtype_struct(KISH_SUM, &(q, s)),
        }
    }
}

/// [`KishSum`]'s name to a serializer.
pub(crate) const KISH_SUM: &str = "KishSum";

impl<'de> serde::Deserialize<'de> for KishSum {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Plain(Option<f64>),
            Scaled(f64, i32),
        }
        match Wire::deserialize(de)? {
            Wire::Plain(q) => Ok(Self::of(q)),
            Wire::Scaled(q, s) if scale_fits(s) => Ok(Self { q: Some(q), s }),
            Wire::Scaled(_, s) => Err(serde::de::Error::custom(format!(
                "a sum of squared weights at a power of 4^{s}, which no weight in the doubles makes"
            ))),
        }
    }
}

/// Whether Kish's size `n` meets the floor `floor`, within the rounding a
/// computed size carries ([`crate::inflation::KISH_ROUNDING`]): three rows
/// of weight 0.01 read `2.9999999999999996`, and meet a floor of 3. At
/// whole numbers below `2^48` it is `n >= floor` exactly, so a floor that
/// is a count of rows is met on the row it was met on by the weight of
/// rows of weight 1.
#[inline]
pub fn kish_meets(n: f64, floor: f64) -> bool {
    n >= floor * (1.0 - crate::inflation::KISH_ROUNDING)
}

/// Each weight tracker's sum of squared weights, `Σw² = q · 4^s`, kept
/// beside its weight `W` so that the default `min_weight` floor reads
/// Kish's effective size `W² / Σw²` of the same rows (the models' docs,
/// "min_weight"): aged by the square of the decay the weight is aged by,
/// and fed the square of the weight it is fed, so a row of weight 0 moves
/// it no more than it moves the weight (hard rule 9). Kept only while the
/// floor reads it: empty, and not written, otherwise, so a model whose
/// floor is the weight keeps the bytes it had.
///
/// Written as one [`KishSum`] a tracker.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Squares {
    q: Vec<f64>,
    s: Vec<i32>,
}

impl Squares {
    /// Sums whose Kish size is each tracker's weight as it stands, read as a
    /// count of rows: where a model takes up the floor with weight already
    /// learned and no squares kept for it (a state saved before they were,
    /// or under a floor that read the weight), the floor goes on from the
    /// count the weight floor read, and the rows learned after it count by
    /// their squares. Exact at weights of 1 with no decay, where the sum of
    /// the squares is the weight.
    pub(crate) fn as_counts(weights: &[f64]) -> Self {
        let mut out = Self {
            q: Vec::with_capacity(weights.len()),
            s: Vec::with_capacity(weights.len()),
        };
        for &w in weights {
            if !(w > 0.0 && w.is_finite()) {
                out.q.push(0.0);
                out.s.push(0);
            } else if (LO..=HI).contains(&w) {
                // `w² / w`, a double within an ulp of `w`, and `w` exactly
                // at a whole number below `2^26`.
                out.q.push(w);
                out.s.push(0);
            } else {
                // At its own power of two: `(w 2^-e)² / (w 4^-e)`.
                let (_, e) = crate::held_median::frexp(w);
                out.q.push(ldexp(w, -2 * e));
                out.s.push(e as i32);
            }
        }
        out
    }

    /// Whether any tracker is kept.
    #[inline]
    pub(crate) fn is_on(&self) -> bool {
        !self.q.is_empty()
    }

    /// Keep the sums, for trackers whose weights are `weights`, or drop
    /// them: started from the weights read as counts ([`Self::as_counts`])
    /// where none are kept yet, and left as they are where they are.
    pub(crate) fn set_on(&mut self, on: bool, weights: &[f64]) {
        if !on {
            *self = Self::default();
        } else if !self.is_on() {
            *self = Self::as_counts(weights);
        }
    }

    /// Whether tracker `j`, of weight `w`, meets `floor`: by Kish's size
    /// where the sums are kept ([`kish_meets`]), else by its weight.
    #[inline]
    pub(crate) fn meets(&self, j: usize, w: f64, floor: f64) -> bool {
        if self.is_on() {
            kish_meets(self.count(j, w), floor)
        } else {
            w >= floor
        }
    }

    /// [`Self::meets`], read from the size the row's step already holds:
    /// `reported` is [`crate::Step::target_kish`], which
    /// [`crate::OnlineModel::step_into`] fills from the state before the
    /// row with [`Self::count`] of the same weight, so the gate takes the
    /// same number without a second division. Where it holds none for `j`
    /// the size is read here.
    #[inline]
    pub(crate) fn meets_reported(&self, reported: &[f64], j: usize, w: f64, floor: f64) -> bool {
        match reported.get(j) {
            Some(&n) if self.is_on() => kish_meets(n, floor),
            _ => self.meets(j, w, floor),
        }
    }

    /// Each tracker's Kish size from its weight in `weights`, written over
    /// `out`, where the sums are kept; `false`, with `out` cleared, where
    /// they are not ([`crate::OnlineModel::target_kish_into`]).
    pub(crate) fn counts_into(&self, weights: &[f64], out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.is_on() {
            return false;
        }
        out.extend(weights.iter().enumerate().map(|(j, &w)| self.count(j, w)));
        true
    }

    /// Age every tracker by `lam` (its square, the sum's) and add the
    /// square of `weight` to those `carried` says the row reached: the
    /// counterpart of [`crate::model::age_target_weights`].
    #[inline]
    pub(crate) fn age(&mut self, carried: impl Fn(usize) -> bool, lam: f64, weight: f64) {
        for (j, (q, s)) in self.q.iter_mut().zip(self.s.iter_mut()).enumerate() {
            add(q, s, lam, if carried(j) { weight } else { 0.0 });
        }
    }

    /// Tracker `j`'s sum after a row of `weight` it reached, aged by `lam`.
    #[inline]
    pub(crate) fn add_to(&mut self, j: usize, lam: f64, weight: f64) {
        add(&mut self.q[j], &mut self.s[j], lam, weight);
    }

    /// Tracker `j`'s sum set to none, at no power of two: a tracker that
    /// has seen no row, as a model starts it again.
    #[inline]
    pub(crate) fn clear(&mut self, j: usize) {
        self.q[j] = 0.0;
        self.s[j] = 0;
    }

    /// Tracker `j`'s sum scaled by `lam²` with no row, the ageing of a
    /// weight alone (a step of the clock its row did not reach).
    #[inline]
    pub(crate) fn decay(&mut self, j: usize, lam: f64) {
        add(&mut self.q[j], &mut self.s[j], lam, 0.0);
    }

    /// Kish's size of tracker `j`'s rows, `W² / Σw²` from its weight `w`;
    /// 0 where it has none, so a floor above 0 withholds it.
    #[inline]
    pub(crate) fn count(&self, j: usize, w: f64) -> f64 {
        count(w, self.q[j], self.s[j]).unwrap_or(0.0)
    }

    /// Tracker `j`'s `Σw² / W` from its weight `w`: the weights' own size,
    /// `1 / n_kish` of `W`, which scales with them where Kish's size does
    /// not. `None` where it has no weight or no sum, or the ratio is not a
    /// positive double.
    #[inline]
    pub(crate) fn share(&self, j: usize, w: f64) -> Option<f64> {
        share_of(self.q[j], self.s[j], w)
    }

    /// Whether every tracker's sum is `weights`' own, to the bit, at no
    /// power of two: the sums a row of weight 0 or 1 at a time leaves, where
    /// the squares say nothing the weights do not.
    pub(crate) fn is_weights(&self, weights: &[f64]) -> bool {
        self.q.len() == weights.len()
            && self.s.iter().all(|&s| s == 0)
            && self
                .q
                .iter()
                .zip(weights)
                .all(|(q, w)| q.to_bits() == w.to_bits())
    }

    /// Whether tracker `j`'s sum is the weight `w` itself, to the bit
    /// ([`Self::is_weights`] for one tracker).
    #[inline]
    pub(crate) fn is_weight(&self, j: usize, w: f64) -> bool {
        self.s[j] == 0 && self.q[j].to_bits() == w.to_bits()
    }

    /// Whether a loaded set is whole: none kept, or one sum a tracker of
    /// `n`, each a number of at least 0 at a power a weight makes.
    pub(crate) fn fits(&self, n: usize) -> bool {
        (self.q.is_empty() || self.q.len() == n)
            && self.q.iter().all(|q| *q >= 0.0 && q.is_finite())
            && self.s.iter().all(|&s| scale_fits(s))
    }
}

impl serde::Serialize for Squares {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = ser.serialize_seq(Some(self.q.len()))?;
        for (&q, &s) in self.q.iter().zip(&self.s) {
            seq.serialize_element(&KishSum { q: Some(q), s })?;
        }
        seq.end()
    }
}

impl<'de> serde::Deserialize<'de> for Squares {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let sums = Vec::<KishSum>::deserialize(de)?;
        let mut out = Self {
            q: Vec::with_capacity(sums.len()),
            s: Vec::with_capacity(sums.len()),
        };
        for k in sums {
            let Some(q) = k.q else {
                return Err(serde::de::Error::custom(
                    "a sum of squared weights that is missing, which no state of this build writes",
                ));
            };
            out.q.push(q);
            out.s.push(k.s);
        }
        Ok(out)
    }
}

/// Serde's `skip_serializing_if` for [`Squares`]: none kept is not written.
pub(crate) fn squares_off(s: &Squares) -> bool {
    !s.is_on()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A set started from the weights reads them as counts: exactly at
    /// whole numbers, within an ulp elsewhere, and 0 where there is none;
    /// past the plain range, at a power of its own, the same.
    #[test]
    fn squares_started_from_weights_read_the_weights() {
        let ws = [0.0, 1.0, 7.0, 1e6, 0.37, 3e-90, 2.5e95, 1e-200];
        let sq = Squares::as_counts(&ws);
        assert!(sq.fits(ws.len()));
        for (j, &w) in ws.iter().enumerate() {
            let n = sq.count(j, w);
            if w == 0.0 {
                assert_eq!(n, 0.0);
            } else if w.fract() == 0.0 && w < 1e7 {
                assert_eq!(n, w, "{w}");
            } else {
                assert!((n - w).abs() <= 2.0 * f64::EPSILON * w, "{w}: {n}");
            }
        }
        // And kept as a sum of squares from there: a row of weight 1 on a
        // count of 7 with no decay, `64 / 8` -- the sum `7 + 1` read as
        // squares, `8² / 8`.
        let mut sq = Squares::as_counts(&[7.0]);
        sq.age(|_| true, 1.0, 1.0);
        assert_eq!(sq.count(0, 8.0), 8.0);
    }

    /// Kish's size of equal weights is their count to the rounding the
    /// floor reads within, at every scale; of rows decayed, the closed
    /// form.
    #[test]
    fn squares_count_kish_size() {
        for c in [1.0, 0.01, 0.1, 3.0, 1e-120, 1e90] {
            let mut sq = Squares::as_counts(&[0.0]);
            let mut w = 0.0;
            for _ in 0..3 {
                sq.age(|_| true, 1.0, c);
                w += c;
            }
            let n = sq.count(0, w);
            assert!(kish_meets(n, 3.0), "{c}: {n}");
            assert!(!kish_meets(n, 3.0 + 1e-12), "{c}: {n}");
        }
        let lam: f64 = 0.8;
        let mut sq = Squares::as_counts(&[0.0]);
        let mut w = 0.0;
        for _ in 0..5 {
            sq.age(|_| true, lam, 1.0);
            w = lam * w + 1.0;
        }
        let (a, b): (f64, f64) = (
            (0..5).map(|i| lam.powi(i)).sum(),
            (0..5).map(|i| lam.powi(2 * i)).sum(),
        );
        assert!((sq.count(0, w) - a * a / b).abs() < 1e-12);
        assert!(
            sq.count(0, w) > w,
            "decayed rows of weight 1: Kish's size passes their weight"
        );
    }

    /// The bytes of a set at its plain scale are a list of numbers, and a
    /// set reads back the same; none kept is not written.
    #[test]
    fn squares_round_trip() {
        let mut sq = Squares::as_counts(&[2.0, 1e-200]);
        sq.age(|j| j == 0, 0.5, 3.0);
        let back: Squares = rmp_serde::from_slice(&rmp_serde::to_vec(&sq).unwrap()).unwrap();
        assert_eq!(back, sq);
        assert!(squares_off(&Squares::default()));
    }

    /// At weights near 1 the parts are the plain sum, to the bit, and the
    /// scale stays 0; at every power of two of the weights the count is the
    /// same, to the bit, where the plain sum's was 0.
    #[test]
    fn the_count_is_the_same_at_every_scale_of_the_weights() {
        let ws: Vec<f64> = (0..50).map(|i| 0.5 + 0.03 * f64::from(i % 17)).collect();
        let (mut q, mut s, mut plain) = (0.0, 0, 0.0f64);
        for &w in &ws {
            add(&mut q, &mut s, 0.9, w);
            plain = 0.81 * plain + w * w;
        }
        assert_eq!((q.to_bits(), s), (plain.to_bits(), 0));
        let sum = |c: f64| {
            let (mut q, mut s, mut w_sum) = (0.0, 0, 0.0);
            for &w in &ws {
                add(&mut q, &mut s, 0.9, w * c);
                w_sum = 0.9 * w_sum + w * c;
            }
            (
                count(w_sum, q, s).unwrap(),
                per_weight(w_sum, q, s).unwrap(),
            )
        };
        let (n1, p1) = sum(1.0);
        for e in [-1000, -700, -540, -300, 300, 500] {
            let c = ldexp(1.0, e);
            let (n, p) = sum(c);
            assert_eq!(n.to_bits(), n1.to_bits(), "2^{e}");
            assert_eq!(p.to_bits(), (p1 * c).to_bits(), "2^{e}");
        }
        assert_eq!(count(0.0, 0.0, 0), None);
    }

    /// The inlined path at scale 0 is the general one, to the bit, on each
    /// side of both edges of its range, at 0 of either sign, and on a
    /// weight negative, infinite or not a number: the split moved the
    /// cost of the scale's test, not a single sum or count.
    #[test]
    fn the_inlined_path_is_the_general_one_at_scale_0() {
        let up = |x: f64| f64::from_bits(x.to_bits() + 1);
        let down = |x: f64| f64::from_bits(x.to_bits() - 1);
        let ws = [
            LO,
            up(LO),
            down(LO),
            HI,
            up(HI),
            down(HI),
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.37,
            1e-300,
            1e300,
            f64::MIN_POSITIVE,
            5e-324,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &w in &ws {
            for (q0, lam) in [(0.0, 1.0), (2.5, 0.9), (1e-200, 0.5), (1e-300, 1e-10)] {
                let (mut qa, mut sa) = (q0, 0);
                let (mut qb, mut sb) = (q0, 0);
                add(&mut qa, &mut sa, lam, w);
                add_scaled(&mut qb, &mut sb, lam, w);
                assert_eq!((qa.to_bits(), sa), (qb.to_bits(), sb), "w {w:e}, q {q0}");
                // A subnormal weight counts as none (`count`).
                let subnormal = w > 0.0 && w < f64::MIN_POSITIVE;
                let general_count = (qb > 0.0).then(|| {
                    let x = ldexp(w, -i64::from(sb));
                    if subnormal { 0.0 } else { x * x / qb }
                });
                assert_eq!(
                    count(w, qa, sa).map(f64::to_bits),
                    general_count.map(f64::to_bits),
                    "count at w {w:e}"
                );
                let general_per = (w > 0.0 && qb > 0.0 && !subnormal)
                    .then(|| ldexp(qb / ldexp(w, -i64::from(sb)), i64::from(sb)));
                assert_eq!(
                    per_weight(w, qa, sa).map(f64::to_bits),
                    general_per.map(f64::to_bits),
                    "per_weight at w {w:e}"
                );
            }
        }
    }

    /// A tiny row beside a sum of ordinary rows adds nothing and moves no
    /// scale; ordinary rows after tiny ones take the scale back.
    #[test]
    fn rows_far_apart_in_weight() {
        let (mut q, mut s) = (0.0, 0);
        add(&mut q, &mut s, 1.0, 1.0);
        add(&mut q, &mut s, 1.0, 1e-300);
        assert_eq!((q, s), (1.0, 0));
        let (mut q, mut s) = (0.0, 0);
        for _ in 0..4 {
            add(&mut q, &mut s, 1.0, 1e-300);
        }
        assert!(s < -900, "{s}");
        assert_eq!(count(4e-300, q, s).unwrap(), 4.0);
        add(&mut q, &mut s, 1.0, 1.0);
        assert!((count(1.0 + 4e-300, q, s).unwrap() - 1.0).abs() < 1e-15);
        assert_eq!(s, 0, "an ordinary row takes the scale back to 0");
    }

    /// PLAN 584 (M9-9): **after a long gap, or one tiny row, ordinary rows
    /// return the sum to scale 0**, the plain form and `add`'s inlined
    /// path, with the plain sum's bits. A gap of 600 half-lives (a half-life
    /// of five minutes over a weekend is 786) moved the scale and left it
    /// at the next weight's exponent, 1, so every later row took the cold
    /// path and the state wrote the pair for good.
    #[test]
    fn ordinary_rows_take_the_scale_back_to_zero() {
        let gap = 0.5f64.powf(600.0);
        for first in [None, Some(1e-200)] {
            let (mut q, mut s) = (0.0, 0);
            let mut plain = 0.0f64;
            match first {
                None => {
                    for i in 0..20 {
                        add(&mut q, &mut s, 0.9, 0.7 + 0.01 * f64::from(i));
                        plain = 0.81 * plain + (0.7 + 0.01 * f64::from(i)).powi(2);
                    }
                    add(&mut q, &mut s, gap, 0.0);
                }
                Some(w) => add(&mut q, &mut s, 1.0, w),
            }
            assert_ne!(s, 0, "the gap or the tiny row moved the scale");
            let _ = plain;
            plain = 0.0;
            for i in 0..30 {
                let w = 0.5 + 0.02 * f64::from(i);
                add(&mut q, &mut s, 0.9, w);
                plain = 0.81 * plain + w * w;
                assert_eq!(s, 0, "{first:?} row {i}");
            }
            if first.is_none() {
                assert_eq!(q.to_bits(), plain.to_bits());
            } else {
                assert!((q - plain).abs() <= 4.0 * f64::EPSILON * plain);
            }
        }
    }

    /// A row whose weight, taken to the sum's scale, is past the doubles
    /// (a weight of 1 after a subnormal one, whose scale is 2^-1073) moves
    /// the scale to its own, as any weight outside the range does, and
    /// leaves a sum that is a number: a plain `ldexp` made it infinite,
    /// which a saved state then refused to load.
    #[test]
    fn a_weight_past_the_doubles_at_the_scale_moves_it() {
        for first in [5e-324, 1e-320, 2.2251e-309] {
            let (mut q, mut s) = (0.0, 0);
            add(&mut q, &mut s, 1.0, first);
            add(&mut q, &mut s, 1.0, 1.0);
            assert!(q.is_finite() && q > 0.0, "{first}: {q}");
            assert!(s.abs() < 2, "{first}: {s}");
            assert!((count(1.0 + first, q, s).unwrap() - 1.0).abs() < 1e-15);
            add(&mut q, &mut s, 1.0, 1e154);
            assert!(q.is_finite() && q > 0.0, "{first}: {q}");
        }
    }

    /// PLAN 656 (THY-05): a sum the decay took to 0 (`λ = 0`) after weights
    /// past `2^256` held its old scale, so a later row far below it was 0
    /// there and added nothing: `(0, s)` and no count, for good. Now the
    /// row starts the sum afresh at scale 0: the sum and the count are a
    /// fresh twin's, to the bit, on both sides of the old trap (`1e-222`,
    /// which recovered, and `1e-224` and `1e-250`, which did not), and a
    /// row of weight 0 after the step leaves `(0, 0)`. A sum the decay did
    /// not empty keeps its scale.
    #[test]
    fn a_sum_the_decay_emptied_starts_afresh_at_scale_0() {
        for w in [1e-222, 1e-224, 1e-250, 1.0, 1e100] {
            let (mut q, mut s) = (0.0, 0);
            add(&mut q, &mut s, 1.0, 1e100);
            assert_ne!(s, 0);
            add(&mut q, &mut s, 0.0, w);
            let (mut fq, mut fs) = (0.0, 0);
            add(&mut fq, &mut fs, 1.0, w);
            let mut wsum = w;
            for _ in 0..100 {
                add(&mut q, &mut s, 1.0, w);
                add(&mut fq, &mut fs, 1.0, w);
                wsum += w;
            }
            assert_eq!((q.to_bits(), s), (fq.to_bits(), fs), "{w:e}");
            let n = count(wsum, q, s);
            assert_eq!(n, count(wsum, fq, fs), "{w:e}");
            assert!(n.is_some_and(|n| (n - 101.0).abs() < 1e-9), "{w:e}: {n:?}");
        }
        let (mut q, mut s) = (0.0, 0);
        add(&mut q, &mut s, 1.0, 1e100);
        add(&mut q, &mut s, 0.0, 0.0);
        assert_eq!((q, s), (0.0, 0));
        // Not emptied: the scale stays where the heavy row put it.
        let (mut q, mut s) = (0.0, 0);
        add(&mut q, &mut s, 1.0, 1e100);
        let s0 = s;
        add(&mut q, &mut s, 0.5, 1e100);
        assert_eq!(s, s0);
    }

    /// The pair's high part is [`add`]'s sum to the bit, and with its low
    /// part it is the exact sum: integer weights whose squares are doubles
    /// and whose sum is not, against the sum in integers.
    #[test]
    fn a_pair_is_the_plain_sum_and_its_rounding() {
        let mut state = 7u64;
        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        let (mut plain, mut ps) = (0.0, 0);
        let mut exact = 0u128;
        for i in 0..5000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let w = ((state >> 38) + if i == 10 { 1 << 26 } else { 0 }) as f64;
            add_pair(&mut q, &mut s, &mut lo, 1.0, w);
            add(&mut plain, &mut ps, 1.0, w);
            assert_eq!((q.to_bits(), s), (plain.to_bits(), ps), "row {i}");
            exact += (w as u128) * (w as u128);
            assert_eq!(q as u128 as i128 + lo as i128, exact as i128, "row {i}");
            assert_eq!(lo.fract(), 0.0);
        }
        assert!(lo != 0.0, "no rounding to keep");
    }

    /// A window of `k` unit rows after a history of squares `H`, without
    /// decay: from the pairs the window's sum is `k` exactly, and it keeps
    /// a digit while the bound on the pair's rounding, `k²·u·H` and the
    /// rest, is under a hundredth of it -- both sides, at `k = 1000` and
    /// `H` of `1e20` (kept) and `1e30` (not; the caller reads the count).
    /// The plain difference keeps no digit at either. Under decay (`f`
    /// below 1) the pairs are not read.
    #[test]
    fn a_windows_sum_from_the_pairs_and_both_sides_of_its_bound() {
        for (h, kept) in [(1e20f64, true), (1e30, false)] {
            let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
            add_pair(&mut q, &mut s, &mut lo, 1.0, h.sqrt());
            add_pair(&mut q, &mut s, &mut lo, 1.0, 3.0);
            let (q_then, lo_then) = (value(q, s), value(lo, s));
            for _ in 0..1000 {
                add_pair(&mut q, &mut s, &mut lo, 1.0, 1.0);
            }
            let (q_now, lo_now) = (value(q, s), value(lo, s));
            let (got, keeps) =
                window_q(q_now, Some(lo_now), q_then, Some(lo_then), 1.0, Some(1000));
            assert_eq!(keeps, kept, "{h:e}: {got}");
            if kept {
                assert_eq!(got, 1000.0, "{h:e}");
            }
            assert!(
                !window_q(q_now, None, q_then, None, 1.0, Some(1000)).1,
                "{h:e}"
            );
            let decayed = window_q(q_now, Some(lo_now), q_then, Some(lo_then), 0.5, Some(1000));
            assert_eq!(decayed.0, q_now - 0.25 * q_then, "{h:e}");
        }
    }

    /// Past the range a square is a double in, the pair is kept at the
    /// sum's power of two: weights of `1e-200`, whose squares are below the
    /// doubles, the window of the last 100 of them read from the pairs at
    /// that scale to its last bits.
    #[test]
    fn a_pair_is_kept_at_the_sums_scale() {
        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        for _ in 0..1000 {
            add_pair(&mut q, &mut s, &mut lo, 1.0, 3e-200);
        }
        assert_ne!(s, 0);
        let (q_then, lo_then, s_then) = (q, lo, s);
        for _ in 0..100 {
            add_pair(&mut q, &mut s, &mut lo, 1.0, 1e-200);
        }
        assert_eq!(s, s_then);
        let ws = ldexp(1e-200, -i64::from(s));
        let (got, keeps) = window_q(q, Some(lo), q_then, Some(lo_then), 1.0, Some(100));
        assert!(keeps);
        assert!((got / (100.0 * ws * ws) - 1.0).abs() < 1e-14, "{got}");
    }

    /// The rows [`add`] takes inline and the rows it hands to the scaled
    /// form, which gives the same sum for more work: at scale 0, a weight in
    /// `[2^-256, 2^256]` or 0 onto a sum that stays a normal double (or is
    /// empty) takes the inline path, and each other row does not.
    #[test]
    fn an_ordinary_row_takes_the_inlined_path() {
        let scaled = || SCALED_ADDS.with(std::cell::Cell::get);
        for q0 in [0.0, 2.5] {
            for w in [LO, 0.37, 1.0, 1e70, HI, 0.0] {
                let before = scaled();
                let (mut q, mut s) = (q0, 0);
                add(&mut q, &mut s, 0.9, w);
                assert_eq!(scaled(), before, "w {w:e}, q {q0}");
            }
        }
        // The other side of each condition: a weight outside the range, a
        // sum at a scale, and a decay below the normal doubles.
        for (q0, s0, lam, w) in [
            (1.0, 0, 1.0, 1e-300),
            (1.0, 0, 1.0, 1e300),
            (1.0, 3, 1.0, 1.0),
            (1.0, 0, 1e-200, 1.0),
        ] {
            let before = scaled();
            let (mut q, mut s) = (q0, s0);
            add(&mut q, &mut s, lam, w);
            assert_eq!(scaled(), before + 1, "w {w:e}, s {s0}, lam {lam:e}");
        }
    }

    /// The scale takes a decay's power of two only where the sum held would
    /// go below the normal doubles: at the least normal double it stays,
    /// below it the sum moves and keeps its value.
    #[test]
    fn a_decay_moves_the_scale_only_below_the_normal_doubles() {
        let min = f64::MIN_POSITIVE;
        let (mut q, mut s) = (4.0 * min, 5);
        add(&mut q, &mut s, 0.5, 0.0);
        assert_eq!((q, s), (min, 5));
        let (mut q, mut s) = (4.0 * min, 5);
        add(&mut q, &mut s, 0.25, 0.0);
        assert_ne!(s, 5);
        assert_eq!(ldexp(q, 2 * i64::from(s - 5)), min / 4.0);
    }

    /// A decay below the normal doubles writes the sum as `(f² g) 4^(s+e+t)`
    /// with `λ = f 2^e` and `q = g 4^t`, so no bit is lost. Here `q = 3 2^30
    /// = 0.75 4^16` at `s = 3` and `λ = 0.75 2^-600`: `0.5625 * 0.75 =
    /// 0.421875` at `4^(3 - 600 + 16)`.
    #[test]
    fn a_decay_below_the_normals_keeps_the_sum_exactly() {
        let (mut q, mut s) = (3.0 * ldexp(1.0, 30), 3);
        add(&mut q, &mut s, ldexp(0.75, -600), 0.0);
        assert_eq!((q, s), (0.421875, -581));
    }

    /// The scale follows a decay down to `4^-1022` and no further: a sum
    /// decayed past it fades, to 0 here.
    #[test]
    fn a_decay_past_the_least_scale_fades_the_sum() {
        let (mut q, mut s) = (1.0, 0);
        add(&mut q, &mut s, ldexp(1.0, -1023), 0.0);
        assert_eq!((q, s), (0.25, -1022), "at the least scale");
        let (mut q, mut s) = (1.0, 0);
        add(&mut q, &mut s, ldexp(1.0, -1050), 0.0);
        assert_eq!((q, s), (0.0, 0), "past it");
    }

    /// A row in range at a scale where the sum held is past the doubles
    /// moves the scale to the row's own exponent, not home to 0: `2^550`
    /// squared is `2^1100`, past the doubles, and a later `2^100` leaves it
    /// at `4^101`.
    #[test]
    fn a_sum_past_the_doubles_at_scale_0_moves_to_the_rows_exponent() {
        let (mut q, mut s) = (0.0, 0);
        add(&mut q, &mut s, 1.0, ldexp(1.0, 550));
        add(&mut q, &mut s, 1.0, ldexp(1.0, 100));
        assert_eq!((q, s), (ldexp(1.0, 898), 101));
    }

    /// A row far above the rows before it moves the scale to its own
    /// exponent and counts alone: after four rows of `1e-300`, one of
    /// `1e-200` leaves a Kish size of 1 (to `4e-100`).
    #[test]
    fn a_heavier_row_moves_the_scale_up_and_counts_alone() {
        let (mut q, mut s) = (0.0, 0);
        for _ in 0..4 {
            add(&mut q, &mut s, 1.0, 1e-300);
        }
        add(&mut q, &mut s, 1.0, 1e-200);
        let n = count(1e-200 + 4e-300, q, s).unwrap();
        assert!((n - 1.0).abs() < 1e-12, "{n}");
        assert_eq!(i64::from(s), crate::held_median::frexp(1e-200).1);
    }

    /// Under a decay the pair's low part is aged as the sum is, `λ²`, the
    /// scale staying 0 or moving: `2^30` then `1` leave `q = 2^60` and
    /// `lo = 1`; a half-life step and a row of 3 leave `lo = 1/4`.
    #[test]
    fn a_decayed_pair_ages_its_low_part() {
        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 30));
        add_pair(&mut q, &mut s, &mut lo, 1.0, 1.0);
        assert_eq!((q, s, lo), (ldexp(1.0, 60), 0, 1.0));
        add_pair(&mut q, &mut s, &mut lo, 0.5, 3.0);
        assert_eq!((q, s, lo), (ldexp(1.0, 58) + 9.0, 0, 0.25));
        // Where the row moves the scale, the low part moves with it:
        // `2^512 + 2^458` halved is `lo` of `2^456` beside the new row's
        // square.
        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 256));
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 229));
        add_pair(&mut q, &mut s, &mut lo, 0.5, ldexp(1.0, 257));
        assert_ne!(s, 0);
        assert_eq!(value(lo, s), ldexp(1.0, 456));
    }

    /// Where a row moves the scale without decay, `q + lo` is still the
    /// exact sum: from 0 to a heavy row's scale (`1 + 2^600`), from a
    /// scale of its own up (`2^512 + 2^458 + 2^514`), and home to 0 from
    /// tiny rows, whose squares are nothing beside 1.
    #[test]
    fn a_pair_follows_the_sum_to_a_new_scale() {
        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        add_pair(&mut q, &mut s, &mut lo, 1.0, 1.0);
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 300));
        assert_ne!(s, 0);
        assert_eq!(value(q, s), ldexp(1.0, 600));
        assert_eq!(value(lo, s), 1.0);

        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 256));
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 229));
        add_pair(&mut q, &mut s, &mut lo, 1.0, ldexp(1.0, 257));
        assert_ne!(s, 0);
        assert_eq!(value(q, s), ldexp(1.0, 514) + ldexp(1.0, 512));
        assert_eq!(value(lo, s), ldexp(1.0, 458));

        let (mut q, mut s, mut lo) = (0.0, 0, 0.0);
        for _ in 0..4 {
            add_pair(&mut q, &mut s, &mut lo, 1.0, 1e-300);
        }
        assert!(s < -900);
        add_pair(&mut q, &mut s, &mut lo, 1.0, 1.0);
        assert_eq!((q, s, lo), (1.0, 0, 0.0));
    }

    /// A sum kept at no power of two of its own: `q` is the plain
    /// `λ² q + w²`, `lo` holds what that rounding left out, and a decay
    /// ages `lo` as it ages the sum.
    #[test]
    fn a_plain_pair_is_the_sum_and_its_rounding() {
        let (mut q, mut lo) = (0.0, 0.0);
        add_pair_plain(&mut q, &mut lo, 1.0, ldexp(1.0, 30));
        add_pair_plain(&mut q, &mut lo, 1.0, 1.0);
        assert_eq!((q, lo), (ldexp(1.0, 60), 1.0));
        add_pair_plain(&mut q, &mut lo, 1.0, 1.0);
        assert_eq!((q, lo), (ldexp(1.0, 60), 2.0));
        add_pair_plain(&mut q, &mut lo, 0.5, 3.0);
        assert_eq!((q, lo), (ldexp(1.0, 58) + 9.0, 0.5));
        add_pair_plain(&mut q, &mut lo, 0.25, 0.0);
        assert_eq!((q, lo), (ldexp(1.0, 54), 0.03125));
    }

    /// The pairs' bound is `k |lo_u| + k² u Q`, `u = ε/2`, plus the two
    /// differences': at `k = 4`, `lo_u = -8`, `Q = 2^60` and differences
    /// `2^10` and `20`, `32 + 2^11 + 2^10 + 20`.
    #[test]
    fn the_pairs_bound_is_each_rounding_it_names() {
        let q = ldexp(1.0, 60);
        let (got, bound) =
            window_pair(q, Some(12.0), q - ldexp(1.0, 10), Some(-8.0), 1.0, Some(4)).unwrap();
        assert_eq!((got, bound), (1044.0, 32.0 + 2048.0 + 1024.0 + 20.0));
    }

    /// A window's sum keeps a digit strictly above `64 ε` of its bound, or
    /// of the live sum it was taken from, and not at it.
    #[test]
    fn a_window_keeps_a_digit_strictly_above_its_bound() {
        let at = ldexp(1.0, 52);
        let above = f64::from_bits(64.0f64.to_bits() + 1);
        assert!(!pair_keeps_digit(64.0, at));
        assert!(pair_keeps_digit(above, at));
        assert!(!window_keeps_digit(64.0, at));
        assert!(window_keeps_digit(above, at));
    }

    /// Kish's count `W² / (q 4^s)` in closed form at scale 0 and either
    /// side of it; 0 for a weight that is 0 or subnormal (its last bits
    /// are gone), and none where the sum is not above 0.
    #[test]
    fn a_count_is_the_weight_squared_over_the_sum() {
        assert_eq!(count(6.0, 4.0, 0), Some(9.0));
        assert_eq!(count(3.0, 9.0, -2), Some(16.0));
        assert_eq!(count(12.0, 4.0, 2), Some(2.25));
        assert_eq!(count(0.0, 4.0, 0), Some(0.0));
        assert_eq!(count(0.0, 4.0, 3), Some(0.0));
        let tiny = 5e-324;
        assert_eq!(count(tiny, 1.0, -1074), Some(0.0));
        assert_eq!(count(f64::MIN_POSITIVE, 1.0, -1022), Some(1.0));
        for q in [0.0, -1.0] {
            for s in [0, 3] {
                assert_eq!(count(1.0, q, s), None, "q {q}, s {s}");
                assert_eq!(count(tiny, q, s), None, "q {q}, s {s}");
            }
        }
    }

    /// `Q / W`, `Q = q 4^s`, is the weight of a row in Kish's sense: none
    /// where either is not above 0, where `W` is subnormal, and, for the
    /// share, where the ratio is not a positive double.
    #[test]
    fn a_rows_weight_is_the_sum_over_the_weight() {
        for (w, q, s, want) in [
            (4.0, 8.0, 0, 2.0),
            (8.0, 4.0, 2, 8.0),
            (2.0, 4.0, -2, 0.125),
        ] {
            assert_eq!(per_weight(w, q, s), Some(want), "{w} {q} {s}");
            assert_eq!(share_of(q, s, w), Some(want), "{w} {q} {s}");
        }
        for (w, q) in [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)] {
            assert_eq!(per_weight(w, q, 0), None, "{w} {q}");
            assert_eq!(share_of(q, 0, w), None, "{w} {q}");
        }
        assert_eq!(per_weight(5e-324, 1.0, -1074), None);
        assert!(per_weight(f64::MIN_POSITIVE, 1.0, -1022).is_some());
        // Past the doubles above and below.
        assert_eq!(share_of(1e300, 0, 1e-300), None);
        assert_eq!(share_of(1e-300, 0, 1e300), None);
    }

    /// The sum as a double is `q 4^s`.
    #[test]
    fn a_sums_value_is_q_at_its_power_of_four() {
        assert_eq!(value(3.0, 3), 192.0);
        assert_eq!(value(192.0, -3), 3.0);
        assert_eq!(value(5.0, 0), 5.0);
        assert_eq!(value(1.0, -600), 0.0, "below the doubles");
    }

    /// A window's size where its sum of squares keeps no digit is the rows
    /// learned since the snapshot (`W² / n` for a sum of that size), and
    /// none without a count or without a row.
    #[test]
    fn a_window_without_a_digit_reads_its_count_of_rows() {
        assert_eq!(window_rows(9, Some(5)), Some(4.0));
        assert_eq!(window_rows(9, Some(9)), Some(0.0));
        assert_eq!(window_rows(9, None), None);
        assert_eq!(window_sum(10.0, (7.0, true), 6, Some(2)), 7.0);
        assert_eq!(window_sum(10.0, (7.0, false), 6, Some(2)), 25.0);
        assert_eq!(window_sum(10.0, (7.0, false), 6, Some(6)), 0.0);
        assert_eq!(window_sum(10.0, (7.0, false), 6, None), 0.0);
    }

    fn kept(q: &[f64], s: &[i32]) -> Squares {
        Squares {
            q: q.to_vec(),
            s: s.to_vec(),
        }
    }

    /// Weights that are no weight (0, negative, not finite) start a count
    /// at 0, at no power of two.
    #[test]
    fn a_set_started_from_no_weight_is_empty() {
        for w in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(Squares::as_counts(&[w]), kept(&[0.0], &[0]), "{w}");
        }
    }

    /// The set is kept while asked for: off empties it, on starts it from
    /// the weights as counts, and on again leaves the sums as they are.
    #[test]
    fn a_set_is_kept_while_the_floor_reads_it() {
        let mut sq = Squares::default();
        assert!(!sq.is_on() && squares_off(&sq));
        sq.set_on(false, &[2.0]);
        assert!(!sq.is_on());
        sq.set_on(true, &[2.0]);
        assert_eq!(sq, Squares::as_counts(&[2.0]));
        assert!(sq.is_on() && !squares_off(&sq));
        sq.set_on(true, &[9.0]);
        assert_eq!(sq, Squares::as_counts(&[2.0]));
        sq.set_on(false, &[9.0]);
        assert_eq!(sq, Squares::default());
    }

    /// Two rows of weight 3 are a Kish size of 2 (`36 / 18`): a floor reads
    /// that size where the sums are kept, the one the row already holds
    /// where it holds one, and the weight where they are not kept.
    #[test]
    fn a_floor_reads_the_size_where_the_sums_are_kept() {
        let off = Squares::default();
        assert!(off.meets(0, 2.0, 2.0));
        assert!(!off.meets(0, 1.99, 2.0));
        assert!(!off.meets_reported(&[5.0], 0, 2.0, 3.0));
        let on = kept(&[18.0], &[0]);
        assert!(on.meets(0, 6.0, 2.0));
        assert!(!on.meets(0, 6.0, 3.0));
        assert!(on.meets_reported(&[], 0, 6.0, 2.0));
        assert!(!on.meets_reported(&[], 0, 6.0, 3.0));
        assert!(on.meets_reported(&[5.0], 0, 6.0, 3.0));
        assert!(!on.meets_reported(&[1.0], 0, 6.0, 2.0));
    }

    /// The sizes are written out where the sums are kept, and `out` is left
    /// empty where they are not.
    #[test]
    fn sizes_are_written_where_the_sums_are_kept() {
        let mut out = vec![7.0];
        assert!(!Squares::default().counts_into(&[6.0], &mut out));
        assert!(out.is_empty());
        let mut out = vec![7.0];
        assert!(kept(&[18.0, 0.0], &[0, 0]).counts_into(&[6.0, 0.0], &mut out));
        assert_eq!(out, [2.0, 0.0]);
    }

    /// Each operation on a set moves only its own tracker's sum: a row
    /// carried adds its square after the decay, one not carried decays
    /// alone, `clear` starts the tracker again, and `decay` adds no row.
    #[test]
    fn each_tracker_is_aged_by_its_own_rows() {
        let mut sq = kept(&[4.0, 4.0], &[0, 0]);
        sq.age(|j| j == 0, 0.5, 3.0);
        assert_eq!(sq, kept(&[10.0, 1.0], &[0, 0]));
        sq.add_to(1, 1.0, 2.0);
        assert_eq!(sq, kept(&[10.0, 5.0], &[0, 0]));
        sq.decay(0, 0.5);
        assert_eq!(sq, kept(&[2.5, 5.0], &[0, 0]));
        sq.clear(1);
        assert_eq!(sq, kept(&[2.5, 0.0], &[0, 0]));
        assert_eq!(sq.count(0, 5.0), 10.0);
        assert_eq!(sq.count(1, 5.0), 0.0);
        assert_eq!(sq.share(0, 5.0), Some(0.5));
        assert_eq!(sq.share(1, 5.0), None);
    }

    /// The sums are the weights' own only where every tracker's sum is its
    /// weight to the bit at no power of two, one a weight.
    #[test]
    fn sums_that_are_the_weights_say_nothing_more() {
        let sq = kept(&[1.0, 2.0], &[0, 0]);
        assert!(sq.is_weights(&[1.0, 2.0]));
        assert!(!sq.is_weights(&[1.0, 3.0]));
        assert!(!sq.is_weights(&[1.0]));
        assert!(!sq.is_weights(&[1.0, 2.0, 3.0]));
        assert!(!kept(&[1.0], &[1]).is_weights(&[1.0]));
        assert!(sq.is_weight(0, 1.0) && sq.is_weight(1, 2.0));
        assert!(!sq.is_weight(1, 1.0));
        assert!(!kept(&[1.0], &[1]).is_weight(0, 1.0));
    }

    /// A loaded set is whole: none kept, or one sum a tracker, each at
    /// least 0, finite, at a power of two a weight makes.
    #[test]
    fn a_loaded_set_is_whole() {
        assert!(Squares::default().fits(3));
        assert!(kept(&[0.0, 2.0], &[0, 1200]).fits(2));
        assert!(!kept(&[0.0, 2.0], &[0, 0]).fits(3));
        for bad in [-1.0, f64::INFINITY, f64::NAN] {
            assert!(!kept(&[2.0, bad], &[0, 0]).fits(2), "{bad}");
        }
        assert!(!kept(&[2.0, 2.0], &[0, 1201]).fits(2));
        assert!(scale_fits(1200) && scale_fits(-1200));
        assert!(!scale_fits(1201) && !scale_fits(-1201));
        assert!(is_zero(&0) && !is_zero(&1) && !is_zero(&-1));
    }

    /// A sum written at its power of two loads as it was; one at a power no
    /// weight makes is refused.
    #[test]
    fn a_sum_loads_at_the_power_it_was_written_at() {
        for k in [
            KishSum { q: None, s: 0 },
            KishSum { q: Some(2.0), s: 0 },
            KishSum {
                q: Some(2.0),
                s: -600,
            },
        ] {
            let bytes = rmp_serde::to_vec(&k).unwrap();
            assert_eq!(rmp_serde::from_slice::<KishSum>(&bytes).unwrap(), k);
        }
        let bytes = rmp_serde::to_vec(&(2.0, 5000)).unwrap();
        assert!(rmp_serde::from_slice::<KishSum>(&bytes).is_err());
        let missing = rmp_serde::to_vec(&[None::<f64>]).unwrap();
        assert!(rmp_serde::from_slice::<Squares>(&missing).is_err());
    }
}
