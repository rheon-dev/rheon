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

/// [`add`] where the sum's scale is not 0 or the weight leaves the range
/// at it: rare, so out of line.
#[cold]
#[inline(never)]
fn add_scaled(q: &mut f64, s: &mut i32, lam: f64, w: f64) {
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

/// The least scale a decay takes the sum to ([`add_scaled`]): `4^-1022`,
/// the square of the least normal double.
const MIN_DECAYED_SCALE: i64 = -1022;

/// `Q`, a double: 0 where it is below the doubles.
pub(crate) fn value(q: f64, s: i32) -> f64 {
    ldexp(q, 2 * i64::from(s))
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
/// the case a window without decay keeps for good: the gone row's square
/// stays in `Q` on every later row. Under decay the gone row's square fades
/// from `Q` and the subtraction's digits come back. Where the window's
/// rows weigh unevenly the count overstates the size; the exact size needs
/// the window's sum of squares kept with its rounding (a compensated pair),
/// a layout change of every windowed snapshot.
#[inline]
pub(crate) fn window_rows(rows_now: u64, rows_then: Option<u64>) -> Option<f64> {
    rows_then.map(|r| rows_now.saturating_sub(r) as f64)
}

/// The window's sum of squared weights for a view of its moments to carry:
/// `q = Q − f²·Q_u` where it keeps a digit ([`window_keeps_digit`]), else
/// `W_R² / n` with `n` the window's count of rows ([`window_rows`]), the sum
/// whose Kish size is that count, and 0 (no size) where there is no count
/// or no row. `w` is the window's weight, `W_R`, which the caller has found
/// to hold rows.
#[inline]
pub(crate) fn window_sum(w: f64, q: f64, q_now: f64, rows_now: u64, rows_then: Option<u64>) -> f64 {
    if window_keeps_digit(q, q_now) {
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
        match (self.q, self.s) {
            (q, 0) | (q @ None, _) => q.serialize(ser),
            (Some(q), s) => (q, s).serialize(ser),
        }
    }
}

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
}
