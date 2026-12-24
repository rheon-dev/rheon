//! The store a quantile fit's served level is read from
//! ([`crate::robust`]'s `quantile_level`): a sketch of signed values read
//! about a point `c`, which is the fit as it stands.
//!
//! The buckets are [`SignedEwQuantile`](super::SignedEwQuantile)'s, 32 an
//! octave of the magnitude and the same band a sign half, without the tracked
//! median and MAD window, which nothing reads here.

use serde::{Deserialize, Serialize};

use super::{IQR_BAND_OCTAVES, Line, PRUNE, RENORM, Side32, SignedPos, index32, one_side_buckets};

/// Weighted signed values in buckets, decayed alike.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LevelSketch {
    neg: Side32,
    pos: Side32,
    zero: f64,
    /// The decay since the buckets were last rescaled: a stored weight times
    /// `scale` is the weight.
    scale: f64,
}

/// A bucket of weight and the midpoint of its weight on the running sum.
type Mid = (SignedPos, f64);

/// `Σ w`, four lanes at a time.
fn sum(w: &[f64]) -> f64 {
    let (four, rest) = w.as_chunks::<4>();
    let mut s = [0.0; 4];
    for f in four {
        for (a, b) in s.iter_mut().zip(f) {
            *a += b;
        }
    }
    (s[0] + s[2]) + (s[1] + s[3]) + rest.iter().sum::<f64>()
}

impl LevelSketch {
    /// No value held, each half bucketing its magnitudes in units of its own
    /// anchor: 1 where the caller has no typical magnitude to give.
    pub(crate) fn new(neg_anchor: f64, pos_anchor: f64) -> Self {
        let side = |a: f64| {
            let mut s = Side32::new(true);
            s.anchor_at(a);
            s
        };
        Self {
            neg: side(neg_anchor),
            pos: side(pos_anchor),
            zero: 0.0,
            scale: 1.0,
        }
    }

    fn total(&self) -> f64 {
        self.neg.total + self.zero + self.pos.total
    }

    /// The weight held, decayed to now.
    pub(crate) fn weight(&self) -> f64 {
        self.total() * self.scale
    }

    pub(crate) fn age(&mut self, lam: f64) {
        self.scale *= lam;
        if self.scale < RENORM {
            self.rescale();
        }
    }

    /// The buckets at their weights to now, those of a share under [`PRUNE`]
    /// let go.
    fn rescale(&mut self) {
        let s = self.scale;
        self.zero *= s;
        self.neg.buckets.iter_mut().for_each(|b| *b *= s);
        self.pos.buckets.iter_mut().for_each(|b| *b *= s);
        self.scale = 1.0;
        let total = self.zero + sum(&self.neg.buckets) + sum(&self.pos.buckets);
        let floor = PRUNE * total;
        self.neg.prune_and_rebuild(floor);
        self.pos.prune_and_rebuild(floor);
        if self.zero <= floor {
            self.zero = 0.0;
        }
    }

    /// A finite value `v` at a finite weight `w` above 0; any other is not
    /// held.
    pub(crate) fn add(&mut self, v: f64, w: f64) {
        if !(v.is_finite() && w > 0.0 && w.is_finite()) {
            return;
        }
        let q = w / self.scale;
        if q.is_finite() {
            self.put(v, q);
        } else {
            self.rescale();
            self.put(v, w);
        }
    }

    /// `v` at the stored weight `s`.
    fn put(&mut self, v: f64, s: f64) {
        let side = if v < 0.0 {
            &mut self.neg
        } else {
            &mut self.pos
        };
        let mag = side.in_anchor_units(v.abs());
        if mag < f64::MIN_POSITIVE {
            self.zero += s;
        } else {
            side.add_scaled(mag, s, IQR_BAND_OCTAVES);
        }
    }

    fn line(&self) -> Line<'_> {
        Line {
            neg: &self.neg,
            pos: &self.pos,
            zero: self.zero,
        }
    }

    /// Every value moved by `by`, each bucket's weight at its representative.
    /// The half that `by` points to goes first, so the mirrored values moved
    /// the other way are put in the same order.
    pub(crate) fn moved(&self, by: f64) -> Self {
        let anchor = |s: &Side32| s.anchor.unwrap_or(1.0);
        let mut to = Self::new(anchor(&self.neg), anchor(&self.pos));
        to.scale = self.scale;
        let line = self.line();
        let mut put = |at: SignedPos| {
            let w = line.weight_at(at);
            if w > 0.0 {
                to.put(line.value_at(at) + by, w);
            }
        };
        let neg = |i: i32| SignedPos::Neg(self.neg.lo + i);
        let pos = |i: i32| SignedPos::Pos(self.pos.lo + i);
        let (n, p) = (self.neg.buckets.len() as i32, self.pos.buckets.len() as i32);
        if by < 0.0 {
            (0..n).for_each(|i| put(neg(i)));
            put(SignedPos::Zero);
            (0..p).for_each(|i| put(pos(i)));
        } else {
            (0..p).for_each(|i| put(pos(i)));
            put(SignedPos::Zero);
            (0..n).for_each(|i| put(neg(i)));
        }
        to
    }

    /// The first bucket whose value may be past `c`, and the weight under it.
    /// Of the buckets on `c`'s side the shorter run is summed.
    fn start(&self, c: f64) -> (SignedPos, f64) {
        let side = if c < 0.0 { &self.neg } else { &self.pos };
        let mag = side.in_anchor_units(c.abs());
        let n = side.buckets.len();
        // The buckets of `c`'s side nearer 0 than `c`'s own.
        let near = if mag < f64::MIN_POSITIVE {
            0
        } else {
            (i64::from(index32(mag)) - i64::from(side.lo)).clamp(-1, n as i64)
        };
        if c > 0.0 && n > 0 {
            let near = near.max(0) as usize;
            let under = if 2 * near <= n {
                self.neg.total + self.zero + sum(&side.buckets[..near])
            } else {
                self.total() - sum(&side.buckets[near..])
            };
            // Past the last bucket: from the last, whose value is under `c`.
            if near == n {
                let last = side.buckets[n - 1];
                return (SignedPos::Pos(side.end()), under - last);
            }
            return (SignedPos::Pos(side.lo + near as i32), under);
        }
        if c < 0.0 && n > 0 && mag >= f64::MIN_POSITIVE && near >= 0 {
            // In the order of the values the far buckets come first.
            let at = (near as usize).min(n - 1);
            let under = if 2 * at >= n {
                sum(&side.buckets[at + 1..])
            } else {
                side.total - sum(&side.buckets[..=at])
            };
            return (SignedPos::Neg(side.lo + at as i32), under);
        }
        (SignedPos::Zero, self.neg.total)
    }

    /// The buckets of weight either side of `c`: the last whose value is at
    /// most `c` and the first past it.
    fn around(&self, c: f64) -> (Option<Mid>, Option<Mid>) {
        let line = self.line();
        let (at, mut cum) = self.start(c);
        let mut under = line.prev_nz(at).map(|p| (p, cum - 0.5 * line.weight_at(p)));
        let mut at = Some(at);
        while let Some(p) = at {
            let w = line.weight_at(p);
            if w > 0.0 {
                let mid = (p, cum + 0.5 * w);
                if line.value_at(p) > c {
                    return (under, Some(mid));
                }
                under = Some(mid);
                cum += w;
            }
            at = line.next(p);
        }
        (under, None)
    }

    /// `kept(d) (Q_τ − c)`, `d = F(c) − τ`: `Q_τ` the weighted `τ`-quantile,
    /// each bucket at the midpoint of its own weight and linear between two,
    /// and `F` its exact inverse, so that `d` is 0 where `Q_τ` is `c` and has
    /// the sign of `c − Q_τ` everywhere. 0 while nothing is held.
    ///
    /// `Q_τ` is walked to from `c`, and not looked for where `kept` is 0.
    pub(crate) fn off(&self, c: f64, tau: f64, kept: impl Fn(f64) -> f64) -> f64 {
        let total = self.total();
        if !(total > 0.0 && total.is_finite() && c.is_finite()) {
            return 0.0;
        }
        let line = self.line();
        let (mut under, mut over) = self.around(c);
        let value = |m: Mid| (line.value_at(m.0), m.1);
        let below = match (under.map(value), over.map(value)) {
            (Some((a, at_a)), Some((b, at_b))) => at_a + (at_b - at_a) * ((c - a) / (b - a)),
            (Some((a, at_a)), None) if a == c => at_a,
            (Some(_), None) => total,
            (None, _) => 0.0,
        };
        let share = kept(below / total - tau);
        if share <= 0.0 {
            return 0.0;
        }
        let target = tau * total;
        while let Some((p, mid)) = over
            && mid < target
        {
            under = over;
            over = line
                .next_nz(p)
                .map(|n| (n, mid + 0.5 * (line.weight_at(p) + line.weight_at(n))));
        }
        while let Some((p, mid)) = under
            && mid >= target
        {
            over = under;
            under = line
                .prev_nz(p)
                .map(|n| (n, mid - 0.5 * (line.weight_at(p) + line.weight_at(n))));
        }
        let q = super::super::between_midpoints(under.map(value), over.map(value), target);
        q.map_or(0.0, |q| share * (q - c))
    }

    /// Whether a restored sketch is one this build writes.
    pub(crate) fn has_shape(&self) -> bool {
        let side = |s: &Side32| {
            s.has_shape()
                && s.anchor.is_some()
                && s.buckets.len() <= one_side_buckets(IQR_BAND_OCTAVES)
        };
        side(&self.neg)
            && side(&self.pos)
            && self.zero.is_finite()
            && self.zero >= 0.0
            && self.scale > 0.0
            && self.scale <= 1.0
    }

    pub(crate) fn held_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + (self.neg.buckets.len() + self.pos.buckets.len()) * std::mem::size_of::<f64>())
            as u64
    }
}

#[cfg(test)]
mod tests;
