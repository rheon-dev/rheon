//! A segment's sums ([`Acc`]) and how two segments are joined ([`then`],
//! [`then_by`]): moved from `windows.rs` unchanged (task 561), so that file
//! stays under the source cap.

use super::{DecayMemo, Direction, KernelDef};

/// Per operator, a segment's sums: the mass-weighted value, the mass and
/// the rows with a value. For a sum or a rate `s` is the decayed sum and
/// `w` unused. For a variance (task 212) `s` is the mean itself, `hi` of a
/// compensated pair with `lo` (`rheon_core::comp`), `w` the mass `V1`,
/// `q` the mass-weighted squared deviations from the mean `M2`, and `e`
/// the masses' products in pairs, `Σ_{i<j} m_i m_j = (V1² − V2) / 2`, kept
/// as a sum of its own so the count correction cancels nothing, and is 0,
/// not a rounding of 0, while one row carries the window; the three are zero
/// for every other statistic.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct Acc {
    pub(super) s: f64,
    pub(super) w: f64,
    pub(super) n: f64,
    pub(super) lo: f64,
    pub(super) q: f64,
    pub(super) e: f64,
}

impl Acc {
    /// Nothing in it: the sums of a row with no value of the operator, or of
    /// no row. A segment of nothing moves no anchor ([`then_by`]).
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.s == 0.0
            && self.w == 0.0
            && self.n == 0.0
            && self.lo == 0.0
            && self.q == 0.0
            && self.e == 0.0
    }

    /// A held value `x` of mass `m`: its sums as one row.
    #[inline]
    pub(super) fn held(x: f64, m: f64, var: bool) -> Acc {
        if var {
            Acc {
                s: x,
                w: m,
                n: 1.0,
                lo: 0.0,
                q: 0.0,
                e: 0.0,
            }
        } else {
            Acc {
                s: m * x,
                w: m,
                n: 1.0,
                ..Acc::default()
            }
        }
    }

    /// The sums seen `f` of a discount later: a variance's mean stays where
    /// it is, its masses scale, and their squares with `f²`.
    #[inline]
    pub(super) fn scaled(self, f: f64, var: bool) -> Acc {
        if var {
            Acc {
                s: self.s,
                lo: self.lo,
                w: f * self.w,
                n: self.n,
                q: f * self.q,
                e: f * (f * self.e),
            }
        } else {
            Acc {
                s: f * self.s,
                w: f * self.w,
                n: self.n,
                ..Acc::default()
            }
        }
    }

    /// Both segments' sums, seen from one time.
    #[inline]
    pub(super) fn plus(self, o: Acc, var: bool) -> Acc {
        if var {
            return merge(self, o);
        }
        Acc {
            s: self.s + o.s,
            w: self.w + o.w,
            n: self.n + o.n,
            ..Acc::default()
        }
    }

    /// The sums of a point-mass mean seen `f` of a discount later: the mean
    /// stays where it is and its weight scales by `f`.
    #[inline]
    pub(super) fn scaled_point(self, f: f64) -> Acc {
        Acc {
            s: self.s,
            w: f * self.w,
            n: self.n,
            ..Acc::default()
        }
    }

    /// Both point-mass mean segments joined at one anchor: `W = W_a + W_b`,
    /// `m = m_a + (m_b - m_a) * (W_b / W)`, using `(m_b - m_a) / W` for a
    /// single row (`W_b == 1.0`), Polars' own update for a row. It is not
    /// Polars' `ewm_mean(adjust=True)` to the bit: Polars decays by `1 − α`
    /// a row where this takes `exp2` of the distance, so the two part by a
    /// few ulps; the Python suite holds them to `1e-14` relative.
    ///
    /// An empty side takes the other's sums whatever their weight: a mean
    /// seen across a gap past the doubles' range keeps its value with a
    /// weight of 0, as [`Acc::scaled_point`] says, and the sums of no row
    /// are no mean to keep in its place (review 2026-12-05, THY-21: looking
    /// ahead from a null row, the mean read 0.0).
    #[inline]
    pub(super) fn plus_point(self, o: Acc) -> Acc {
        let n = self.n + o.n;
        if self.n == 0.0 {
            return Acc { n, ..o };
        }
        if o.w <= 0.0 {
            return Acc { n, ..self };
        }
        if self.w <= 0.0 {
            return Acc { n, ..o };
        }
        let w = self.w + o.w;
        let s = if o.w == 1.0 {
            self.s + (o.s - self.s) / w
        } else {
            self.s + (o.s - self.s) * (o.w / w)
        };
        Acc {
            s,
            w,
            n,
            ..Acc::default()
        }
    }

    /// Read from a stack's arena: three fields, or a variance-wide queue's
    /// six.
    #[inline]
    pub(super) fn read(v: &[f64], wide: bool) -> Acc {
        if wide {
            Acc {
                s: v[0],
                w: v[1],
                n: v[2],
                lo: v[3],
                q: v[4],
                e: v[5],
            }
        } else {
            Acc {
                s: v[0],
                w: v[1],
                n: v[2],
                ..Acc::default()
            }
        }
    }

    /// Written to a stack's arena, as [`Acc::read`] reads it.
    #[inline]
    pub(super) fn write(self, out: &mut [f64], wide: bool) {
        out[0] = self.s;
        out[1] = self.w;
        out[2] = self.n;
        if wide {
            out[3] = self.lo;
            out[4] = self.q;
            out[5] = self.e;
        }
    }
}

/// Two variance segments' sums as one, about their pooled mean: Chan, Golub
/// and LeVeque's pairwise update, `V1 = V1_a + V1_b`, `μ = μ_a + δ V1_b / V1`
/// and `M2 = M2_a + M2_b + δ² V1_a V1_b / V1` with `δ = μ_b − μ_a`, and the
/// pairs' products `e = e_a + e_b + V1_a V1_b`. No term
/// is a difference of two large sums, so a window of one value has `M2 = 0`
/// exactly at any level. The mean moves by its step as a compensated pair
/// (`rheon_core::comp`): a plain one stops `1/(2 V1_b/V1)` rounding steps
/// short of a value held row after row, and `M2` then settles on that gap's
/// square instead of decaying with its history. A segment of no mass moves
/// nothing but the row count, so it takes no step (`comp::add` says why);
/// an empty one is `Acc::default()`.
#[inline]
fn merge(a: Acc, b: Acc) -> Acc {
    let n = a.n + b.n;
    let q = a.q + b.q;
    let e = a.e + b.e;
    if b.w <= 0.0 {
        return Acc { n, q, e, ..a };
    }
    if a.w <= 0.0 {
        return Acc { n, q, e, ..b };
    }
    let w = a.w + b.w;
    let d = rheon_core::comp::dev(b.s, a.s, a.lo) + b.lo;
    let (mut hi, mut lo) = (a.s, a.lo);
    rheon_core::comp::add(&mut hi, &mut lo, d * (b.w / w));
    Acc {
        s: hi,
        lo,
        w,
        n,
        q: q + d * d * (a.w / w * b.w),
        e: e + a.w * b.w,
    }
}

/// `a` then `b`, `a` the earlier, each anchored at its own time: the sums
/// over both, anchored at the newer looking back and at the older looking
/// ahead, so a window's sums are always anchored at the row they are read
/// from or discounted to it once.
#[inline]
pub(super) fn then(
    k: &KernelDef,
    m: &mut DecayMemo,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
    var: bool,
) -> (Acc, f64) {
    then_by(k, k.discount_in(b_at - a_at, m), a, a_at, b, b_at, var)
}

/// [`then`] with the discount across the two anchors given: the operators
/// of a queue are folded at the same two anchors on a row, so the caller
/// takes it once.
///
/// Looking back, a newer segment that adds nothing (a row with no value of
/// the operator) leaves the sums where they are anchored: discounted to it
/// at each such row, a run of them 1,074 half-lives long took every mass to
/// 0 and a mean or a variance, a ratio of the masses that no discount
/// changes, to null (review 2026-11-23, WIN-8). Where the operators of a
/// queue share an anchor, [`then_by_moving`] keeps them together.
#[inline]
pub(super) fn then_by(
    k: &KernelDef,
    f: f64,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
    var: bool,
) -> (Acc, f64) {
    if k.direction == Direction::Backward && b.is_empty() {
        return (a, a_at);
    }
    then_by_moving(k, f, a, a_at, b, b_at, var)
}

/// [`then_by`] with the anchor moved whatever `b` holds: for a row whose
/// anchor its operators share, where some of them add to it.
#[inline]
pub(super) fn then_by_moving(
    k: &KernelDef,
    f: f64,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
    var: bool,
) -> (Acc, f64) {
    match k.direction {
        Direction::Backward => (a.scaled(f, var).plus(b, var), b_at),
        Direction::Forward => (a.plus(b.scaled(f, var), var), a_at),
    }
}

/// [`then_by`] for a point-mass mean (`Stat::PointMean`).
///
/// Looking ahead, its mirror: a nearer segment that adds nothing leaves
/// the sums where the later rows anchor them. Discounted to a null row
/// past the doubles' range their weight was 0, or a few bits of a
/// subnormal, and a mean, a ratio of weights, lost the proportion of the
/// rows after them (review 2026-12-05, THY-21).
#[inline]
pub(super) fn then_by_point(
    k: &KernelDef,
    f: f64,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
) -> (Acc, f64) {
    match k.direction {
        Direction::Backward if b.is_empty() => return (a, a_at),
        Direction::Forward if a.is_empty() => return (b, b_at),
        _ => {}
    }
    then_by_point_moving(k, f, a, a_at, b, b_at)
}

/// [`then_by_moving`] for a point-mass mean.
#[inline]
pub(super) fn then_by_point_moving(
    k: &KernelDef,
    f: f64,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
) -> (Acc, f64) {
    match k.direction {
        Direction::Backward => (a.scaled_point(f).plus_point(b), b_at),
        Direction::Forward => (a.plus_point(b.scaled_point(f)), a_at),
    }
}

/// [`then`] for a point-mass mean (`Stat::PointMean`).
#[inline]
pub(super) fn then_point(
    k: &KernelDef,
    m: &mut DecayMemo,
    a: Acc,
    a_at: f64,
    b: Acc,
    b_at: f64,
) -> (Acc, f64) {
    then_by_point(k, k.discount_in(b_at - a_at, m), a, a_at, b, b_at)
}
