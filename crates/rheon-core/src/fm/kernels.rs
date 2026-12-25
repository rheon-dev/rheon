//! `fm`'s passes over the features and the latents, written as plain loops
//! and run through [`crate::shrink::dispatch_simd`], so that each is compiled
//! for the widest lanes the CPU has. No pass fuses a multiply with an add, and
//! every sum is taken in the same four parts on every path, so the bits are
//! the same on all of them.

use super::scaler::{Row, knows, lost, off_centre, resolved};

/// [`super::scaler::Scaler::read`] about the mean, every scale taken as
/// known; whether some value alone would more than double its variance.
pub(super) struct ReadCentred<'a> {
    pub(super) x: &'a [f64],
    pub(super) center: &'a [f64],
    pub(super) offset: &'a [f64],
    pub(super) var: &'a [f64],
    pub(super) old: f64,
    pub(super) new: f64,
    pub(super) row: &'a mut Row,
}

impl pulp::WithSimd for ReadCentred<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> bool {
        let n = self.x.len();
        let (x, c, o, v) = (
            &self.x[..n],
            &self.center[..n],
            &self.offset[..n],
            &self.var[..n],
        );
        let Row {
            d, a, ac, u2, r, ..
        } = self.row;
        let (d, a, ac, u2, r) = (
            &mut d[..n],
            &mut a[..n],
            &mut ac[..n],
            &mut u2[..n],
            &mut r[..n],
        );
        let (old, new, both) = (self.old, self.new, self.old * self.new);
        let mut far = false;
        for i in 0..n {
            let from = x[i] - c[i];
            let di = resolved(from - o[i], x[i], c[i]);
            let var = old * v[i] + both * di * di;
            far |= new * di * di > v[i];
            let about = old * di;
            d[i] = di;
            a[i] = from;
            ac[i] = about;
            u2[i] = var;
            r[i] = if var > 0.0 { about / var } else { 0.0 };
        }
        far
    }
}

/// [`super::scaler::Scaler::read`] without an intercept: about 0, and
/// whether some value is far, as [`ReadCentred`].
pub(super) struct ReadRaw<'a> {
    pub(super) x: &'a [f64],
    pub(super) var: &'a [f64],
    pub(super) old: f64,
    pub(super) new: f64,
    pub(super) row: &'a mut Row,
}

impl pulp::WithSimd for ReadRaw<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> bool {
        let n = self.x.len();
        let (x, v) = (&self.x[..n], &self.var[..n]);
        let Row {
            d, a, ac, u2, r, ..
        } = self.row;
        let (d, a, ac, u2, r) = (
            &mut d[..n],
            &mut a[..n],
            &mut ac[..n],
            &mut u2[..n],
            &mut r[..n],
        );
        let mut far = false;
        for i in 0..n {
            let square = self.new * x[i] * x[i];
            let var = self.old * v[i] + square;
            far |= square > v[i];
            d[i] = x[i];
            a[i] = x[i];
            ac[i] = x[i];
            u2[i] = var;
            r[i] = if var > 0.0 { x[i] / var } else { 0.0 };
        }
        far
    }
}

/// The moments with the row in them at its own weight; whether a centre or a
/// scale is due to move.
pub(super) struct Learn<'a> {
    pub(super) x: &'a [f64],
    pub(super) center: &'a [f64],
    pub(super) d: &'a [f64],
    pub(super) offset: &'a mut [f64],
    pub(super) var: &'a mut [f64],
    pub(super) mad: &'a mut [f64],
    pub(super) known: &'a mut [f64],
    pub(super) old: f64,
    pub(super) new: f64,
    pub(super) rows: f64,
}

impl pulp::WithSimd for Learn<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> bool {
        let n = self.d.len();
        let (d, var, mad, known) = (
            &self.d[..n],
            &mut self.var[..n],
            &mut self.mad[..n],
            &mut self.known[..n],
        );
        let (old, new, rows) = (self.old, self.new, self.rows);
        let mut due = false;
        if self.offset.is_empty() {
            for i in 0..n {
                var[i] = old * var[i] + new * d[i] * d[i];
                mad[i] = old * mad[i] + new * d[i].abs();
            }
        } else {
            let (offset, both) = (&mut self.offset[..n], old * new);
            let (x, c) = (&self.x[..n], &self.center[..n]);
            for i in 0..n {
                // The mean takes the whole deviation, the spread the
                // resolved one ([`crate::comp::resolved`]).
                offset[i] += new * ((x[i] - c[i]) - offset[i]);
                var[i] = old * var[i] + both * d[i] * d[i];
                mad[i] = old * mad[i] + both * d[i].abs();
            }
            for i in 0..n {
                due |= off_centre(offset[i], var[i]);
            }
        }
        for i in 0..n {
            let bears = rows * mad[i] * mad[i];
            let (is, knew) = (knows(bears, var[i]), known[i] > 0.0);
            due |= if knew {
                lost(bears, var[i], known[i])
            } else {
                is
            };
            known[i] = if knew & is { var[i] } else { known[i] };
        }
        due
    }
}

/// The parts a sum over a latent vector is taken in.
const PARTS: usize = 4;

/// `Σ f(s, v)` over two vectors, in [`PARTS`] parts.
#[inline(always)]
pub(super) fn sum(s: &[f64], v: &[f64], f: impl Fn(f64, f64) -> f64) -> f64 {
    let mut acc = [0.0; PARTS];
    let ((sc, sr), (vc, vr)) = (s.as_chunks::<PARTS>(), v.as_chunks::<PARTS>());
    for (s, v) in sc.iter().zip(vc) {
        for q in 0..PARTS {
            acc[q] += f(s[q], v[q]);
        }
    }
    for (q, (&s, &v)) in sr.iter().zip(vr).enumerate() {
        acc[q] += f(s, v);
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// `s += a v`.
#[inline(always)]
fn add(s: &mut [f64], a: f64, v: &[f64]) {
    for (s, &v) in s.iter_mut().zip(v) {
        *s += a * v;
    }
}

/// The latents' shape: `p` features, `f` fields, `k` factors, feature `i` in
/// field `field[i]` (0 for the plain machine, whose list is empty), and the
/// blocks `i·f + g` some pair reads.
#[derive(Clone, Copy)]
pub(super) struct Shape<'a> {
    pub(super) f: usize,
    pub(super) k: usize,
    pub(super) field: &'a [u32],
    pub(super) read: &'a [bool],
}

impl Shape<'_> {
    #[inline(always)]
    pub(super) fn field(&self, i: usize) -> usize {
        if self.f == 1 {
            0
        } else {
            self.field[i] as usize
        }
    }
}

/// What the score's pass leaves for the step.
#[derive(Debug, Default)]
pub(super) struct Pairs {
    /// `S_{g,h} = Σ_{i in g} v_{i,h} a_i`, `k` numbers at `(g·f + h)·k`.
    pub(super) s: Vec<f64>,
    /// `T_{g,h} = Σ_{i in g} |v_{i,h}|² u2_i`, at `g·f + h`.
    pub(super) t: Vec<f64>,
    /// `|v_{i,h}|²`, at `i·f + h`.
    pub(super) n: Vec<f64>,
    /// `|S_{g,h}|²`, as `s`.
    pub(super) s2: Vec<f64>,
}

/// `Σ_{i<j} ⟨v_{i,f_j}, v_{j,f_i}⟩ a_i a_j`, in `O(pfk)`:
///
/// ```text
/// ½ [ Σ_{g,h} ⟨S_{g,h}, S_{h,g}⟩ − Σ_i |v_{i,f_i}|² a_i² ]
/// ```
pub(super) struct Score<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) v: &'a [f64],
    pub(super) a: &'a [f64],
    pub(super) u2: &'a [f64],
    pub(super) out: &'a mut Pairs,
}

impl pulp::WithSimd for Score<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> f64 {
        let Shape { f, k, read, .. } = self.shape;
        let Pairs { s, t, n, s2 } = self.out;
        s.clear();
        s.resize(f * f * k, 0.0);
        t.clear();
        t.resize(f * f, 0.0);
        n.resize(self.a.len() * f, 0.0);
        let mut own = 0.0;
        for (i, (&a, &u2)) in self.a.iter().zip(self.u2).enumerate() {
            let g = self.shape.field(i);
            for h in 0..f {
                let b = i * f + h;
                if !read[b] {
                    n[b] = 0.0;
                    continue;
                }
                let (v, at) = (&self.v[b * k..][..k], g * f + h);
                add(&mut s[at * k..][..k], a, v);
                n[b] = sum(v, v, |x, y| x * y);
                t[at] += n[b] * u2;
            }
            own += n[i * f + g] * a * a;
        }
        s2.clear();
        s2.extend(s.chunks_exact(k).map(|s| sum(s, s, |x, y| x * y)));
        let mut all = 0.0;
        for g in 0..f {
            all += s2[g * f + g];
            for h in g + 1..f {
                let (gh, hg) = (&s[(g * f + h) * k..][..k], &s[(h * f + g) * k..][..k]);
                all += 2.0 * sum(gh, hg, |x, y| x * y);
            }
        }
        0.5 * (all - own)
    }
}

/// `|C_{i,h}|²` for every block, `C_{i,h} = Σ_{j ≠ i, j in h} v_{j,f_i} a_j`
/// what the pairs of feature `i` with field `h` multiply `v_{i,h}` by.
pub(super) struct Partners<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) v: &'a [f64],
    pub(super) a: &'a [f64],
    pub(super) s: &'a [f64],
    pub(super) out: &'a mut Vec<f64>,
}

impl pulp::WithSimd for Partners<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Shape { f, k, read, .. } = self.shape;
        self.out.resize(self.a.len() * f, 0.0);
        for (i, &a) in self.a.iter().enumerate() {
            let g = self.shape.field(i);
            for h in 0..f {
                let b = i * f + h;
                self.out[b] = if read[b] {
                    let own = if h == g { a } else { 0.0 };
                    let s = &self.s[(h * f + g) * k..][..k];
                    sum(s, &self.v[b * k..][..k], |s, v| {
                        let c = s - own * v;
                        c * c
                    })
                } else {
                    0.0
                };
            }
        }
    }
}

/// `Σ_{i,h} z_i² |C_{i,h}|² / D_{i,h}`, and `D_{i,h} = s_y + σ_0 T_{i,h}` in
/// `d`, its sign turned where `T` is 0: there `C` is 0 too, whatever its
/// bound, and the block takes the penalty's step alone. `|C|²` is read from `partners`, or, for `bound`, is at most what is
/// written there from the score's own sums: `|S − a v|² <= 2 (|S|² + a² |v|²)`.
pub(super) struct Steep<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) row: &'a Row,
    pub(super) pairs: &'a Pairs,
    pub(super) sy: f64,
    pub(super) pair: f64,
    pub(super) bound: bool,
    pub(super) partners: &'a mut Vec<f64>,
    pub(super) d: &'a mut Vec<f64>,
    pub(super) term: &'a mut Vec<f64>,
}

impl Steep<'_> {
    #[inline(always)]
    fn run(self, f: usize, field: impl Fn(usize) -> usize) -> f64 {
        let p = self.row.a.len();
        let (a, ac, r, u2) = (
            &self.row.a[..p],
            &self.row.ac[..p],
            &self.row.r[..p],
            &self.row.u2[..p],
        );
        let (n, t, s2) = (&self.pairs.n[..p * f], &self.pairs.t, &self.pairs.s2);
        for v in [&mut *self.partners, &mut *self.d, &mut *self.term] {
            v.resize(p * f, 0.0);
        }
        let (c2, d, term) = (
            &mut self.partners[..p * f],
            &mut self.d[..p * f],
            &mut self.term[..p * f],
        );
        for i in 0..p {
            let (g, z2) = (field(i), ac[i] * r[i]);
            for h in 0..f {
                let (b, at) = (i * f + h, h * f + g);
                let own = if h == g { n[b] } else { 0.0 };
                let others = t[at] - own * u2[i];
                let of = if others > 0.0 {
                    self.sy + self.pair * others
                } else {
                    -self.sy
                };
                let most = 2.0 * (s2[at] + a[i] * a[i] * own);
                c2[b] = if self.bound { most } else { c2[b] };
                d[b] = of;
                term[b] = if of > 0.0 { z2 * c2[b] / of } else { 0.0 };
            }
        }
        sum(term, term, |t, _| t)
    }
}

impl pulp::WithSimd for Steep<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> f64 {
        let Shape { f, field, .. } = self.shape;
        if f == 1 {
            self.run(1, |_| 0)
        } else {
            self.run(f, |i| field[i] as usize)
        }
    }
}

/// `w_i ← w_i − slope r_i − shrink w_i`; what holding the intercept at the
/// centre and not the mean adds to it, and the sum of `|w_i|`, which is
/// finite only where each is.
pub(super) struct Weights<'a> {
    pub(super) row: &'a Row,
    pub(super) slope: f64,
    pub(super) shrink: f64,
    pub(super) w: &'a mut [f64],
}

impl pulp::WithSimd for Weights<'_> {
    type Output = (f64, f64);

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> (f64, f64) {
        let p = self.w.len();
        let (a, ac, r) = (&self.row.a[..p], &self.row.ac[..p], &self.row.r[..p]);
        let (mut lift, mut size) = ([0.0; PARTS], [0.0; PARTS]);
        for (i, w) in self.w.iter_mut().enumerate() {
            let by = self.slope * r[i] + self.shrink * *w;
            *w -= by;
            lift[i % PARTS] += (a[i] - ac[i]) * by;
            size[i % PARTS] += w.abs();
        }
        let all = |v: [f64; PARTS]| (v[0] + v[1]) + (v[2] + v[3]);
        (all(lift), all(size))
    }
}

/// What [`Update`] multiplies each block by, from its `D` in `keep`:
/// `step = rate r_i / D`, 0 where `D` is turned (`s_y` alone may be small
/// enough to overflow it), and `keep = 1 − shrink / D + step a_i` (the last
/// term where `S_{h,f_i}` has the block's own part). Returned, a bound on
/// the sum of the new `|v_{i,h}|² / 2`, finite only where each latent is:
/// `|v'|² <= 2 (keep² |v|² + step² |S|²)`.
pub(super) struct Blocks<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) row: &'a Row,
    pub(super) n: &'a [f64],
    pub(super) partners: &'a mut [f64],
    pub(super) rate: f64,
    pub(super) shrink: f64,
    pub(super) keep: &'a mut [f64],
    pub(super) step: &'a mut [f64],
}

impl Blocks<'_> {
    #[inline(always)]
    fn run(self, f: usize, field: impl Fn(usize) -> usize) -> f64 {
        let p = self.row.a.len();
        let (a, r, n) = (&self.row.a[..p], &self.row.r[..p], &self.n[..p * f]);
        let (keep, step, most) = (
            &mut self.keep[..p * f],
            &mut self.step[..p * f],
            &mut self.partners[..p * f],
        );
        for i in 0..p {
            let g = field(i);
            for h in 0..f {
                let b = i * f + h;
                let by = if keep[b] != 0.0 { 1.0 / keep[b] } else { 0.0 };
                let own = if h == g { a[i] } else { 0.0 };
                step[b] = self.rate * by.max(0.0) * r[i];
                keep[b] = 1.0 - self.shrink * by.abs() + step[b] * own;
                most[b] =
                    keep[b] * keep[b] * n[b] + step[b] * step[b] * (most[b] + own * own * n[b]);
            }
        }
        sum(most, most, |m, _| m)
    }
}

impl pulp::WithSimd for Blocks<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) -> f64 {
        let Shape { f, field, .. } = self.shape;
        if f == 1 {
            self.run(1, |_| 0)
        } else {
            self.run(f, |i| field[i] as usize)
        }
    }
}

/// `v_{i,h} ← keep v_{i,h} − step S_{h,f_i}` for every block a pair reads.
pub(super) struct Update<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) v: &'a mut [f64],
    pub(super) s: &'a [f64],
    pub(super) keep: &'a [f64],
    pub(super) step: &'a [f64],
}

impl pulp::WithSimd for Update<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Shape { f, k, read, .. } = self.shape;
        for i in 0..read.len() / f {
            let g = self.shape.field(i);
            for h in 0..f {
                let b = i * f + h;
                if !read[b] {
                    continue;
                }
                let (keep, step) = (self.keep[b], self.step[b]);
                let s = &self.s[(h * f + g) * k..][..k];
                for (v, &s) in self.v[b * k..][..k].iter_mut().zip(s) {
                    *v = keep * *v - step * s;
                }
            }
        }
    }
}

/// The slopes `Σ_{j ≠ i} ⟨v_{i,f_j}, v_{j,f_i}⟩ shift_j` a move of the
/// centres by `shift` adds to each weight, `scale_i` read on each feature's
/// latents (the caller's units), empty for 1.
pub(super) struct Slopes<'a> {
    pub(super) shape: Shape<'a>,
    pub(super) v: &'a [f64],
    pub(super) shift: &'a [f64],
    pub(super) scale: &'a [f64],
    pub(super) s: &'a mut Vec<f64>,
    pub(super) out: &'a mut Vec<f64>,
}

impl pulp::WithSimd for Slopes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Shape { f, k, read, .. } = self.shape;
        let scale = |i: usize| self.scale.get(i).copied().unwrap_or(1.0);
        self.s.clear();
        self.s.resize(f * f * k, 0.0);
        for (i, &by) in self.shift.iter().enumerate() {
            if by == 0.0 {
                continue;
            }
            let g = self.shape.field(i);
            for h in (0..f).filter(|h| read[i * f + h]) {
                add(
                    &mut self.s[(g * f + h) * k..][..k],
                    by * scale(i),
                    &self.v[(i * f + h) * k..][..k],
                );
            }
        }
        self.out.clear();
        for (i, &by) in self.shift.iter().enumerate() {
            let g = self.shape.field(i);
            let mut u = 0.0;
            for h in (0..f).filter(|h| read[i * f + h]) {
                let own = if h == g { by * scale(i) } else { 0.0 };
                u += sum(
                    &self.s[(h * f + g) * k..][..k],
                    &self.v[(i * f + h) * k..][..k],
                    |s, v| v * (s - own * v),
                );
            }
            self.out.push(scale(i) * u);
        }
    }
}

#[cfg(test)]
mod definition_tests;
