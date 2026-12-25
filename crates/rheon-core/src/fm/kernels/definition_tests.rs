//! Each pass of [`super`] against its definition, written out over the features
//! and the pairs of them. Every input is a small integer or a power of two, so
//! that the sums are exact however they are ordered, and the lengths stand on
//! both sides of the four parts a sum is taken in.

use super::*;
use crate::shrink::dispatch_simd;

/// Small integers from `-4..=4`, never 0, from a fixed sequence.
struct Ints(u64);

impl Ints {
    fn one(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let n = ((self.0 >> 33) % 8) as i64 - 4;
        if n >= 0 { (n + 1) as f64 } else { n as f64 }
    }

    fn many(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.one()).collect()
    }
}

/// A shape to try: `f` fields, `k` factors, feature `i` in `field[i]`.
struct Case {
    f: usize,
    k: usize,
    p: usize,
    /// Empty for the plain machine.
    field: Vec<u32>,
    /// Block `i·f + g` is read where some other feature is in field `g`.
    read: Vec<bool>,
    seed: u64,
}

impl Case {
    fn new(f: usize, k: usize, p: usize, seed: u64) -> Self {
        // In the field machine the last field has no feature where `f` is 4,
        // and the field before it one.
        let field: Vec<u32> = if f == 1 {
            Vec::new()
        } else {
            (0..p)
                .map(|i| match i {
                    2 if f > 2 => 2,
                    _ => (i % 2) as u32,
                })
                .collect()
        };
        let of = |i: usize| if f == 1 { 0 } else { field[i] as usize };
        let read = (0..p * f)
            .map(|b| (0..p).any(|j| j != b / f && of(j) == b % f))
            .collect();
        Case {
            f,
            k,
            p,
            field,
            read,
            seed,
        }
    }

    fn of(&self, i: usize) -> usize {
        if self.f == 1 {
            0
        } else {
            self.field[i] as usize
        }
    }

    fn shape(&self) -> Shape<'_> {
        Shape {
            f: self.f,
            k: self.k,
            field: &self.field,
            read: &self.read,
        }
    }

    /// The block `v_{i,h}`.
    fn block<'a>(&self, v: &'a [f64], i: usize, h: usize) -> &'a [f64] {
        &v[(i * self.f + h) * self.k..][..self.k]
    }

    fn ints(&self) -> Ints {
        Ints(self.seed)
    }
}

/// The shapes: the plain machine and the field one, `k` on both sides of 4 and
/// of 8, `p` on both sides of 4 and of 16.
fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut seed = 1;
    for f in [1, 2, 3, 4] {
        for k in [1, 3, 4, 5, 9] {
            for p in [1, 2, 3, 5, 6, 8, 17] {
                seed += 1;
                out.push(Case::new(f, k, p, seed));
            }
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `S_{g,h} = Σ_{i in g} v_{i,h} a_i` over the blocks that are read.
fn sums(case: &Case, v: &[f64], a: &[f64]) -> Vec<f64> {
    let mut s = vec![0.0; case.f * case.f * case.k];
    for (i, a) in a.iter().enumerate().take(case.p) {
        for h in 0..case.f {
            if case.read[i * case.f + h] {
                let at = (case.of(i) * case.f + h) * case.k;
                for q in 0..case.k {
                    s[at + q] += case.block(v, i, h)[q] * a;
                }
            }
        }
    }
    s
}

#[test]
fn sum_takes_f_over_every_pair_of_entries() {
    for n in 0..=21 {
        let mut ints = Ints(n as u64 + 7);
        let (s, v) = (ints.many(n), ints.many(n));
        let want: f64 = s.iter().zip(&v).map(|(s, v)| 3.0 * s + v * v).sum();
        assert_eq!(sum(&s, &v, |s, v| 3.0 * s + v * v), want, "n = {n}");
        assert_eq!(sum(&s, &v, |s, v| s * v), dot(&s, &v), "n = {n}");
    }
}

#[test]
fn add_adds_a_times_v() {
    for n in 1..=9 {
        let mut ints = Ints(n as u64 + 11);
        let (mut s, v) = (ints.many(n), ints.many(n));
        let want: Vec<f64> = s.iter().zip(&v).map(|(s, v)| s + 5.0 * v).collect();
        add(&mut s, 5.0, &v);
        assert_eq!(s, want, "n = {n}");
    }
}

#[test]
fn a_feature_is_in_its_field_and_in_field_0_of_the_plain_machine() {
    let read = [true; 9];
    let plain = Shape {
        f: 1,
        k: 2,
        field: &[],
        read: &read,
    };
    assert_eq!(plain.field(3), 0);
    let fields = Shape {
        f: 3,
        k: 2,
        field: &[2, 0, 1],
        read: &read,
    };
    assert_eq!(
        [fields.field(0), fields.field(1), fields.field(2)],
        [2, 0, 1]
    );
}

/// The score over the pairs: `Σ_{i<j} ⟨v_{i,f_j}, v_{j,f_i}⟩ a_i a_j`.
#[test]
fn the_score_is_the_sum_over_the_pairs() {
    for case in cases() {
        let mut ints = case.ints();
        let v = ints.many(case.p * case.f * case.k);
        let a = ints.many(case.p);
        let u2: Vec<f64> = (0..case.p).map(|i| (i % 3 + 1) as f64).collect();
        let mut out = Pairs::default();
        let got = dispatch_simd(Score {
            shape: case.shape(),
            v: &v,
            a: &a,
            u2: &u2,
            out: &mut out,
        });
        let mut want = 0.0;
        for i in 0..case.p {
            for j in i + 1..case.p {
                let (vi, vj) = (case.block(&v, i, case.of(j)), case.block(&v, j, case.of(i)));
                want += dot(vi, vj) * a[i] * a[j];
            }
        }
        let at = format!("f {} k {} p {}", case.f, case.k, case.p);
        assert_eq!(got, want, "{at}");

        // What the step reads of it.
        assert_eq!(out.s, sums(&case, &v, &a), "{at}");
        assert_eq!(out.t.len(), case.f * case.f, "{at}");
        assert_eq!(out.n.len(), case.p * case.f, "{at}");
        assert_eq!(out.s2.len(), case.f * case.f, "{at}");
        for g in 0..case.f {
            for h in 0..case.f {
                let t: f64 = (0..case.p)
                    .filter(|&i| case.of(i) == g && case.read[i * case.f + h])
                    .map(|i| dot(case.block(&v, i, h), case.block(&v, i, h)) * u2[i])
                    .sum();
                assert_eq!(out.t[g * case.f + h], t, "{at} T {g} {h}");
                let s = &out.s[(g * case.f + h) * case.k..][..case.k];
                assert_eq!(out.s2[g * case.f + h], dot(s, s), "{at} |S|² {g} {h}");
            }
        }
        for b in 0..case.p * case.f {
            let block = &v[b * case.k..][..case.k];
            let n = if case.read[b] { dot(block, block) } else { 0.0 };
            assert_eq!(out.n[b], n, "{at} |v|² {b}");
        }
    }
}

/// `C_{i,h} = Σ_{j ≠ i, j in h} v_{j,f_i} a_j`, what the pairs of feature `i`
/// with field `h` multiply `v_{i,h}` by.
#[test]
fn partners_are_the_squared_length_of_what_multiplies_each_block() {
    for case in cases() {
        let mut ints = case.ints();
        let v = ints.many(case.p * case.f * case.k);
        let a = ints.many(case.p);
        let s = sums(&case, &v, &a);
        let mut out = Vec::new();
        dispatch_simd(Partners {
            shape: case.shape(),
            v: &v,
            a: &a,
            s: &s,
            out: &mut out,
        });
        let at = format!("f {} k {} p {}", case.f, case.k, case.p);
        assert_eq!(out.len(), case.p * case.f, "{at}");
        for i in 0..case.p {
            for h in 0..case.f {
                let mut c = vec![0.0; case.k];
                for j in (0..case.p).filter(|&j| j != i && case.of(j) == h) {
                    for (q, c) in c.iter_mut().enumerate().take(case.k) {
                        *c += case.block(&v, j, case.of(i))[q] * a[j];
                    }
                }
                let want = if case.read[i * case.f + h] {
                    dot(&c, &c)
                } else {
                    0.0
                };
                assert_eq!(out[i * case.f + h], want, "{at} block {i} {h}");
            }
        }
    }
}

/// `D_{i,h} = s_y + σ_0 Σ_{j ≠ i, j in h} |v_{j,f_i}|² u2_j`, turned to `−s_y`
/// where no partner has a length, and the sum of `ac_i r_i |C_{i,h}|² / D_{i,h}`
/// over the blocks that are not turned; `|C|²` as given, or bounded by
/// `2 (|S_{h,f_i}|² + a_i² |v_{i,h}|²)` of the block's own part.
#[test]
fn the_steepness_is_the_sum_of_each_blocks_square_over_its_denominator() {
    for case in cases() {
        // A spread of 0 turns a block with no partner to -0, which is no
        // denominator either.
        for (sy, pair) in [(4.0, 2.0), (0.0, 2.0)] {
            for bound in [false, true] {
                steep(&case, sy, pair, bound);
            }
        }
    }
}

fn steep(case: &Case, sy: f64, pair: f64, bound: bool) {
    let mut ints = case.ints();
    let v = ints.many(case.p * case.f * case.k);
    let a = ints.many(case.p);
    let ac = ints.many(case.p);
    let r = ints.many(case.p);
    let u2: Vec<f64> = (0..case.p).map(|i| (i % 3 + 1) as f64).collect();
    let given: Vec<f64> = (0..case.p * case.f).map(|b| (b % 5 + 1) as f64).collect();
    let row = Row {
        a: a.clone(),
        ac: ac.clone(),
        r: r.clone(),
        u2: u2.clone(),
        ..Row::default()
    };
    let mut pairs = Pairs::default();
    dispatch_simd(Score {
        shape: case.shape(),
        v: &v,
        a: &a,
        u2: &u2,
        out: &mut pairs,
    });
    let (mut partners, mut d, mut term) = (given.clone(), Vec::new(), Vec::new());
    let got = dispatch_simd(Steep {
        shape: case.shape(),
        row: &row,
        pairs: &pairs,
        sy,
        pair,
        bound,
        partners: &mut partners,
        d: &mut d,
        term: &mut term,
    });
    let at = format!(
        "f {} k {} p {} sy {sy} bound {bound}",
        case.f, case.k, case.p
    );
    let mut want = 0.0;
    for i in 0..case.p {
        for h in 0..case.f {
            let b = i * case.f + h;
            let others: f64 = (0..case.p)
                .filter(|&j| j != i && case.of(j) == h)
                .map(|j| {
                    let vj = case.block(&v, j, case.of(i));
                    dot(vj, vj) * u2[j]
                })
                .sum();
            let of = if others > 0.0 {
                sy + pair * others
            } else {
                -sy
            };
            let c2 = if bound {
                let s = &pairs.s[(h * case.f + case.of(i)) * case.k..][..case.k];
                let own = if h == case.of(i) && case.read[b] {
                    let vi = case.block(&v, i, h);
                    dot(vi, vi)
                } else {
                    0.0
                };
                2.0 * (dot(s, s) + a[i] * a[i] * own)
            } else {
                given[b]
            };
            let t = if of > 0.0 {
                ac[i] * r[i] * c2 / of
            } else {
                0.0
            };
            assert_eq!(partners[b], c2, "{at} |C|² {i} {h}");
            assert_eq!(d[b].to_bits(), of.to_bits(), "{at} D {i} {h}");
            assert_eq!(term[b], t, "{at} term {i} {h}");
            want += t;
        }
    }
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{at}: {got} {want}"
    );
}

/// `w_i ← w_i − slope r_i − shrink w_i`, what holding the intercept at the
/// centre adds to it, `Σ (a_i − ac_i) Δ_i`, and `Σ |w_i|`.
#[test]
fn the_weights_step_and_leave_their_lift_and_size() {
    for p in 0..=21 {
        let mut ints = Ints(p as u64 + 13);
        let (a, ac, r) = (ints.many(p), ints.many(p), ints.many(p));
        let w0 = ints.many(p);
        let row = Row {
            a: a.clone(),
            ac: ac.clone(),
            r: r.clone(),
            ..Row::default()
        };
        let (slope, shrink) = (0.5, 0.25);
        let mut w = w0.clone();
        let (lift, size) = dispatch_simd(Weights {
            row: &row,
            slope,
            shrink,
            w: &mut w,
        });
        let (mut want_lift, mut want_size) = (0.0, 0.0);
        for i in 0..p {
            let by = slope * r[i] + shrink * w0[i];
            assert_eq!(w[i], w0[i] - by, "p {p} weight {i}");
            want_lift += (a[i] - ac[i]) * by;
            want_size += (w0[i] - by).abs();
        }
        assert_eq!((lift, size), (want_lift, want_size), "p {p}");
    }
}

/// From the denominators `D` of [`Steep`]: `step = rate r_i / D` where `D > 0`
/// and 0 where not, `keep = 1 − shrink / |D| + step a_i` (the last term where
/// the block's own part is in `S`), and the sum of
/// `keep² |v|² + step² (|C|² + own² |v|²)`, `own` being `a_i` where the block
/// is of its feature's field.
#[test]
fn each_block_is_given_what_the_update_multiplies_it_by() {
    let denominators = [2.0, -4.0, 0.0, 8.0, -2.0, 4.0, 1.0];
    for case in cases() {
        let mut ints = case.ints();
        let (a, r) = (ints.many(case.p), ints.many(case.p));
        let row = Row {
            a: a.clone(),
            r: r.clone(),
            ..Row::default()
        };
        let blocks = case.p * case.f;
        let n: Vec<f64> = (0..blocks).map(|b| (b % 3 + 1) as f64).collect();
        let c2: Vec<f64> = (0..blocks).map(|b| (b % 5 + 1) as f64).collect();
        let d: Vec<f64> = (0..blocks)
            .map(|b| denominators[b % denominators.len()])
            .collect();
        let (rate, shrink) = (0.5, 0.25);
        let (mut keep, mut step, mut partners) = (d.clone(), vec![f64::NAN; blocks], c2.clone());
        let got = dispatch_simd(Blocks {
            shape: case.shape(),
            row: &row,
            n: &n,
            partners: &mut partners,
            rate,
            shrink,
            keep: &mut keep,
            step: &mut step,
        });
        let at = format!("f {} k {} p {}", case.f, case.k, case.p);
        let mut want = 0.0;
        for i in 0..case.p {
            for h in 0..case.f {
                let b = i * case.f + h;
                let own = if h == case.of(i) { a[i] } else { 0.0 };
                let want_step = if d[b] > 0.0 { rate * r[i] / d[b] } else { 0.0 };
                let shrunk = if d[b] == 0.0 {
                    0.0
                } else {
                    shrink / d[b].abs()
                };
                let want_keep = 1.0 - shrunk + want_step * own;
                assert_eq!(step[b], want_step, "{at} step {i} {h}");
                assert_eq!(keep[b], want_keep, "{at} keep {i} {h}");
                want += want_keep * want_keep * n[b]
                    + want_step * want_step * (c2[b] + own * own * n[b]);
            }
        }
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{at}: {got} {want}"
        );
    }
}

/// `v_{i,h} ← keep v_{i,h} − step S_{h,f_i}` for every block a pair reads, and
/// every other block as it was.
#[test]
fn the_update_moves_each_block_a_pair_reads() {
    for case in cases() {
        let mut ints = case.ints();
        let v0 = ints.many(case.p * case.f * case.k);
        let s = ints.many(case.f * case.f * case.k);
        let keep: Vec<f64> = (0..case.p * case.f).map(|b| (b % 3 + 2) as f64).collect();
        let step: Vec<f64> = (0..case.p * case.f).map(|b| (b % 4 + 3) as f64).collect();
        let mut v = v0.clone();
        dispatch_simd(Update {
            shape: case.shape(),
            v: &mut v,
            s: &s,
            keep: &keep,
            step: &step,
        });
        for i in 0..case.p {
            for h in 0..case.f {
                let b = i * case.f + h;
                for q in 0..case.k {
                    let old = v0[b * case.k + q];
                    let want = if case.read[b] {
                        keep[b] * old - step[b] * s[(h * case.f + case.of(i)) * case.k + q]
                    } else {
                        old
                    };
                    assert_eq!(
                        v[b * case.k + q],
                        want,
                        "f {} k {} p {} block {i} {h} {q}",
                        case.f,
                        case.k,
                        case.p
                    );
                }
            }
        }
    }
}

/// The slope a move of the centres adds to weight `i`:
/// `scale_i Σ_{j ≠ i} ⟨v_{i,f_j}, v_{j,f_i}⟩ scale_j shift_j`.
#[test]
fn the_slopes_are_the_pairs_moved_by_each_centre() {
    for case in cases() {
        let mut ints = case.ints();
        let v = ints.many(case.p * case.f * case.k);
        // Some centres do not move.
        let shift: Vec<f64> = (0..case.p)
            .map(|i| if i % 3 == 1 { 0.0 } else { ints.one() })
            .collect();
        let scales = [
            Vec::new(),
            (0..case.p)
                .map(|i| [2.0, 0.5, 4.0, 0.25, 8.0][i % 5])
                .collect::<Vec<f64>>(),
        ];
        for scale in scales {
            let (mut s, mut out) = (vec![99.0; 3], vec![99.0; 2]);
            dispatch_simd(Slopes {
                shape: case.shape(),
                v: &v,
                shift: &shift,
                scale: &scale,
                s: &mut s,
                out: &mut out,
            });
            let by = |i: usize| scale.get(i).copied().unwrap_or(1.0);
            let at = format!(
                "f {} k {} p {} scaled {}",
                case.f,
                case.k,
                case.p,
                !scale.is_empty()
            );
            assert_eq!(out.len(), case.p, "{at}");
            assert_eq!(s.len(), case.f * case.f * case.k, "{at}");
            for (i, &got) in out.iter().enumerate().take(case.p) {
                let mut want = 0.0;
                for j in (0..case.p).filter(|&j| j != i) {
                    let (vi, vj) = (case.block(&v, i, case.of(j)), case.block(&v, j, case.of(i)));
                    want += dot(vi, vj) * by(j) * shift[j];
                }
                assert_eq!(got, by(i) * want, "{at} weight {i}");
            }
        }
    }
}

/// `d = x − c − offset`, `a = x − c`, `ac = old·d`, `u2 = old·v + old·new·d²`
/// and `r = ac / u2`, 0 for no spread; whether `new·d²` alone passes some `v`.
#[test]
fn a_row_read_about_the_mean_is_the_row_with_itself_in_the_moments() {
    let (old, new) = (0.75, 0.25);
    for p in 1..=9 {
        let mut ints = Ints(p as u64 + 17);
        let x: Vec<f64> = ints.many(p);
        let center: Vec<f64> = ints.many(p);
        let offset: Vec<f64> = ints.many(p).iter().map(|o| o * 0.5).collect();
        // Every third feature has no spread, and is at its mean.
        let var: Vec<f64> = (0..p)
            .map(|i| if i % 3 == 2 { 0.0 } else { (i + 1) as f64 })
            .collect();
        let x: Vec<f64> = (0..p)
            .map(|i| {
                if i % 3 == 2 {
                    center[i] + offset[i]
                } else {
                    x[i]
                }
            })
            .collect();
        let mut row = Row {
            d: vec![9.0; p],
            a: vec![9.0; p],
            ac: vec![9.0; p],
            u2: vec![9.0; p],
            r: vec![9.0; p],
            far: false,
        };
        let far = dispatch_simd(ReadCentred {
            x: &x,
            center: &center,
            offset: &offset,
            var: &var,
            old,
            new,
            row: &mut row,
        });
        let mut want_far = false;
        for i in 0..p {
            let d = x[i] - center[i] - offset[i];
            let u2 = old * var[i] + old * new * d * d;
            want_far |= new * d * d > var[i];
            assert_eq!(row.d[i], d, "p {p} d {i}");
            assert_eq!(row.a[i], x[i] - center[i], "p {p} a {i}");
            assert_eq!(row.ac[i], old * d, "p {p} ac {i}");
            assert_eq!(row.u2[i], u2, "p {p} u2 {i}");
            let r = if u2 > 0.0 { old * d / u2 } else { 0.0 };
            assert_eq!(row.r[i].to_bits(), r.to_bits(), "p {p} r {i}");
        }
        assert_eq!(far, want_far, "p {p}");
    }
}

/// One feature at `d = 4` from its mean, `new = 1/4`: the row alone puts
/// `new·d² = 4` into the variance.
#[test]
fn a_value_is_far_where_its_own_square_passes_the_variance() {
    for (var, far) in [(4.5, false), (4.0, false), (3.9, true), (1.0, true)] {
        let mut row = Row {
            d: vec![0.0],
            a: vec![0.0],
            ac: vec![0.0],
            u2: vec![0.0],
            r: vec![0.0],
            far: false,
        };
        let got = dispatch_simd(ReadCentred {
            x: &[4.0],
            center: &[0.0],
            offset: &[0.0],
            var: &[var],
            old: 0.75,
            new: 0.25,
            row: &mut row,
        });
        assert_eq!(got, far, "about the mean, var {var}");
        let got = dispatch_simd(ReadRaw {
            x: &[4.0],
            var: &[var],
            old: 0.75,
            new: 0.25,
            row: &mut row,
        });
        assert_eq!(got, far, "about 0, var {var}");
    }
}

/// Without an intercept the variance is the mean square: `u2 = old·v + new·x²`,
/// `r = x / u2`, and 0 for no spread.
#[test]
fn a_row_read_about_zero_is_the_row_with_itself_in_the_mean_squares() {
    let (old, new) = (0.75, 0.25);
    for p in 1..=9 {
        let mut ints = Ints(p as u64 + 19);
        let x: Vec<f64> = (0..p)
            .map(|i| if i % 3 == 2 { 0.0 } else { ints.one() })
            .collect();
        let var: Vec<f64> = (0..p)
            .map(|i| if i % 3 == 2 { 0.0 } else { (i + 1) as f64 })
            .collect();
        let mut row = Row {
            d: vec![9.0; p],
            a: vec![9.0; p],
            ac: vec![9.0; p],
            u2: vec![9.0; p],
            r: vec![9.0; p],
            far: false,
        };
        let far = dispatch_simd(ReadRaw {
            x: &x,
            var: &var,
            old,
            new,
            row: &mut row,
        });
        let mut want_far = false;
        for i in 0..p {
            let square = new * x[i] * x[i];
            let u2 = old * var[i] + square;
            want_far |= square > var[i];
            assert_eq!((row.d[i], row.a[i], row.ac[i]), (x[i], x[i], x[i]), "p {p}");
            assert_eq!(row.u2[i], u2, "p {p} u2 {i}");
            let r = if u2 > 0.0 { x[i] / u2 } else { 0.0 };
            assert_eq!(row.r[i].to_bits(), r.to_bits(), "p {p} r {i}");
        }
        assert_eq!(far, want_far, "p {p}");
    }
}

/// What [`Learn`] is given, and leaves.
#[derive(Debug, Clone, PartialEq)]
struct Moments {
    offset: Vec<f64>,
    var: Vec<f64>,
    mad: Vec<f64>,
    known: Vec<f64>,
}

fn learn(x: &[f64], center: &[f64], d: &[f64], of: &mut Moments, rows: f64) -> bool {
    dispatch_simd(Learn {
        x,
        center,
        d,
        offset: &mut of.offset,
        var: &mut of.var,
        mad: &mut of.mad,
        known: &mut of.known,
        old: 0.75,
        new: 0.25,
        rows,
    })
}

/// `var ← old·var + new·d²` and `mad ← old·mad + new·|d|` about 0; about the
/// mean the row's deviation takes `old·new`, and the offset moves the share
/// `new` of the way to `x − c`.
#[test]
fn the_moments_take_the_row_at_its_weight() {
    for p in 1..=9 {
        let mut ints = Ints(p as u64 + 23);
        let (x, center, d) = (ints.many(p), ints.many(p), ints.many(p));
        let start = Moments {
            offset: ints.many(p),
            var: (0..p).map(|i| (i + 2) as f64).collect(),
            mad: (0..p).map(|i| (i + 1) as f64 * 0.5).collect(),
            known: vec![0.0; p],
        };
        let mut about_zero = Moments {
            offset: Vec::new(),
            ..start.clone()
        };
        learn(&[], &[], &d, &mut about_zero, 1.0);
        let mut about_mean = start.clone();
        learn(&x, &center, &d, &mut about_mean, 1.0);
        for i in 0..p {
            let at = format!("p {p} feature {i}");
            assert_eq!(
                about_zero.var[i],
                0.75 * start.var[i] + 0.25 * d[i] * d[i],
                "{at}"
            );
            assert_eq!(
                about_zero.mad[i],
                0.75 * start.mad[i] + 0.25 * d[i].abs(),
                "{at}"
            );
            let offset = start.offset[i] + 0.25 * ((x[i] - center[i]) - start.offset[i]);
            assert_eq!(about_mean.offset[i], offset, "{at}");
            assert_eq!(
                about_mean.var[i],
                0.75 * start.var[i] + 0.1875 * d[i] * d[i],
                "{at}"
            );
            assert_eq!(
                about_mean.mad[i],
                0.75 * start.mad[i] + 0.1875 * d[i].abs(),
                "{at}"
            );
        }
    }
}

/// A centre is due to move where the mean is more than a tenth of the spread
/// from it: here only that.
#[test]
fn a_mean_off_its_centre_is_due() {
    // var 0.75·4 = 3 after a row at the mean, mad 0.75·1; rows 0, so no scale
    // is borne. A tenth of the spread, squared, is 0.03.
    for (offset, due) in [(0.0, false), (0.15, false), (0.2, true), (-1.0, true)] {
        let mut of = Moments {
            offset: vec![offset],
            var: vec![4.0],
            mad: vec![1.0],
            known: vec![0.0],
        };
        // x − c = offset leaves the offset where it was.
        assert_eq!(learn(&[offset], &[0.0], &[0.0], &mut of, 0.0), due);
        assert_eq!(of.offset, [offset]);
        assert_eq!((of.var[0], of.mad[0], of.known[0]), (3.0, 0.75, 0.0));
    }
}

/// A scale is borne where `rows · mad²` is `1/0.3²` of the variance (its error
/// at most 0.3 of it), and lost below a quarter of that if the variance has
/// also shrunk. With `var = 4` and `mad = 2` before a row at the mean, `var` is
/// 3 and `mad` 1.5 after it, so `rows · 2.25` is weighed against 33.3 and
/// against 8.3.
#[test]
fn a_scale_is_due_where_it_comes_to_be_known_or_is_lost() {
    // rows, the variance it was known at (0: it is not known), due, and what
    // it is known at afterwards.
    let cases = [
        // Not known, and too few rows bear on it.
        (14.0, 0.0, false, 0.0),
        // Not known, and enough do.
        (15.0, 0.0, true, 0.0),
        // Known and still borne: it is known at the new variance.
        (15.0, 5.0, false, 3.0),
        // Known, between the two bounds: it keeps what it was known at.
        (5.0, 5.0, false, 5.0),
        // Known, too few rows bear on it, and it has shrunk: it is lost.
        (3.0, 5.0, true, 5.0),
        // Too few rows bear on it, and it has grown: it is kept.
        (3.0, 2.0, false, 2.0),
    ];
    for centred in [false, true] {
        for (rows, known, due, after) in cases {
            let mut of = Moments {
                offset: if centred { vec![0.0] } else { Vec::new() },
                var: vec![4.0],
                mad: vec![2.0],
                known: vec![known],
            };
            let got = learn(&[0.0], &[0.0], &[0.0], &mut of, rows);
            let at = format!("rows {rows} known {known} centred {centred}");
            assert_eq!((of.var[0], of.mad[0]), (3.0, 1.5), "{at}");
            assert_eq!(got, due, "{at}");
            assert_eq!(of.known[0], after, "{at}");
        }
    }
}
