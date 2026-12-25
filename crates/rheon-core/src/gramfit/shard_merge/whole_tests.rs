//! The merge's whole numbers and its quotients, against `dashu_float`'s
//! floats, which are exact sums and products here.

use dashu_float::FBig;

use super::super::open::div_rn;
use super::super::{ExactGramAcc, merge_ewcov_diags, merge_ewcovs};
use super::*;
use crate::ewcov::{EwCov, EwCovDiag};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A double of 53 random bits at `2^e`, of either sign.
    fn at(&mut self, e: i32) -> f64 {
        let x = 1.0 + (self.next() >> 12) as f64 * f64::EPSILON;
        let sign = if self.next() & 1 == 0 { 1.0 } else { -1.0 };
        sign * libm::scalbn(x, e)
    }

    fn within(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo) as u64) as i32
    }
}

fn big(x: f64) -> FBig {
    FBig::try_from(x).unwrap().with_precision(0).value()
}

/// The number, in its own unit.
pub(in crate::gramfit::shard_merge) fn value(w: &Whole) -> FBig {
    let base = big(4_294_967_296.0);
    w.0.iter()
        .rev()
        .fold(big(0.0), |v, &d| &(&v * &base) + &big(d as f64))
}

fn total(xs: &[f64]) -> SuperAcc {
    let mut a = SuperAcc::new();
    for &x in xs {
        a.add_f64(x);
    }
    a
}

/// All of one sign, each within a digit, and the last not 0.
fn is_canonical(w: &Whole) -> bool {
    let s = w.sign();
    w.0.iter().all(|&d| d * s >= 0 && d.abs() < 1 << 32) && w.0.last() != Some(&0)
}

#[test]
fn the_digits_are_those_of_the_number() {
    let least = f64::from_bits(1);
    let digit = libm::scalbn(1.0, 32 - 1074);
    assert_eq!(Whole::of_f64(0.0), Whole(vec![]));
    assert_eq!(Whole::of_f64(5.0 * least), Whole(vec![5]));
    assert_eq!(
        Whole::of(&total(&[-7.0 * digit, -3.0 * least])),
        Whole(vec![-3, -7])
    );
    assert_eq!(
        Whole::of(&total(&[digit, -least])),
        Whole(vec![0xffff_ffff])
    );
    // `1 = 2^(33·32 + 18)` units.
    let mut one = vec![0; 33];
    one.push(1 << 18);
    assert_eq!(Whole::of_f64(1.0), Whole(one));
    let mut r = Rng(0x32);
    for e in -1074..1024 {
        let x = r.at(e);
        assert_eq!(Whole::of_f64(x), Whole::of(&total(&[x])), "{x:e}");
    }
    // Past the largest double, into the accumulator's last word.
    let past = Whole::of(&total(&[-f64::MAX, -f64::MAX, -f64::MAX]));
    assert!(is_canonical(&past));
    assert_eq!(value(&past), &value(&Whole::of_f64(-f64::MAX)) * &big(3.0));

    let (five, three) = (Whole(vec![5]), Whole(vec![0, 3]));
    let both = |s, t| Whole::sum_of_products(&[(s, &five, &three), (t, &three, &three)]);
    assert_eq!(both(1, 1), Whole(vec![0, 15, 9]));
    assert_eq!(both(1, -1), Whole(vec![0, 15 - (1 << 32), -8]));
    assert_eq!(both(1, -1).sign(), -1);
    assert_eq!(both(-1, 1).sign(), 1);
    assert_eq!(
        Whole::sum_of_products(&[(1, &five, &five), (-1, &five, &five)]).sign(),
        0
    );
}

#[test]
fn a_sum_of_products_is_exact() {
    let mut r = Rng(0x1050);
    for case in 0..300 {
        let mut part = || {
            let n = 1 + r.next() % 4;
            let xs: Vec<f64> = (0..n)
                .map(|_| {
                    let e = r.within(-1074, 1000);
                    r.at(e)
                })
                .collect();
            Whole::of(&total(&xs))
        };
        let (a, b, c, d) = (part(), part(), part(), part());
        let got = Whole::sum_of_products(&[(1, &a, &b), (-1, &c, &d)]);
        let want = &(&value(&a) * &value(&b)) - &(&value(&c) * &value(&d));
        assert_eq!(value(&got), want, "{case}");
        assert!(is_canonical(&got) && is_canonical(&a), "{case}");
        let sign = i64::from(want > big(0.0)) - i64::from(want < big(0.0));
        assert_eq!(got.sign(), sign, "{case}");
    }
}

/// Doubles from `a` to `b`.
fn steps(a: f64, b: f64) -> i64 {
    let at = |x: f64| {
        let m = (x.to_bits() << 1 >> 1) as i64;
        if x.is_sign_negative() { -m } else { m }
    };
    at(b) - at(a)
}

/// [`div_rn`] returns the double nearest the exact quotient, at every size
/// a double has and below: neither neighbour is nearer. Its first guess is
/// within four doubles of it, and is off by two or more on some, so both
/// walks are taken more than one step.
#[test]
fn a_quotient_is_the_nearest_double() {
    let mut r = Rng(0x5289);
    let (mut low, mut high) = (0, 0);
    for case in 0..6000 {
        let (e, f) = (r.within(-700, 300), r.within(-350, 350));
        let nums: Vec<f64> = [0, -40, -90].iter().map(|s| r.at(e + s)).collect();
        let dens: Vec<f64> = [0, -40, -90].iter().map(|s| r.at(f + s).abs()).collect();
        let num = Whole::of(&total(&nums));
        let den = Whole::of(&total(&dens));
        let q = div_rn(&num, &den);
        let (n, d) = (value(&num), value(&den));
        let gap = |q: f64| {
            let r = &n - &(&big(q) * &d);
            if r < big(0.0) { &big(0.0) - &r } else { r }
        };
        let here = gap(q);
        assert!(
            here <= gap(q.next_up()) && here <= gap(q.next_down()),
            "{case}: {q:e} for {nums:?} / {dens:?}"
        );
        let off = steps(num.near_quotient(&den), q);
        assert!(off.abs() <= 4, "{case}: {off}");
        low += i32::from(off >= 2);
        high += i32::from(off <= -2);
    }
    assert!(low > 0 && high > 0, "{low} {high}");
}

/// Half way between two doubles the even one is taken, on either side of 0
/// and below the smallest normal double.
#[test]
fn a_quotient_half_way_goes_to_the_even_double() {
    let half = f64::EPSILON / 2.0;
    let least = f64::from_bits(1);
    let three = Whole::of_f64(3.0);
    for sign in [1.0, -1.0] {
        for (parts, den, want) in [
            // `3 (1 + half)` and `3 (1 + 3 half)`, over 3.
            ([3.0, 3.0 * half], 3.0, 1.0),
            ([3.0, 9.0 * half], 3.0, 1.0 + 2.0 * f64::EPSILON),
            // 5, 7 and 1 of the least double, over 2.
            ([5.0 * least, 0.0], 2.0, 2.0 * least),
            ([7.0 * least, 0.0], 2.0, 4.0 * least),
            ([least, 0.0], 2.0, 0.0),
            // And past the half.
            ([5.0 * least, 0.0], 1.75, 3.0 * least),
        ] {
            let num = Whole::of(&total(&parts.map(|p| sign * p)));
            let got = div_rn(&num, &Whole::of_f64(den));
            assert_eq!(got, sign * want, "{parts:?} / {den}");
        }
    }
    assert_eq!(div_rn(&Whole::of_f64(0.0), &three), 0.0);
    // The largest double and a little, and that and half a step.
    let step = libm::scalbn(1.0, 971);
    for (past, want) in [(0.4, f64::MAX), (0.5, f64::INFINITY)] {
        let num = Whole::of(&total(&[f64::MAX, past * step]));
        assert_eq!(div_rn(&num, &Whole::of_f64(1.0)), want, "{past}");
    }
    assert_eq!(
        div_rn(&Whole::of_f64(f64::MAX), &Whole::of_f64(0.5)),
        f64::INFINITY
    );
    assert_eq!(
        div_rn(&Whole::of_f64(-f64::MAX), &Whole::of_f64(0.5)),
        f64::NEG_INFINITY
    );
}

/// One row a shard, at weights and values up to the `1e100` a row may have:
/// `W²x²` passes the largest double, where the merge panicked; and at a
/// weight of `8e-100` on a value of `5e-217`, where it took some ten million
/// steps for one mean. Release 2.2.0 has both. The per-row prototype,
/// [`ExactGramAcc`], fed the same rows, reads the same moments.
#[test]
fn shards_at_the_ends_of_the_range_merge() {
    for rows in [
        [(1e55, 1e100), (1e55, -3e99)],
        [(1e100, 1e54), (1e100, -2e54)],
        [(1e100, 1e100), (1e100, -1e100)],
        [(1e100, 1e100), (1e-100, -1e100)],
        [(1e-100, 1e100), (3e-100, 2e99)],
        [(1e-100, 1e-90), (3e-100, 2e-90)],
    ] {
        let pairs = rows.map(|(w, x)| (vec![x, -0.5 * x], w));
        let (w, m, c) = crate::oracle::exact::weighted_moments(&pairs);
        let near = |got: f64, want: f64, what: &str| {
            assert!(
                (got - want).abs() <= 1e-14 * want.abs(),
                "{rows:?} {what}: {got:e} {want:e}"
            );
        };
        let full = pairs.each_ref().map(|(x, w)| {
            let mut s = EwCov::new(2);
            s.update(x, 1.0, *w);
            s
        });
        let got = merge_ewcovs(&[&full[0], &full[1]]).unwrap();
        let diag = full.each_ref().map(EwCovDiag::of);
        let var = merge_ewcov_diags(&[&diag[0], &diag[1]]).unwrap();
        let mut rowwise = ExactGramAcc::new(2);
        for (x, w) in &pairs {
            rowwise.update(x, *w);
        }
        let raw = rowwise.to_ewcov();
        near(got.n_eff(), w, "weight");
        near(raw.n_eff(), w, "prototype weight");
        for i in 0..2 {
            near(got.mean(i), m[i].0, "mean");
            near(var.mean(i), m[i].0, "diagonal mean");
            near(var.comoment(i), c[2 * i], "variance");
            near(raw.mean(i), m[i].0, "prototype mean");
            for j in 0..=i {
                near(got.comoments().get(2, i, j), c[i + j], "co-moment");
                near(
                    raw.comoments().get(2, i, j),
                    c[i + j],
                    "prototype co-moment",
                );
            }
        }
    }

    // The weighted value is `4e-316`, which a double holds to some 1e-8.
    let (w, x) = (8.200_732_722_654_155e-100, 5.039_511_106_624_115e-217);
    let mut one = EwCov::new(1);
    one.update(&[x], 1.0, w);
    let got = merge_ewcovs(&[&one, &one]).unwrap();
    assert!((got.mean(0) - x).abs() < 1e-7 * x, "{:e}", got.mean(0));
}
