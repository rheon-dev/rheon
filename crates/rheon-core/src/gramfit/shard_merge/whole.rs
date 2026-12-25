//! Whole numbers of any size, for the quotients a merge rounds once.
//!
//! A merged co-moment is a quotient of products of exact sums, about `W²x²`
//! over `W²`. As doubles those products leave the range at legal weights and
//! values (`1e55` and `1e100`), and where they fall below `2^-1022` they lose
//! their last bits, so the sign of a remainder read from them can be wrong.
//! Here a sum is a whole number of units of `2^-1074`, as its accumulator
//! holds it, and a product of two is one of units of `2^-2148`: nothing
//! rounds and nothing overflows until the quotient is a double.
//!
//! A power of two is applied by the pure-Rust `libm`'s `scalbn`, which has no
//! platform counterpart in the standard library.

use super::{SUPER_ACC_WORDS, SuperAcc};

const LOW: i128 = 0xffff_ffff;

/// A whole number as digits of base `2^32`, the least first: all of its
/// sign, the last not 0, and none for 0.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Whole(Vec<i64>);

/// The digits of `v` carried into `0..2^32`, and a last one that holds the
/// sign.
fn carry(v: &mut Vec<i128>) {
    let mut over = 0;
    for d in v.iter_mut() {
        over += *d;
        *d = over & LOW;
        over >>= 32;
    }
    v.push(over);
}

impl Whole {
    fn of_digits(mut v: Vec<i128>) -> Self {
        carry(&mut v);
        let negative = v.last().is_some_and(|&d| d < 0);
        if negative {
            v.iter_mut().for_each(|d| *d = -*d);
            carry(&mut v);
        }
        Self::signed(negative, v.into_iter().map(|d| d as i64).collect())
    }

    /// Of the digits of its size.
    fn signed(negative: bool, mut size: Vec<i64>) -> Self {
        while size.last() == Some(&0) {
            size.pop();
        }
        if negative {
            size.iter_mut().for_each(|d| *d = -*d);
        }
        Self(size)
    }

    /// The sum `acc` holds, in units of `2^-1074`.
    pub fn of(acc: &SuperAcc) -> Self {
        let mut v: Vec<i128> = Vec::new();
        for w in acc.words {
            v.extend([i128::from(w) & LOW, i128::from(w >> 32)]);
        }
        // The words are in two's complement: the last one's top half counts
        // as signed.
        if let Some(top) = v.last_mut() {
            *top = i128::from((acc.words[SUPER_ACC_WORDS - 1] as i64) >> 32);
        }
        Self::of_digits(v)
    }

    /// A double, in units of `2^-1074`; an infinity as `2^1024`, where the
    /// next double would be.
    pub fn of_f64(x: f64) -> Self {
        let frac = x.to_bits() & ((1 << 52) - 1);
        let exp = (x.abs().to_bits() >> 52) as usize;
        let (m, at) = match exp {
            0 => (frac, 0),
            _ => (frac + (1 << 52), exp - 1),
        };
        let v = i128::from(m) << (at % 32);
        let mut size = vec![0; at / 32];
        size.extend([v & LOW, (v >> 32) & LOW, v >> 64].map(|d| d as i64));
        Self::signed(x < 0.0, size)
    }

    /// `Σ sign·a·b` over `terms`.
    pub fn sum_of_products(terms: &[(i128, &Self, &Self)]) -> Self {
        let mut v: Vec<i128> = Vec::new();
        for &(sign, a, b) in terms {
            for (i, &x) in a.0.iter().enumerate().filter(|(_, x)| **x != 0) {
                for (j, &y) in b.0.iter().enumerate() {
                    if v.len() <= i + j {
                        v.resize(i + j + 1, 0);
                    }
                    v[i + j] += sign * i128::from(x) * i128::from(y);
                }
            }
        }
        Self::of_digits(v)
    }

    pub fn sign(&self) -> i64 {
        self.0.last().map_or(0, |d| d.signum())
    }

    /// The number as `m·2^(32·e)`, `m` from its last three digits.
    fn leading(&self) -> (f64, i32) {
        let n = self.0.len();
        let top = self.0[n.saturating_sub(3)..]
            .iter()
            .rev()
            .fold(0.0, |m, &d| m * 4_294_967_296.0 + d as f64);
        (top, n.saturating_sub(3) as i32)
    }

    /// `self / den` within a few units in the last place; `den` is not 0.
    pub fn near_quotient(&self, den: &Self) -> f64 {
        let ((a, i), (b, j)) = (self.leading(), den.leading());
        libm::scalbn(a / b, 32 * (i - j))
    }
}

#[cfg(test)]
#[path = "whole_tests.rs"]
pub(super) mod tests;
