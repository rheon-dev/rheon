//! The order of two blocks' means decided exactly, for two blocks whose
//! rounded means are too close to tell apart.
//!
//! A sum of doubles is held exactly as an expansion (Shewchuk 1997): a list
//! of doubles, in increasing magnitude and none overlapping another's bits,
//! whose exact sum is the value. Two-sum and two-product (by a fused
//! multiply-add) give each addition's and each product's rounding error as
//! a double, so `S_l W_r - S_r W_l` is formed with no rounding at all, and
//! its sign, the sign of its largest component, is the order of the means
//! `S_l / W_l` and `S_r / W_r` (each `W` above 0).

/// `a + b` and its rounding error, exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    (x, (a - av) + (b - bv))
}

/// Add `b` to the expansion `e`, exactly (Shewchuk's grow-expansion, with
/// zero components dropped).
fn grow(e: &mut Vec<f64>, b: f64, out: &mut Vec<f64>) {
    out.clear();
    let mut q = b;
    for &c in e.iter() {
        let (s, err) = two_sum(q, c);
        if err != 0.0 {
            out.push(err);
        }
        q = s;
    }
    if q != 0.0 {
        out.push(q);
    }
    std::mem::swap(e, out);
}

/// An expansion of the sum of `terms`, exactly.
pub(crate) fn sum(terms: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let (mut e, mut tmp) = (Vec::new(), Vec::new());
    for t in terms {
        grow(&mut e, t, &mut tmp);
    }
    e
}

/// The sign of `sl * wr - sr * wl` (`-1`, `0` or `1`), each an expansion,
/// exactly: the order of the means `sl / wl` and `sr / wr` where each `w`
/// is above 0.
pub(crate) fn order(sl: &[f64], wl: &[f64], sr: &[f64], wr: &[f64]) -> i32 {
    let (mut d, mut tmp) = (Vec::new(), Vec::new());
    for (a, b, sign) in [(sl, wr, 1.0), (sr, wl, -1.0)] {
        for &x in a {
            for &y in b {
                let p = x * y;
                let err = x.mul_add(y, -p);
                grow(&mut d, sign * p, &mut tmp);
                grow(&mut d, sign * err, &mut tmp);
            }
        }
    }
    // The components do not overlap, so the largest decides the sign.
    match d.last() {
        Some(&v) if v > 0.0 => 1,
        Some(&v) if v < 0.0 => -1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sum_is_held_to_the_last_bit() {
        // 1 + 2^-60 - 1 is 2^-60, where a double sum gives 0.
        let e = sum([1.0, 2f64.powi(-60), -1.0]);
        assert_eq!(e, vec![2f64.powi(-60)]);
        assert!(sum([0.5, -0.5]).is_empty());
    }

    #[test]
    fn the_order_of_two_means_is_exact_where_rounding_ties_them() {
        // 1 against (1 + 2^-60) / (1 + 2^-60 + 2^-60): below 1 by about
        // 2^-60, a mean that rounds to 1.
        let t = 2f64.powi(-60);
        let (s, w) = (sum([1.0, t]), sum([1.0, t, t]));
        assert_eq!(1.0f64.mul_add(1.0, t) / (1.0 + t + t), 1.0);
        assert_eq!(order(&s, &w, &[1.0], &[1.0]), -1);
        assert_eq!(order(&[1.0], &[1.0], &s, &w), 1);
        assert_eq!(order(&[3.0], &[2.0], &[1.5], &[1.0]), 0);
        assert_eq!(order(&[-3.0], &[2.0], &[-1.0], &[1.0]), -1);
    }

    /// The sign of an exact sum of products, by integer arithmetic: each
    /// term an integer below 2^50, so each product below 2^100 is exact in
    /// an `i128` where a double rounds it.
    #[test]
    fn the_order_is_the_sign_of_the_exact_cross_products() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |m: i64| -> i64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as i64 % (2 * m + 1)) - m
        };
        let (mut zero, mut pos, mut neg) = (0, 0, 0);
        for round in 0..2000 {
            // Expansions of one to three integer terms; `w` positive.
            let terms = |next: &mut dyn FnMut(i64) -> i64, positive: bool, m: i64| {
                let n = 1 + next(1).unsigned_abs() as usize + usize::from(round % 3 == 0);
                (0..n)
                    .map(|_| if positive { next(m).abs() + 1 } else { next(m) })
                    .collect::<Vec<i64>>()
            };
            let m = 1i64 << 49;
            let (sl, wl) = (terms(&mut next, false, m), terms(&mut next, true, m));
            let (sr, wr) = (terms(&mut next, false, m), terms(&mut next, true, m));
            let total = |t: &[i64]| t.iter().map(|&v| i128::from(v)).sum::<i128>();
            let mut cross = total(&sl) * total(&wr) - total(&sr) * total(&wl);
            // Every tenth round, make the means exactly equal: the right
            // side's sum and weight the left's scaled.
            let (sr, wr) = if round % 10 == 0 {
                cross = 0;
                (
                    sl.iter().map(|v| v * 3).collect::<Vec<_>>(),
                    wl.iter().map(|v| v * 3).collect::<Vec<_>>(),
                )
            } else {
                (sr, wr)
            };
            let ex = |t: &[i64]| sum(t.iter().map(|&v| v as f64));
            let want = cross.signum() as i32;
            let got = order(&ex(&sl), &ex(&wl), &ex(&sr), &ex(&wr));
            assert_eq!(
                got, want,
                "round {round}: {sl:?} / {wl:?} against {sr:?} / {wr:?}"
            );
            match want {
                0 => zero += 1,
                1 => pos += 1,
                _ => neg += 1,
            }
        }
        assert!(zero > 100 && pos > 100 && neg > 100, "{zero} {pos} {neg}");
    }

    #[test]
    fn a_product_a_double_rounds_is_formed_exactly() {
        // (1 + 2^-30)^2 = 1 + 2^-29 + 2^-60: the double product drops the
        // last term, which decides the order against 1 + 2^-29.
        let a = 1.0 + 2f64.powi(-30);
        let b = 1.0 + 2f64.powi(-29);
        assert_eq!(a * a, b, "the double product rounds the 2^-60 away");
        // `s_l w_r - s_r w_l` is `a a - b`, `2^-60` above 0.
        assert_eq!(order(&[a], &[1.0], &[b], &[a]), 1);
        assert_eq!(order(&[b], &[a], &[a], &[1.0]), -1);
        let exact = sum([b, 2f64.powi(-60)]);
        assert_eq!(order(&[a], &[1.0], &exact, &[a]), 0);
    }

    #[test]
    fn a_product_that_overflows_is_no_order() {
        // Weights and sums of 1e200 have cross products past the largest
        // double: the sum is not a number, and a number that is not one
        // orders nothing, as a tie of the means.
        let big = 1e200_f64;
        assert!((big * big).is_infinite());
        assert_eq!(order(&[big], &[big], &[big], &[big]), 0);
        assert_eq!(order(&[big], &[big], &[-big], &[big]), 0);
    }
}
