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
}
