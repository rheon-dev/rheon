//! Where the rows of a level's store are, in the features: the point its fit's
//! moves are read at ([`super::quantile_level`]).
//!
//! That point is each feature's decayed mean over the rows learned, but for
//! the pull of one row, which is bounded. A plain mean goes where no row is on
//! one wild value: 1e6 among a thousand rows about 0 puts it at 1,000. The fit
//! answers such a row by a change of the feature's coefficient, which moves
//! the prediction of every other row by next to nothing and the fit at that
//! mean by hundreds of deviations, and the level followed it there.
//!
//! So with `s = w/W` the row's share of the weight and `c` the variance before
//! it, its deviation is taken as at most
//!
//! ```text
//! |d| ≤ √(c/s)
//! m ← m + s·d,   c ← (1 − s)·(c + s·d²)
//! ```
//!
//! where it adds to the variance what all the rows before it hold and moves
//! the mean by one standard error, `√(c·s)`. No tuned number is in it. Rows
//! that are alike do not reach it once there are tens of them, five deviations
//! at 25 rows, and a feature whose scale changes for good is caught up with
//! within some rows, as the variance can double on each. A feature constant so
//! far has no variance to measure by, and its first other value enters whole.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Centre {
    /// The rows' decayed weight.
    w: f64,
    /// Each feature's mean, a row's pull on it bounded.
    m: Vec<f64>,
    /// And its variance about it.
    c: Vec<f64>,
}

impl Centre {
    pub(super) fn new(k: usize) -> Self {
        Self {
            w: 0.0,
            m: vec![0.0; k],
            c: vec![0.0; k],
        }
    }

    /// That of rows of weight `w`, of each feature's mean and variance `of`.
    pub(super) fn start(&mut self, w: f64, of: impl Fn(usize) -> (f64, f64)) {
        self.w = w;
        for (i, (m, c)) in self.m.iter_mut().zip(&mut self.c).enumerate() {
            (*m, *c) = of(i);
        }
    }

    /// The row `x` at its weight `w`, the rows before it aged by `lam`.
    #[inline]
    pub(super) fn update(&mut self, x: &[f64], lam: f64, w: f64) {
        self.w *= lam;
        if w <= 0.0 {
            return;
        }
        let share = w / (self.w + w);
        self.w += w;
        let old = 1.0 - share;
        for ((m, c), &x) in self.m.iter_mut().zip(&mut self.c).zip(x) {
            let d = x - *m;
            let adds = share * d * d;
            if adds > *c && *c > 0.0 {
                *m += (*c * share).sqrt().copysign(d);
                *c = old * (*c + *c);
            } else {
                *m += share * d;
                *c = old * (*c + adds);
            }
        }
    }

    #[inline]
    pub(super) fn mean(&self, i: usize) -> f64 {
        self.m[i]
    }

    #[inline]
    pub(super) fn var(&self, i: usize) -> f64 {
        self.c[i]
    }

    pub(super) fn has_shape(&self, k: usize) -> bool {
        let finite = |v: &[f64]| v.len() == k && v.iter().all(|v| v.is_finite());
        self.w >= 0.0
            && self.w.is_finite()
            && finite(&self.m)
            && finite(&self.c)
            && self.c.iter().all(|c| *c >= 0.0)
    }

    pub(super) fn held_bytes(&self) -> usize {
        (self.m.len() + self.c.len()) * size_of::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut uniform = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 11) as f64 / 2.0_f64.powi(53)
        };
        (0..n)
            .map(|_| (0..12).map(|_| uniform()).sum::<f64>() - 6.0)
            .collect()
    }

    fn of(x: &[f64], lam: f64) -> Centre {
        let mut c = Centre::new(1);
        x.iter().for_each(|x| c.update(&[*x], lam, 1.0));
        c
    }

    #[test]
    fn rows_that_are_alike_have_their_mean_and_variance() {
        for lam in [1.0, 0.99] {
            let x = rows(2_000, 1);
            let c = of(&x, lam);
            let v: Vec<f64> = (0..x.len()).rev().map(|a| lam.powi(a as i32)).collect();
            let w: f64 = v.iter().sum();
            let mean = x.iter().zip(&v).map(|(x, v)| x * v).sum::<f64>() / w;
            let var = x
                .iter()
                .zip(&v)
                .map(|(x, v)| v * (x - mean).powi(2))
                .sum::<f64>()
                / w;
            // The first rows alone are ever bounded: a few of them, of 2,000 or
            // of e^-20 of the weight.
            let off = if lam == 1.0 { 3e-3 } else { 1e-7 };
            assert!(
                (c.mean(0) - mean).abs() < off,
                "{lam}: {} {mean}",
                c.mean(0)
            );
            assert!(
                (c.var(0) - var).abs() < 3.0 * off,
                "{lam}: {} {var}",
                c.var(0)
            );
        }
    }

    #[test]
    fn a_wild_value_moves_the_mean_by_a_standard_error() {
        let x = rows(1_000, 2);
        let before = of(&x, 1.0);
        for size in [1e3, -1e6, 1e90] {
            let mut c = before.clone();
            c.update(&[size], 1.0, 1.0);
            let se = (before.var(0) / 1_001.0).sqrt();
            let by = c.mean(0) - before.mean(0);
            assert!((by - se.copysign(size)).abs() < 1e-12, "{size}: {by} {se}");
            assert!(c.var(0) <= 2.0 * before.var(0));
        }
    }

    #[test]
    fn a_change_of_scale_is_caught_up_with() {
        // By 1e6, for good: 40 doublings of the variance.
        let x = rows(1_000, 3);
        let late: Vec<f64> = rows(1_000, 4).iter().map(|x| 1e6 * (x + 3.0)).collect();
        let c = of(&[x, late].concat(), 0.99);
        assert!((c.mean(0) / 3e6 - 1.0).abs() < 0.1, "{}", c.mean(0));
        assert!((c.var(0).sqrt() / 1e6 - 1.0).abs() < 0.2, "{}", c.var(0));
    }

    #[test]
    fn a_row_of_no_weight_and_a_constant_feature() {
        let mut c = Centre::new(1);
        c.update(&[7.0], 1.0, 0.0);
        assert_eq!(c, Centre::new(1));
        for _ in 0..5 {
            c.update(&[2.0], 0.5, 1.0);
        }
        assert_eq!((c.mean(0), c.var(0)), (2.0, 0.0));
        let held = c.clone();
        c.update(&[1e9], 1.0, 0.0);
        assert_eq!(c, held);
        // The first value unlike the rest enters whole.
        c.update(&[4.0], 1.0, held.w);
        assert_eq!((c.mean(0), c.var(0)), (3.0, 1.0));
    }
}
