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
//! So with `s = w/W` the row's share of the weight and `g` the feature's
//! variance over the rows before it that the coefficients are read from, its
//! deviation is taken as at most
//!
//! ```text
//! |d| ≤ √(g/s),   m ← m + s·d
//! ```
//!
//! where it moves the mean by one standard error, `√(g·s)`. No tuned number is
//! in it. Rows that are alike do not reach it once there are tens of them,
//! five deviations at 25 rows. `g` is the fit's own, a Newton fit's of the
//! rows in its band, and not this mean's: a run of wild rows is no part of it
//! until the fit answers them, and once it does the mean follows. A feature
//! constant so far moves no fit and no mean, whatever it does next, until its
//! variance is in the coefficients.
//!
//! How far out the row was at the same `g` is what its side of the prediction
//! may count for in the store's bet: `d² = Σ dᵢ²/gᵢ` over the features, whose
//! mean over `k` features of rows that are alike is `k`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Centre {
    /// The rows' decayed weight.
    w: f64,
    /// Each feature's mean, a row's pull on it bounded.
    m: Vec<f64>,
}

impl Centre {
    pub(super) fn new(k: usize) -> Self {
        Self {
            w: 0.0,
            m: vec![0.0; k],
        }
    }

    /// That of rows of weight `w`, of each feature's mean `of`.
    pub(super) fn start(&mut self, w: f64, of: impl Fn(usize) -> f64) {
        self.w = w;
        self.m.iter_mut().enumerate().for_each(|(i, m)| *m = of(i));
    }

    /// The row `x` at its weight `w`, the rows before it aged by `lam` and of
    /// the variance `var` of each feature. The first enters whole. What comes
    /// back is the share of a bet the row may stake, `min(1, k/d²)`: 0 where a
    /// feature that has not varied is off its value, and for a row of no
    /// weight.
    #[inline]
    pub(super) fn update(
        &mut self,
        x: &[f64],
        lam: f64,
        w: f64,
        var: impl Fn(usize) -> f64,
    ) -> f64 {
        self.w *= lam;
        if w <= 0.0 {
            return 0.0;
        }
        let first = self.w == 0.0;
        let share = w / (self.w + w);
        self.w += w;
        let (k, mut far) = (self.m.len() as f64, 0.0);
        for (i, (m, &x)) in self.m.iter_mut().zip(x).enumerate() {
            let (d, var) = (x - *m, var(i));
            if d != 0.0 {
                far += if var > 0.0 {
                    d * d / var
                } else {
                    f64::INFINITY
                };
            }
            if first || share * d * d <= var {
                *m += share * d;
            } else {
                *m += (var * share).sqrt().copysign(d);
            }
        }
        if far <= k { 1.0 } else { k / far }
    }

    #[inline]
    pub(super) fn mean(&self, i: usize) -> f64 {
        self.m[i]
    }

    pub(super) fn has_shape(&self, k: usize) -> bool {
        self.w >= 0.0
            && self.w.is_finite()
            && self.m.len() == k
            && self.m.iter().all(|m| m.is_finite())
    }

    pub(super) fn held_bytes(&self) -> usize {
        self.m.len() * size_of::<f64>()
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

    /// The rows' mean and variance by the definition, decayed by `lam`.
    fn moments(x: &[f64], lam: f64) -> (f64, f64) {
        let v: Vec<f64> = (0..x.len()).rev().map(|a| lam.powi(a as i32)).collect();
        let w: f64 = v.iter().sum();
        let mean = x.iter().zip(&v).map(|(x, v)| x * v).sum::<f64>() / w;
        let of = |(x, v): (&f64, &f64)| v * (x - mean).powi(2);
        (mean, x.iter().zip(&v).map(of).sum::<f64>() / w)
    }

    /// Of the rows `x`, each bounded by the variance of those before it.
    fn of(x: &[f64], lam: f64) -> Centre {
        let mut c = Centre::new(1);
        for (i, at) in x.iter().enumerate() {
            let var = if i > 0 { moments(&x[..i], lam).1 } else { 0.0 };
            c.update(&[*at], lam, 1.0, |_| var);
        }
        c
    }

    #[test]
    fn rows_that_are_alike_have_their_mean() {
        for lam in [1.0, 0.99] {
            let x = rows(2_000, 1);
            let c = of(&x, lam);
            let mean = moments(&x, lam).0;
            // The first rows alone are ever bounded: a few of them, of 2,000 or
            // of e^-20 of the weight.
            let off = if lam == 1.0 { 5e-3 } else { 1e-7 };
            assert!(
                (c.mean(0) - mean).abs() < off,
                "{lam}: {} {mean}",
                c.mean(0)
            );
        }
    }

    #[test]
    fn a_wild_value_moves_the_mean_by_a_standard_error() {
        let x = rows(1_000, 2);
        let before = of(&x, 1.0);
        let var = moments(&x, 1.0).1;
        for size in [1e3, -1e6, 1e90] {
            let mut c = before.clone();
            c.update(&[size], 1.0, 1.0, |_| var);
            let se = (var / 1_001.0).sqrt();
            let by = c.mean(0) - before.mean(0);
            assert!((by - se.copysign(size)).abs() < 1e-12, "{size}: {by} {se}");
        }
        // On either side of the bound, `√(1001 var)` from the mean.
        let edge = (var * 1_001.0).sqrt();
        for (by, moves) in [(0.99, 0.99), (1.0, 1.0), (1.01, 1.0), (-1.01, -1.0)] {
            let mut c = before.clone();
            c.update(&[before.mean(0) + by * edge], 1.0, 1.0, |_| var);
            let got = (c.mean(0) - before.mean(0)) * 1_001.0 / edge;
            assert!((got - moves).abs() < 1e-9, "{by}: {got}");
        }
    }

    /// Twenty wild rows in a run, the fit's variance as it was before them:
    /// twenty standard errors at most.
    #[test]
    fn a_run_of_wild_values_moves_it_by_theirs() {
        let mut c = of(&rows(1_000, 2), 1.0);
        let before = c.mean(0);
        for _ in 0..20 {
            c.update(&[1e6], 1.0, 1.0, |_| 1.0);
        }
        let by = c.mean(0) - before;
        assert!(by > 0.5 && by < 20.0 / 1_000f64.sqrt(), "{by}");
    }

    /// A lasting change of scale, once the fit has the rows, is followed.
    #[test]
    fn a_change_of_scale_is_caught_up_with() {
        let x = rows(1_000, 3);
        let late: Vec<f64> = rows(1_000, 4).iter().map(|x| 1e6 * (x + 3.0)).collect();
        let c = of(&[x, late].concat(), 0.99);
        assert!((c.mean(0) / 3e6 - 1.0).abs() < 0.1, "{}", c.mean(0));
    }

    /// A row's stake is whole up to a squared distance of one a feature and
    /// falls with it past that, read where the mean was before the row; none
    /// where a feature that has not varied does, and whole without features.
    #[test]
    fn a_row_stakes_by_how_far_out_it_is() {
        let mut start = Centre::new(2);
        start.start(100.0, |i| i as f64);
        let of = |x: [f64; 2], var: [f64; 2]| start.clone().update(&x, 1.0, 1.0, |i| var[i]);
        // `d² = 1²/2 + (x − 1)²/4`: 2 at `x = 1 + √6`.
        let edge = 6.0_f64.sqrt();
        assert_eq!(of([1.0, 1.0 + 0.999 * edge], [2.0, 4.0]), 1.0);
        for far in [1.001 * edge, -3.0 * edge, 1e6] {
            let want = 2.0 / (0.5 + 0.25 * far * far);
            let got = of([1.0, 1.0 + far], [2.0, 4.0]);
            assert!(
                got < 1.0 && (got / want - 1.0).abs() < 1e-12,
                "{far}: {got}"
            );
        }
        assert_eq!(of([1.0, 1e300], [2.0, 4.0]), 0.0);
        // The second feature has stood at 1 so far.
        assert_eq!(of([1.0, 1.0], [2.0, 0.0]), 1.0);
        assert_eq!(of([1.0, 1.0 + 1e-9], [2.0, 0.0]), 0.0);
        assert_eq!(of([0.0, 1.0], [0.0, 0.0]), 1.0);
        assert_eq!(start.clone().update(&[0.0, 1.0], 1.0, 0.0, |_| 1.0), 0.0);
        assert_eq!(Centre::new(0).update(&[], 1.0, 1.0, |_| 0.0), 1.0);
    }

    #[test]
    fn a_row_of_no_weight_and_a_constant_feature() {
        let mut c = Centre::new(1);
        c.update(&[7.0], 1.0, 0.0, |_| 0.0);
        assert_eq!(c, Centre::new(1));
        for _ in 0..5 {
            c.update(&[2.0], 0.5, 1.0, |_| 0.0);
        }
        assert_eq!(c.mean(0), 2.0);
        let held = c.clone();
        c.update(&[1e9], 1.0, 0.0, |_| 0.0);
        assert_eq!(c, held);
        // A value unlike the rest moves it only by the variance the fit has.
        c.update(&[4.0], 1.0, held.w, |_| 0.0);
        assert_eq!(c.mean(0), 2.0);
        c.update(&[6.0], 1.0, c.w, |_| 2.0);
        assert_eq!(c.mean(0), 3.0);
        assert!(c.has_shape(1) && !c.has_shape(0) && !c.has_shape(2));
        for damage in [f64::NAN, f64::INFINITY] {
            let (mut w, mut m) = (c.clone(), c.clone());
            (w.w, m.m[0]) = (damage, damage);
            assert!(!w.has_shape(1) && !m.has_shape(1));
        }
    }
}
