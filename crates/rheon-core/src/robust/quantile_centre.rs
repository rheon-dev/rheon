//! Where the rows of a level's store are, in the features, and how much of a
//! row's weight the level takes ([`super::quantile_level`]).
//!
//! The level's rows are read at `x̄`, the point the fit's moves are read at,
//! and that point is their mean: each feature's over the rows learned, each at
//! the weight the store takes it at.
//!
//! A row's residual says something of the level as far as it is noise. The rest
//! is the slopes' error at the row's place, and grows with how far out it is:
//!
//! ```text
//! s  = w/(W + w)                 the row's share of the weight learned
//! d² = Σᵢ (xᵢ − x̄ᵢ)²/gᵢ          how far out it is
//! φ  = min(1, 1/(s·d²))          the share of its weight taken
//! x̄ ← x̄ + s·φ·(x − x̄)
//! ```
//!
//! `gᵢ` is the feature's variance in the rows the coefficients are read from, a
//! Newton fit's those in its band, before this one. So `s·d²` is the row's
//! leverage as the fit reads its rows, feature by feature: the variance of the
//! fit's prediction there over the noise's. Up to 1 the residual is mostly
//! noise and the row is taken whole. Past it the row is taken at the weight at
//! which the two are equal. Nothing in it is tuned.
//!
//! One row alone past the fit's reach therefore moves `x̄` by less the further
//! out it is. A plain mean goes where no row is on one wild value: 1e6 among a
//! thousand rows about 0 puts it at 1,000. The fit answers such a row by a
//! change of the feature's coefficient, which moves the prediction of every
//! other row by next to nothing and the fit at that mean by hundreds of
//! deviations, and the level followed it there. A run of them is no part of
//! `gᵢ` until the fit has answered it, and once it has they are rows like the
//! others.
//!
//! A feature that has not varied and is off its value has no variance to be
//! judged by: the fit knows nothing of the place, and the row is not taken
//! until the feature's variance is in the coefficients. The first row is.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Centre {
    /// The decayed weight of every row learned.
    w: f64,
    /// Each feature's mean over them, a row at the share of its weight taken.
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
    /// the variance `var` of each feature. What comes back is `φ`, the share of
    /// its weight the level takes it at (the module docs): 1 for the first, 0
    /// for one of no weight and where a feature that has not varied is off its
    /// value. `W` counts every row whole, as the fit learns it.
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
        let mut far = 0.0;
        for (i, (m, &x)) in self.m.iter().zip(x).enumerate() {
            let d = x - *m;
            if d != 0.0 {
                let var = var(i);
                far += if var > 0.0 {
                    d * d / var
                } else {
                    f64::INFINITY
                };
            }
        }
        let leverage = share * far;
        let phi = if first || leverage <= 1.0 {
            1.0
        } else if leverage.is_nan() {
            0.0
        } else {
            1.0 / leverage
        };
        if phi > 0.0 {
            let by = share * phi;
            for (m, &x) in self.m.iter_mut().zip(x) {
                *m += by * (x - *m);
            }
        }
        phi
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

    /// Of the rows `x`, each at the variance of those before it.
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
            // The first rows alone are ever past the fit's reach: a few of them,
            // of 2,000 or of e^-20 of the weight.
            let off = if lam == 1.0 { 5e-3 } else { 1e-7 };
            assert!(
                (c.mean(0) - mean).abs() < off,
                "{lam}: {} {mean}",
                c.mean(0)
            );
        }
    }

    /// 100 rows of weight 1 at 0 and 1 in the two features.
    fn hundred() -> Centre {
        let mut c = Centre::new(2);
        c.start(100.0, |i| i as f64);
        c
    }

    /// A row is taken whole up to a leverage of 1 and at the inverse of it past
    /// that, its distance read from where the mean was before it.
    #[test]
    fn a_row_past_the_fits_reach_is_taken_at_the_inverse_of_its_leverage() {
        let of = |x: [f64; 2], var: [f64; 2]| hundred().update(&x, 1.0, 1.0, |i| var[i]);
        // Of 3 + 1 rows the share is a quarter: `2²/4` is 1 exactly.
        let mut three = Centre::new(1);
        three.start(3.0, |_| 0.0);
        let at = |x: f64| three.clone().update(&[x], 1.0, 1.0, |_| 1.0);
        assert_eq!((at(2.0), at(-2.0), at(1.0), at(0.0)), (1.0, 1.0, 1.0, 1.0));
        for past in [2.0 * (1.0 + 1e-9), 3.0, -50.0, 1e6] {
            let (got, want) = (at(past), 4.0 / (past * past));
            assert!(got < 1.0, "{past}: {got}");
            assert!((got / want - 1.0).abs() < 1e-12, "{past}: {got} {want}");
        }
        // Over the features: `1²/2 + (x − 1)²/4` of a row in 101.
        for x in [1.0 + 100.0, 1.0 - 3e4] {
            let far = 0.5 + 0.25 * (x - 1.0) * (x - 1.0);
            let got = of([1.0, x], [2.0, 4.0]);
            assert!((got * far / 101.0 - 1.0).abs() < 1e-12, "{x}: {got}");
        }
        assert_eq!(of([1.0, 1.0 + 20.0], [2.0, 4.0]), 1.0);
        assert_eq!(of([1.0, 1e300], [2.0, 4.0]), 0.0);
        // A heavier row, or a shorter memory, has more of the fit.
        let share = |lam: f64, w: f64| {
            let mut c = hundred();
            c.update(&[30.0, 1.0], lam, w, |_| 1.0) * 900.0
        };
        assert!((share(1.0, 5.0) / (105.0 / 5.0) - 1.0).abs() < 1e-12);
        assert!((share(0.5, 1.0) / 51.0 - 1.0).abs() < 1e-12);
    }

    /// The mean moves by the share of the weight that was taken, in every
    /// feature alike, and the weight learned counts the row whole.
    #[test]
    fn the_mean_moves_by_the_weight_taken() {
        for (x, w) in [([3.0, -2.0], 1.0), ([400.0, 2.0], 1.0), ([7.0, 1e5], 4.0)] {
            let mut c = hundred();
            let phi = c.update(&x, 0.5, w, |_| 1.0);
            let share = w / (50.0 + w);
            for (i, x) in x.iter().enumerate() {
                let (from, want) = (i as f64, i as f64 + share * phi * (x - i as f64));
                assert!(
                    (c.mean(i) - want).abs() <= 1e-14 * (1.0 + x.abs()),
                    "{x} {w}: {} {want} from {from}",
                    c.mean(i)
                );
            }
            assert_eq!(c.w, 50.0 + w);
        }
        // One feature far out takes its own pull and every other's with it.
        let mut c = hundred();
        c.update(&[1e9, 2.0], 1.0, 1.0, |_| 1.0);
        assert!(c.mean(0).abs() < 1e-8 && (c.mean(1) - 1.0).abs() < 1e-15);
    }

    /// Where a feature that has not varied is off its value the row is not
    /// taken, however near; where every such one is at its value the others
    /// say. The first row is taken, wherever it is; one of no weight is not.
    #[test]
    fn a_place_the_fit_knows_nothing_of_is_not_taken() {
        let of = |x: [f64; 2], var: [f64; 2]| {
            let mut c = hundred();
            let phi = c.update(&x, 1.0, 1.0, |i| var[i]);
            (phi, c.mean(0), c.mean(1))
        };
        assert_eq!(of([1.0, 1.0], [2.0, 0.0]), (1.0, 1.0 / 101.0, 1.0));
        assert_eq!(of([1.0, 1.0 + 1e-9], [2.0, 0.0]), (0.0, 0.0, 1.0));
        assert_eq!(of([0.0, 1.0], [0.0, 0.0]), (1.0, 0.0, 1.0));
        let mut first = Centre::new(2);
        assert_eq!(first.update(&[5.0, -1e9], 1.0, 1e-9, |_| 0.0), 1.0);
        assert_eq!((first.mean(0), first.mean(1)), (5.0, -1e9));
        // Aged to nothing, the next row is the first again.
        assert_eq!(first.update(&[3.0, 4.0], 0.0, 1.0, |_| 0.0), 1.0);
        assert_eq!((first.mean(0), first.mean(1)), (3.0, 4.0));
        assert_eq!(hundred().update(&[0.0, 1.0], 1.0, 0.0, |_| 1.0), 0.0);
        assert_eq!(Centre::new(0).update(&[], 1.0, 1.0, |_| 0.0), 1.0);
        // A row of no share of the weight, at no distance the doubles hold.
        let mut heavy = hundred();
        heavy.w = 1e300;
        assert_eq!(heavy.update(&[0.0, 2.0], 1.0, 1e-100, |_| 0.0), 0.0);
        assert_eq!(heavy.update(&[0.0, 2.0], 1.0, 1e-100, |_| 1.0), 1.0);
        // A feature that is no number is no place: no share, no mean moved.
        assert_eq!(of([1.0, f64::NAN], [2.0, 2.0]), (0.0, 0.0, 1.0));
    }

    /// Twenty wild rows in a run, the fit's variance as it was before them:
    /// each moves the mean by the inverse of its distance.
    #[test]
    fn a_run_of_wild_values_moves_it_by_next_to_nothing() {
        let mut c = of(&rows(1_000, 2), 1.0);
        let before = c.mean(0);
        for _ in 0..20 {
            c.update(&[1e6], 1.0, 1.0, |_| 1.0);
        }
        let by = c.mean(0) - before;
        assert!(by > 1e-6 && by < 3e-5, "{by}");
    }

    /// A lasting change of scale, once the fit has the rows, is followed.
    #[test]
    fn a_change_of_scale_is_caught_up_with() {
        let x = rows(1_000, 3);
        let late: Vec<f64> = rows(1_000, 4).iter().map(|x| 1e6 * (x + 3.0)).collect();
        let c = of(&[x, late].concat(), 0.99);
        assert!((c.mean(0) / 3e6 - 1.0).abs() < 0.1, "{}", c.mean(0));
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
        // A value unlike the rest moves it once the fit has a variance there.
        c.update(&[4.0], 1.0, held.w, |_| 0.0);
        assert_eq!(c.mean(0), 2.0);
        c.update(&[4.0], 1.0, c.w, |_| 2.0);
        assert_eq!(c.mean(0), 3.0);
        assert!(c.has_shape(1) && !c.has_shape(0) && !c.has_shape(2));
        for damage in [f64::NAN, f64::INFINITY] {
            let (mut w, mut m) = (c.clone(), c.clone());
            (w.w, m.m[0]) = (damage, damage);
            assert!(!w.has_shape(1) && !m.has_shape(1));
        }
    }
}
