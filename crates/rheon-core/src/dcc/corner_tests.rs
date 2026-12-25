//! The start's fit where constant correlation, `a = b = 0`, is on its way: a
//! point at which `b` says nothing of the likelihood and `a` may still raise
//! it. The likelihood is written out here for two series, from its
//! definition, and shares nothing with the model's.

use super::tests::{cfg, normal, ys};
use super::*;
use crate::oracle;

/// A short stream of two series and its targets, as the start forms them.
struct Short {
    z: Vec<f64>,
    w: Vec<f64>,
    qbar: Vec<f64>,
    nbar: Vec<f64>,
}

impl Short {
    /// `n` rows of independent normals mixed to a correlation of `rho`.
    fn new(n: usize, rho: f64, asymmetric: bool, seed: u64) -> Self {
        let mut s = seed;
        let mut z = Vec::new();
        let mut qbar = vec![0.0; 4];
        let mut nbar = vec![0.0; if asymmetric { 4 } else { 0 }];
        for t in 0..n {
            let (x, y) = (normal(&mut s), normal(&mut s));
            let row = [x, rho * x + (1.0 - rho * rho).sqrt() * y];
            update_targets(&mut qbar, &mut nbar, &row, 1.0 / (t + 1) as f64, 2);
            z.extend(row);
        }
        Self {
            z,
            w: vec![1.0; n],
            qbar,
            nbar,
        }
    }

    fn delta(&self) -> f64 {
        if self.nbar.is_empty() {
            return 0.0;
        }
        region::delta(&self.qbar, &self.nbar, 2, &mut Vec::new()).unwrap()
    }

    fn rows(&self) -> fit::Rows<'_> {
        fit::Rows {
            z: &self.z,
            stride: 2,
            w: &self.w,
            k: 2,
            qbar: &self.qbar,
            nbar: &self.nbar,
        }
    }

    fn fit(&self) -> fit::Fit {
        let p = if self.nbar.is_empty() { 2 } else { 3 };
        let delta = self.delta();
        crate::scratch::with_borrow_mut(&WORK, |w| fit::fit(&self.rows(), p, delta, w)).unwrap()
    }

    /// The model's score and information at `theta`.
    fn score(&self, theta: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (_, g, h) = crate::scratch::with_borrow_mut(&WORK, |w| {
            fit::objective(&self.rows(), theta, true, w)
        })
        .unwrap();
        (g, h)
    }

    /// How far the likelihood-ratio statistic rises from `theta` within a
    /// small step of `a`, or of `g`, inside the set.
    fn rise(&self, theta: &[f64]) -> f64 {
        let here = self.likelihood(theta);
        let mut best = here;
        for i in [0, 2] {
            if i >= theta.len() {
                continue;
            }
            for step in [1e-4, 1e-3, 5e-3] {
                let mut th = theta.to_vec();
                th[i] += step;
                let c = fit::coefs(th.len(), self.delta());
                if c.iter().zip(&th).map(|(c, t)| c * t).sum::<f64>() <= PERSISTENCE_CAP {
                    best = best.max(self.likelihood(&th));
                }
            }
        }
        2.0 * (best - here)
    }

    /// The stream of the family below at `seed`.
    fn of(seed: u64, asymmetric: bool) -> Self {
        Self::new(
            12 + (seed as usize * 7) % 69,
            0.3,
            asymmetric,
            1 + 7919 * seed,
        )
    }

    /// `Σ −½(ln(1 − ρ²) + (z₁² − 2ρz₁z₂ + z₂²)/(1 − ρ²))`, `ρ` the
    /// correlation of `Q`, and `Q` by its recursion.
    fn likelihood(&self, theta: &[f64]) -> f64 {
        let (a, b) = (theta[0], theta[1]);
        let g = theta.get(2).copied().unwrap_or(0.0);
        let bar = |m: &[f64], i: usize| m.get(i).copied().unwrap_or(0.0);
        let entry = [0, 1, 3];
        let mut q = entry.map(|i| self.qbar[i]);
        let mut sum = 0.0;
        for row in self.z.chunks(2) {
            let (x, y) = (row[0], row[1]);
            let rho = q[1] / (q[0] * q[2]).sqrt();
            let rest = 1.0 - rho * rho;
            sum -= 0.5 * (rest.ln() + (x * x - 2.0 * rho * x * y + y * y) / rest);
            let (m, n) = (x.min(0.0), y.min(0.0));
            let (zz, nn) = ([x * x, x * y, y * y], [m * m, m * n, n * n]);
            for e in 0..3 {
                q[e] = (1.0 - a - b) * self.qbar[entry[e]] - g * bar(&self.nbar, entry[e])
                    + a * zz[e]
                    + g * nn[e]
                    + b * q[e];
            }
        }
        sum
    }
}

/// The likelihood rises in no direction of `a` (or of `g`) from where the fit
/// stops. At `a = b = 0` it does not turn on `b`, and a step solved for both
/// parameters there had no solution, so the fit of 68 of the first 400 streams
/// stopped below a point that `a` alone led to. (A higher point past a dip is
/// another maximum, which no ascent finds.)
#[test]
fn the_fit_goes_on_from_a_corner_where_b_says_nothing() {
    for asymmetric in [false, true] {
        let (mut short, mut at_corner) = (vec![], 0);
        for seed in 0..400 {
            let s = Short::of(seed, asymmetric);
            let got = s.fit();
            at_corner += usize::from(got.theta.iter().all(|v| *v == 0.0));
            let rise = s.rise(&got.theta);
            if rise > 2e-9 {
                short.push((seed, got.theta, rise));
            }
        }
        assert!(short.is_empty(), "asymmetric {asymmetric}: {short:?}");
        assert!(at_corner > 20, "{at_corner}");
    }
}

/// The projected step's gain where `b` has no information is that of the
/// others alone: `½ g_a²/G_aa` where the likelihood rises in `a`, and 0 where
/// it falls, `a` being at its bound, or stands. It was infinite, a fit short of
/// its optimum, whichever it was.
#[test]
fn the_gain_at_the_corner_is_the_informed_parameters() {
    let gain = |g: &[f64], h: &[f64]| {
        let p = g.len();
        fit::projected_gain(&vec![0.0; p], g, h, &vec![1.0; p])
    };
    let h = [80.0, 0.0, 0.0, 0.0];
    let rising = gain(&[2.0, 0.0], &h);
    assert!((rising - 0.5 * 4.0 / 80.0).abs() < 1e-12, "{rising}");
    assert_eq!(gain(&[-2.0, 0.0], &h), 0.0);
    assert_eq!(gain(&[0.0, 0.0], &h), 0.0);
    // With `g` beside `a`, both steps' gain: ½ gᵀG⁻¹g over the two.
    let h3 = [80.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 50.0];
    let both = gain(&[2.0, 0.0, 1.0], &h3);
    let want = 0.5 * oracle::quad_form(&[80.0, 30.0, 30.0, 50.0], &[2.0, 1.0]);
    assert!((both - want).abs() < 1e-10, "{both} against {want}");
    // No parameter informed: nothing to gain.
    assert_eq!(gain(&[0.0, 0.0], &[0.0; 4]), 0.0);
    // Little information is information where the recursion has feedback, and
    // the step takes it, to the bound; without, it is a rounding's.
    let faint_at = |a: f64| {
        fit::projected_gain(
            &[a, 0.0],
            &[0.0, 1e-3],
            &[80.0, 0.0, 0.0, 1e-6],
            &[1.0, 1.0],
        )
    };
    assert_eq!(faint_at(0.0), 0.0);
    let faint = faint_at(1e-9);
    let want = 1e-3 * PERSISTENCE_CAP - 0.5 * 1e-6 * PERSISTENCE_CAP.powi(2);
    assert!((faint - want).abs() < 1e-9, "{faint} against {want}");
}

/// A coordinate the projection holds at 0 is 0, where the solve leaves it a
/// residue, and one it does not hold is not: in metrics of no special form,
/// from points outside each face.
#[test]
fn a_coordinate_held_at_its_bound_is_exactly_there() {
    let mut s = 5u64;
    let (mut held, mut free) = (0, 0);
    for _ in 0..2000 {
        let m: Vec<f64> = (0..9).map(|_| normal(&mut s)).collect();
        let mut h = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                h[i * 3 + j] = (0..3).map(|k| m[i * 3 + k] * m[j * 3 + k]).sum::<f64>();
            }
            h[i * 3 + i] += 0.1;
        }
        let x: Vec<f64> = (0..3).map(|_| 0.4 * normal(&mut s)).collect();
        let y = region::project(&x, &h, &[1.0, 1.0, 0.7], PERSISTENCE_CAP);
        for v in y {
            assert!(v == 0.0 || v > 1e-12, "a residue: {v:e}");
            if v == 0.0 { held += 1 } else { free += 1 }
        }
    }
    assert!(held > 1000 && free > 1000, "{held} {free}");
}

/// The same at `a = 0` and `b > 0`, where the recursion leaves `b` a residue
/// for its information: a step solved in it threw `b` to an end by the sign
/// of a rounding, the likelihood did not change, and the fit stopped there
/// though it rises in `a` at that end. These are the streams of the family,
/// of its first 4,000, on which that befell this crate or a port of it.
#[test]
fn a_rounding_does_not_throw_b_where_the_feedback_is_zero() {
    let symmetric = [
        680, 715, 1278, 1289, 1348, 1644, 2598, 2886, 3014, 3408, 3498, 3911,
    ];
    let asymmetric = [
        1021, 1090, 1300, 1381, 1405, 1557, 1644, 1750, 1991, 2725, 3241, 3478,
    ];
    for (seeds, asymmetric) in [(symmetric, false), (asymmetric, true)] {
        for seed in seeds {
            let s = Short::of(seed, asymmetric);
            let got = s.fit();
            let rise = s.rise(&got.theta);
            assert!(
                rise <= 2e-9,
                "{asymmetric}, {seed}: {:?} {rise:e}",
                got.theta
            );
            assert!(got.sound(), "{asymmetric}, {seed}: {:e}", got.gain);
        }
    }
}

/// What `b` says is read from `theta`: nothing where the feedback is 0,
/// whatever residue the sums leave, and what they hold anywhere else.
#[test]
fn b_is_uninformed_exactly_where_the_feedback_is_zero() {
    // The residue is there: an iterate of a stream above.
    let (g, h) = Short::of(1644, false).score(&[0.0, 0.386_130_993_613_542_6]);
    assert!(g[1] != 0.0 && h[3] > 0.0 && h[3] < 1e-20, "{g:?} {h:?}");

    let (g, h) = ([-0.6, 1e-17], [80.0, 1e-16, 1e-16, 1e-31]);
    let apart = (vec![-0.6, 0.0], vec![80.0, 0.0, 0.0, 80.0]);
    assert_eq!(fit::informed(&[0.0, 0.4], &g, &h), apart);
    assert_eq!(fit::informed(&[0.0, 0.0], &g, &h), apart);
    let as_is = (g.to_vec(), h.to_vec());
    assert_eq!(fit::informed(&[1e-300, 0.4], &g, &h), as_is);

    let g3 = [-0.6, 1e-17, 0.2];
    let h3 = [80.0, 1e-16, 30.0, 1e-16, 1e-31, 1e-15, 30.0, 1e-15, 90.0];
    let as_is = (g3.to_vec(), h3.to_vec());
    assert_eq!(fit::informed(&[0.0, 0.4, 0.01], &g3, &h3), as_is);
    assert_eq!(fit::informed(&[0.01, 0.4, 0.0], &g3, &h3), as_is);
    let apart = (
        vec![-0.6, 0.0, 0.2],
        vec![80.0, 0.0, 30.0, 0.0, 90.0, 0.0, 30.0, 0.0, 90.0],
    );
    assert_eq!(fit::informed(&[0.0, 0.4, 0.0], &g3, &h3), apart);

    // Another parameter's is nothing where it is exactly 0, as before.
    let (g, h) = fit::informed(&[0.1, 0.4], &[0.0, 1.0], &[0.0, 0.0, 0.0, 5.0]);
    assert_eq!((g, h), (vec![0.0, 1.0], vec![5.0, 0.0, 0.0, 5.0]));
    let (_, h) = fit::informed(&[0.0, 0.4], &[0.0, 0.0], &[0.0; 4]);
    assert_eq!(h, [1.0, 0.0, 0.0, 1.0], "nothing known at all");
}

/// A model saved after its start goes on within 1e-13 of a correlation of what
/// releases up to 2.2.0 served, and within 1e-11 of the log-likelihood's size
/// (measured: 7e-15 and 4e-12, the second where `Q` is all but singular). They
/// left a coordinate the projection holds at 0 a residue, which each row's
/// parameters carry into `Q`: the same saved state is run on under both forms,
/// on given parameters the targets leave outside the set and on estimated ones
/// that meet its bounds.
#[test]
fn a_saved_started_state_goes_on_within_a_rounding_of_the_older_projection() {
    let (mut worst, mut moved) = ([0.0_f64; 2], 0);
    for seed in 0..60u64 {
        for given in [
            None,
            Some(vec![0.001, 0.6, 0.9]),
            Some(vec![0.02, 0.05, 1.5]),
            Some(vec![0.3, 0.002, 1.2]),
        ] {
            let estimated = given.is_none();
            let mut m = Dcc::new(cfg(2, true, given)).unwrap();
            let mut s = seed;
            let mut row = |rho: f64| {
                let (x, y) = (normal(&mut s), normal(&mut s));
                ys(&[x, rho * x + (1.0 - rho * rho).sqrt() * y])
            };
            let mut t = 0;
            while !(m.started() && t >= 100) && t < 3000 {
                // a correlation that moves, so that an estimate starts
                m.step(&[], &row(0.8 * (f64::from(t) / 40.0).sin()), 1.0, 1.0);
                t += 1;
            }
            assert!(m.started() || estimated, "seed {seed}");
            let (mut new, mut old) = (m.clone(), m);
            for _ in 0..1000 {
                // independent rows, on which `a` and `g` fall to 0
                let z = row(0.0);
                let want = new.step(&[], &z, 1.0, 1.0);
                region::switches::KEEP.with(|k| k.set(true));
                let got = old.step(&[], &z, 1.0, 1.0);
                region::switches::KEEP.with(|k| k.set(false));
                assert_eq!(want.pred.len(), 2, "the correlation and the log-likelihood");
                for (i, (a, b)) in want.pred.iter().zip(&got.pred).enumerate() {
                    assert_eq!(a.is_nan(), b.is_nan());
                    if !a.is_nan() {
                        let of = if i == 0 { 1.0 } else { 1.0 + a.abs() };
                        worst[i] = worst[i].max((a - b).abs() / of);
                        moved += usize::from(a.to_bits() != b.to_bits());
                    }
                }
            }
        }
    }
    let residue = region::switches::KEPT.with(std::cell::Cell::get);
    assert!(residue > 0.0 && moved > 0, "no state reached it");
    assert!(worst[0] <= 1e-13 && worst[1] <= 1e-11, "{worst:?}");
}
