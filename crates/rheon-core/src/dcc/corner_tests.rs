//! The start's fit where constant correlation, `a = b = 0`, is on its way: a
//! point at which `b` says nothing of the likelihood and `a` may still raise
//! it. The likelihood is written out here for two series, from its
//! definition, and shares nothing with the model's.

use super::tests::normal;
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

    fn fit(&self) -> fit::Fit {
        let rows = fit::Rows {
            z: &self.z,
            stride: 2,
            w: &self.w,
            k: 2,
            qbar: &self.qbar,
            nbar: &self.nbar,
        };
        let p = if self.nbar.is_empty() { 2 } else { 3 };
        crate::scratch::with_borrow_mut(&WORK, |w| fit::fit(&rows, p, self.delta(), w)).unwrap()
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
/// parameters there had no solution, so the fit of 68 of these 400 streams
/// stopped below a point that `a` alone led to. (A higher point past a dip is
/// another maximum, which no ascent finds.)
#[test]
fn the_fit_goes_on_from_a_corner_where_b_says_nothing() {
    for asymmetric in [false, true] {
        let (mut short, mut at_corner, mut most) = (0, 0, 0.0f64);
        for seed in 0..400u64 {
            let n = 12 + (seed as usize * 7) % 69;
            let s = Short::new(n, 0.3, asymmetric, 1 + 7919 * seed);
            let got = s.fit();
            let here = s.likelihood(&got.theta);
            at_corner += usize::from(got.theta.iter().all(|v| *v == 0.0));
            let mut best = here;
            for i in [0, 2] {
                if i >= got.theta.len() {
                    continue;
                }
                for step in [1e-4, 1e-3, 5e-3] {
                    let mut th = got.theta.clone();
                    th[i] += step;
                    let c = fit::coefs(th.len(), s.delta());
                    if c.iter().zip(&th).map(|(c, t)| c * t).sum::<f64>() <= PERSISTENCE_CAP {
                        best = best.max(s.likelihood(&th));
                    }
                }
            }
            if best > here + 1e-9 {
                short += 1;
                most = most.max(2.0 * (best - here));
            }
        }
        assert_eq!(short, 0, "asymmetric {asymmetric}: by up to {most}");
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
    // Little information is information, and the step takes it, to the bound.
    let faint = gain(&[0.0, 1e-3], &[80.0, 0.0, 0.0, 1e-6]);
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
