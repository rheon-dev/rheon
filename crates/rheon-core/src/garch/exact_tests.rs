//! The exact projection onto garch's limits against its definition: of every
//! set of limits taken as active, the point nearest in the metric among those
//! that break none ([`nearest`]), which reads no multiplier.

use super::super::fit::{egarch_set, set_of};
use super::*;
use crate::GarchVol;

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }

    fn power(&mut self, least: f64) -> f64 {
        10f64.powf(least * self.unit())
    }
}

/// The projection of `x` onto `set` in the metric `m` by enumeration, each
/// coordinate in units of `u`, solved by faer's LU for the move from `x`:
/// `(y − x) / u`.
fn nearest(set: &HalfSpaces, x: &[f64], m: &[f64], u: &[f64]) -> Vec<f64> {
    let (n, r) = (set.n, set.b.len());
    let mu: Vec<f64> = (0..n * n).map(|e| m[e] * u[e / n] * u[e % n]).collect();
    // Each row to length 1 in those units, and what it lacks at `x`.
    let mut a = Vec::new();
    let mut lack = Vec::new();
    for (row, b) in set.a.chunks(n).zip(&set.b) {
        let w: Vec<f64> = row.iter().zip(u).map(|(a, u)| a * u).collect();
        let len = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        lack.push((b - row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>()) / len);
        a.extend(w.iter().map(|v| v / len));
    }
    let far = lack.iter().fold(1.0f64, |t, v| t.max(v.abs()));
    let mut best: Option<(f64, Vec<f64>)> = None;
    for mask in 0u32..1 << r {
        let s: Vec<usize> = (0..r).filter(|i| mask >> i & 1 == 1).collect();
        if s.len() > n {
            continue;
        }
        let q = n + s.len();
        let (mut k, mut rhs) = (vec![0.0; q * q], vec![0.0; q]);
        for i in 0..n {
            k[i * q..i * q + n].copy_from_slice(&mu[i * n..(i + 1) * n]);
            for (c, &row) in s.iter().enumerate() {
                k[i * q + n + c] = a[row * n + i];
                k[(n + c) * q + i] = a[row * n + i];
            }
        }
        for (c, &row) in s.iter().enumerate() {
            rhs[n + c] = lack[row];
        }
        let d = crate::oracle::solve(&k, &rhs);
        let d = &d[..n];
        // NaN breaks a limit; a dependent set's point is off its own.
        let holds = (0..r).all(|i| {
            let at: f64 = a[i * n..(i + 1) * n]
                .iter()
                .zip(d)
                .map(|(a, d)| a * d)
                .sum();
            let v = at - lack[i];
            v >= -1e-9 * far && (v <= 1e-9 * far || !s.contains(&i))
        });
        if !holds {
            continue;
        }
        let f = crate::oracle::dot3((0..n * n).map(|e| (d[e / n], mu[e], d[e % n])));
        if best.as_ref().is_none_or(|(least, _)| f < *least) {
            best = Some((f, d.to_vec()));
        }
    }
    best.expect("a limit's point").1
}

/// Two limits of a hair's width and one of length 1, in the identity: the
/// multipliers are 1e9 and 1e-4, and the point broken by the second is not
/// excused by the first.
#[test]
fn a_multiplier_is_judged_in_its_own_units() {
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        b: vec![0.0, -5e-4, 4e-4],
        n: 2,
    };
    let eye = [1.0, 0.0, 0.0, 1.0];
    for far in [1.0, 1e3, 1e9, 1e15] {
        assert_eq!(
            set.project_exact(&[-far, 0.0], &eye),
            Some(vec![0.0, -4e-4])
        );
    }
    // The set that holds the wrong side is stationary only with a multiplier
    // of -5e-4; the right one's are 1e9 and 4e-4.
    assert_eq!(set.kkt(&[0, 1], &[-1e9, 0.0], &eye), None);
    assert_eq!(set.kkt(&[0, 2], &[-1e9, 0.0], &eye), Some(vec![0.0, -4e-4]));
    // And none active, or one alone, is not in the set.
    assert_eq!(set.kkt(&[], &[-1e9, 0.0], &eye), None);
    assert_eq!(set.kkt(&[2], &[-1e9, 0.0], &eye), None);
}

/// `α ≥ 0`, `β ≥ 0` and `α + β ≤ 1 − 10⁻⁴` have no point in common, so no
/// metric makes one of them.
#[test]
fn limits_with_no_common_point_give_none() {
    let set = set_of(GarchVol::Garch, 0, 1e-6);
    let mut r = Draw(11);
    for _ in 0..500 {
        let (m, u) = metric(&mut r, &[0.05, 0.01, 0.02], 0.05);
        let x: Vec<f64> = u.iter().map(|u| 30.0 * u * r.normal()).collect();
        for s in [vec![1, 2, 3], vec![0, 1, 2, 3]] {
            assert_eq!(set.kkt(&s, &x, &m), None, "{s:?} from {x:?}");
        }
    }
}

/// The inverse of a covariance of standard errors `u` with random
/// correlations, `ill` on its diagonal, and `u`.
fn metric(r: &mut Draw, u: &[f64], ill: f64) -> (Vec<f64>, Vec<f64>) {
    let n = u.len();
    let c: Vec<f64> = (0..n * n).map(|_| r.normal()).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = (0..n).map(|k| c[i * n + k] * c[j * n + k]).sum();
        }
        v[i * n + i] += ill;
    }
    let sd: Vec<f64> = (0..n).map(|i| v[i * n + i].sqrt()).collect();
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] /= sd[i] * sd[j];
        }
    }
    let inv = crate::oracle::inverse(&v);
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = 0.5 * (inv[i * n + j] + inv[j * n + i]) / (u[i] * u[j]);
        }
    }
    (m, u.to_vec())
}

#[test]
fn the_exact_projection_is_the_nearest_point_that_breaks_no_limit() {
    against_the_nearest(120);
}

#[test]
#[ignore = "extended: a second or more (68 s)"]
fn the_exact_projection_is_the_nearest_point_over_many_draws() {
    against_the_nearest(3000);
}

/// Over each process's limits with up to two inputs, variances from 1e-16 to
/// 1, inputs from 1 to 1e10 and points up to a hundred standard errors off,
/// drawn about the limits' corners.
fn against_the_nearest(cases: usize) {
    let mut r = Draw(1053);
    let mut projected = 0;
    for case in 0..cases {
        let v = r.power(-16.0);
        let size = r.power(10.0);
        let q = case % 3;
        let top = 1.0 - 1e-4;
        let or = |r: &mut Draw, a: f64, b: f64| if r.unit() < 0.5 { a } else { b };
        let (vol, mut at, mut u) = match case % 4 {
            0 => {
                let (a, b) = (0.1 * r.unit(), top - 0.05 * r.unit());
                let at = vec![0.0, or(&mut r, 0.0, a), or(&mut r, 0.0, b)];
                (GarchVol::Garch, at, vec![0.05 * v, 0.01, 0.02])
            }
            1 => {
                let (g, b) = (-0.05 * r.unit(), top - 0.05 * r.unit());
                let at = vec![0.0, 0.05, or(&mut r, 0.0, g), or(&mut r, 0.0, b)];
                (GarchVol::Gjr, at, vec![0.05 * v, 0.01, 0.015, 0.02])
            }
            2 => {
                let d = or(&mut r, 0.0, 0.8);
                let phi = or(&mut r, 0.0, (1.0 - d) / 2.0);
                let at = vec![0.0, phi, d, or(&mut r, 0.0, phi + d)];
                (GarchVol::Figarch, at, vec![0.05 * v, 0.03, 0.05, 0.05])
            }
            _ => {
                let at = vec![-1.0, or(&mut r, 0.0, 1.0), or(&mut r, -1.0, 1.0), top];
                (GarchVol::Egarch, at, vec![0.05, 0.03, 0.03, 0.02])
            }
        };
        let set = if q == 0 && vol == GarchVol::Egarch {
            egarch_set()
        } else {
            set_of(vol, q, 1e-6 * v)
        };
        at.extend(vec![0.0; q]);
        u.extend(vec![0.05 * v / size; q]);
        let (m, u) = metric(&mut r, &u, 0.05);
        let off = 0.1 * r.power(3.0);
        let x: Vec<f64> = at
            .iter()
            .zip(&u)
            .map(|(at, u)| at + off * u * r.normal())
            .collect();
        if set.holds(&x, 1e-15) {
            continue;
        }
        projected += 1;
        let tag = format!("case {case} {vol:?} v {v:e} inputs {q} of {size:e}");
        let want = nearest(&set, &x, &m, &u);
        let y = set
            .project_exact(&x, &m)
            .unwrap_or_else(|| panic!("{tag}: none"));
        let far = want.iter().fold(1.0f64, |t, d| t.max(d.abs()));
        for i in 0..set.n {
            let d = (y[i] - x[i]) / u[i];
            assert!(
                (d - want[i]).abs() <= 1e-6 * far,
                "{tag}: coordinate {i} moved {d} standard errors, not {}",
                want[i]
            );
        }
    }
    assert!(projected > cases * 4 / 5, "{projected}");
}

/// The refined solve meets each equation to its own rounding where the
/// elimination alone meets a small one to that of the largest; a system it
/// already meets is left, and a singular one has no answer.
#[test]
fn a_refined_solve_meets_every_equation_to_its_own_size() {
    let mut r = Draw(3);
    let worst = |a: &[f64], b: &[f64], x: &[f64]| {
        let n = b.len();
        (0..n)
            .map(|i| {
                let t: Vec<f64> = (0..n).map(|j| a[i * n + j] * x[j]).collect();
                let size = b[i].abs() + t.iter().map(|t| t.abs()).sum::<f64>();
                (b[i] - crate::oracle::sum(t)).abs() / size
            })
            .fold(0.0, f64::max)
    };
    let (mut alone, mut refined) = (0.0f64, 0.0f64);
    for _ in 0..300 {
        let n = 5;
        // Rows and columns in units apart by up to 1e6.
        let (e, f): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (r.power(6.0), r.power(-6.0))).unzip();
        let a: Vec<f64> = (0..n * n)
            .map(|k| r.normal() * e[k / n] * f[k % n])
            .collect();
        let b: Vec<f64> = e.iter().map(|e| e * r.normal()).collect();
        alone = alone.max(worst(&a, &b, &lu_solve(&a, n, &b).unwrap()));
        refined = refined.max(worst(&a, &b, &lu_solve_refined(&a, n, &b).unwrap()));
    }
    assert!(
        refined < 4e-15 && alone > 10.0 * refined,
        "{refined:e} {alone:e}"
    );
    let eye = [1.0, 0.0, 0.0, 2.0];
    assert_eq!(lu_solve_refined(&eye, 2, &[3.0, 5.0]), Some(vec![3.0, 2.5]));
    assert_eq!(
        lu_solve_refined(&[1.0, 2.0, 2.0, 4.0], 2, &[1.0, 1.0]),
        None
    );
}
