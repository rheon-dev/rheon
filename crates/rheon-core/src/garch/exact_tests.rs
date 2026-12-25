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
    let wrong = set.kkt(&[0, 1], &[-1e9, 0.0], &eye);
    assert_eq!(wrong, Some((vec![0.0, -5e-4], 1e18, false)));
    let right = set.kkt(&[0, 2], &[-1e9, 0.0], &eye);
    assert_eq!(right, Some((vec![0.0, -4e-4], 1e18, true)));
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
        FACTORED.set(0);
        refined = refined.max(worst(&a, &b, &lu_solve_refined(&a, n, &b).unwrap()));
        assert_eq!(FACTORED.get(), 1);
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

/// A correction past the doubles is not taken: `49 (1/49)` leaves the first
/// equation a rounding of 128, and the second's pivot, `1e-310`, takes its
/// share of that to infinity. The elimination's own answer stands.
#[test]
fn a_correction_past_the_doubles_leaves_the_solve_as_it_was() {
    let size = (1u64 << 60) as f64;
    let x0 = size * (1.0 / 49.0);
    let (a, b) = ([49.0, 0.0, 1.0, 1e-310], [size, x0]);
    assert_eq!((size - 49.0 * x0).abs(), 128.0);
    assert_eq!(Lu::of(&a, 2).unwrap().solve(&[size - 49.0 * x0, 0.0]), None);
    assert_eq!(lu_solve_refined(&a, 2, &b), Some(vec![x0, 0.0]));
}

/// The distance of `y` from `z` in the metric.
fn apart(m: &[f64], y: &[f64], z: &[f64]) -> f64 {
    let n = y.len();
    let d: Vec<f64> = y.iter().zip(z).map(|(y, z)| y - z).collect();
    crate::oracle::dot3((0..n * n).map(|e| (d[e / n], m[e], d[e % n]))).sqrt()
}

/// The review of 2026-12-25's problem: `β ≥ 0` alone is active and `ω`'s floor
/// met with a multiplier of 0, where the metric's condition leaves the point
/// without the floor off it by 3e-10 of its size and the floor's multiplier
/// read below 0. The minimizer is from exact rational arithmetic.
#[test]
fn a_limit_met_without_a_multiplier_has_an_answer() {
    let set = set_of(GarchVol::Garch, 0, 3.055_481_099_283_01e-23);
    let x = [
        7.516_236_075_786_404e-16,
        -0.177_043_806_274_451_54,
        -1.060_837_214_780_558_5,
    ];
    let m = [
        5.215_425_712_807_814_4e42,
        1.728_493_042_657_840_3e28,
        -4.945_778_661_653_232_7e27,
        1.728_493_042_657_840_3e28,
        57_285_635_150_119.05,
        -16_391_282_727_190.818,
        -4.945_778_661_653_232_7e27,
        -16_391_282_727_190.818,
        4_690_080_271_145.518,
    ];
    let want = [3.057_184_820_995_010_7e-23, 0.353_285_374_346_827_6, 0.0];
    let y = set.project_exact(&x, &m).expect("the nearest point");
    let off = apart(&m, &y, &want);
    assert!(off < 1e-5, "{off:e} standard errors: {y:?}");
}

/// Points moved off a corner of two limits along `M⁻¹` times the normal of
/// one, so that the corner is the nearest point and the other limit has a
/// multiplier of 0, at conditions of 1e6 to 1e10. Without the comparison of
/// objectives some had no answer.
#[test]
fn a_projection_that_lands_on_an_edge_has_an_answer() {
    let mut r = Draw(7);
    let mut refused = 0;
    for case in 0..600 {
        let v = r.power(-16.0);
        let set = set_of(GarchVol::Garch, 0, 1e-6 * v);
        let top = 1.0 - 1e-4;
        // A corner, the limit that pushes and the one that is only met.
        let (corner, push) = [
            ([v, 0.0, top], 1),
            ([v, 0.0, top], 3),
            ([v, 0.0, 0.0], 2),
            ([1e-6 * v, 0.0, 0.5], 1),
            ([1e-6 * v, 0.3, 0.0], 2),
        ][case % 5];
        let u = [0.05 * v, 0.01, 0.02];
        // A covariance of two directions, and 1e-6 to 1e-10 of a third.
        let c: Vec<f64> = (0..6).map(|_| r.normal()).collect();
        let ill = 1e-6 * r.power(-4.0);
        let cov: Vec<f64> = (0..9)
            .map(|e| {
                let (i, j) = (e / 3, e % 3);
                let v = c[2 * i] * c[2 * j] + c[2 * i + 1] * c[2 * j + 1];
                v + if i == j { ill } else { 0.0 }
            })
            .collect();
        let inv = crate::oracle::inverse(&cov);
        let m: Vec<f64> = (0..9)
            .map(|e| 0.5 * (inv[e] + inv[e % 3 * 3 + e / 3]) / (u[e / 3] * u[e % 3]))
            .collect();
        let normal = &set.a[push * 3..(push + 1) * 3];
        let Some(step) = chol_solve(&m, 3, normal) else {
            continue;
        };
        let length = normal.iter().zip(&step).map(|(a, s)| a * s).sum::<f64>();
        let far = 0.001 * r.power(5.0) / length.sqrt();
        let x: Vec<f64> = corner.iter().zip(&step).map(|(y, s)| y - far * s).collect();
        if set.holds(&x, 1e-15) {
            continue;
        }
        let y = set
            .project_exact(&x, &m)
            .unwrap_or_else(|| panic!("case {case}: no answer"));
        let off = apart(&m, &y, &corner);
        assert!(off < 1e-3, "case {case}: {off:e} standard errors, {y:?}");
        let sets = (0u32..16).map(|b| (0..4).filter(|i| b >> i & 1 == 1).collect::<Vec<_>>());
        let mut sets = sets.filter(|s| s.len() <= 3);
        refused += usize::from(!sets.any(|s| set.kkt(&s, &x, &m).is_some_and(|k| k.2)));
    }
    // The draws reach what the test is of.
    assert!(refused >= 10, "{refused}");
}

/// A multiplier of exactly 0 is not below 0, and the least below 0 is.
#[test]
fn a_multiplier_of_zero_is_stationary() {
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.0, 0.0],
        n: 2,
    };
    let eye = [1.0, 0.0, 0.0, 1.0];
    let on = |x1: f64| set.kkt(&[0, 1], &[-1.0, x1], &eye).unwrap().2;
    assert!(on(0.0) && on(-1e-300));
    assert!(!on(1e-300));
}

/// A limit is on its plane within `1e-12` of its terms' size, on each side.
#[test]
fn a_limit_is_met_to_its_terms_rounding() {
    let set = HalfSpaces {
        a: vec![1.0],
        b: vec![1.0],
        n: 1,
    };
    // At `x`, its own point with no limit active, the size is `2 x + 1`.
    let side = |x: f64| set.on_planes(&[], &[x], &[1.0]).unwrap().sides[0];
    assert!(side(1.0 + 3.1e-12) == Side::Inside && side(1.0 + 2.9e-12) == Side::On);
    assert!(side(1.0 - 3.1e-12) == Side::Outside && side(1.0 - 2.9e-12) == Side::On);
    assert!(set.kkt(&[], &[1.0 - 2.9e-12], &[1.0]).is_some());
    assert!(set.kkt(&[], &[1.0 - 3.1e-12], &[1.0]).is_none());
    // An empty set of its own two sides has no point.
    let none = HalfSpaces {
        a: vec![1.0, -1.0],
        b: vec![1.0, 0.0],
        n: 1,
    };
    assert_eq!(none.project_exact(&[0.5], &[1.0]), None);
}

/// The walk from any guess gives the enumeration's answer or none, and none
/// where a second set may pass as well.
#[test]
fn a_walk_ends_at_the_enumerations_answer() {
    let mut r = Draw(29);
    let (mut walked, mut all) = (0, 0);
    let mut solves = [0usize; 2];
    let solved = |f: &mut dyn FnMut()| {
        FACTORED.set(0);
        f();
        FACTORED.get()
    };
    for case in 0..400 {
        let vol = [GarchVol::Garch, GarchVol::Gjr][case % 2];
        let set = set_of(vol, 3, 1e-6);
        let u = [&[0.05, 0.01, 0.02, 0.02][..set.n - 3], &[0.05; 3]].concat();
        let (m, _) = metric(&mut r, &u, 0.05);
        let x: Vec<f64> = u.iter().map(|u| 5.0 * u * r.normal()).collect();
        if set.holds(&x, 1e-15) {
            continue;
        }
        let guess: Vec<usize> = (0..set.b.len()).filter(|_| r.unit() < 0.3).collect();
        let (mut want, mut got) = (None, None);
        let enumerated = solved(&mut || want = set.project_exact(&x, &m));
        let walk = solved(&mut || got = set.walk_from(guess.clone(), &x, &m));
        all += 1;
        if got.is_some() {
            assert_eq!(got, want, "case {case} from {guess:?}");
            walked += 1;
            solves[0] += enumerated;
            solves[1] += walk;
        }
    }
    assert!(walked * 10 > all * 9, "{walked} of {all}");
    assert!(solves[1] * 5 < solves[0], "{solves:?}");

    // `x ≥ 0`, `y ≥ 0`, `x + y ≥ 0`.
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        b: vec![0.0; 3],
        n: 2,
    };
    let eye = [1.0, 0.0, 0.0, 1.0];
    // One limit, with the others clear of the point, is the answer; at the
    // corner all three are met, and on the edge one has no multiplier.
    let clear = set.walk_from(vec![], &[-1.0, 3.0], &eye);
    assert_eq!(clear, Some(vec![0.0, 3.0]));
    assert_eq!(set.walk_from(vec![0, 1], &[-1.0, -1.0], &eye), None);
    let quadrant = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.0; 2],
        n: 2,
    };
    let from = |x: [f64; 2]| quadrant.walk_from(vec![0, 1], &x, &eye);
    assert_eq!(from([-1.0, -1.0]), Some(vec![0.0, 0.0]));
    assert_eq!(from([-1.0, 0.0]), None);
    // More limits than coordinates, or two sides of one, have no point.
    assert_eq!(set.walk_from(vec![0, 1, 2], &[-1.0, 3.0], &eye), None);
}

/// Where the sweeps fall short, a projection takes a few solves to the
/// enumeration's hundreds, and ends at its point.
#[test]
fn a_projection_starts_from_where_the_sweeps_stopped() {
    let mut r = Draw(41);
    let set = set_of(GarchVol::Garch, 3, 1e-6);
    let u = [0.05, 0.01, 0.02, 0.05, 0.05, 0.05];
    let mut solves = [0; 2];
    let mut short = 0;
    for _ in 0..300 {
        // Nearly collinear, so that the sweeps crawl.
        let c: Vec<f64> = (0..6).map(|_| r.normal()).collect();
        let cov: Vec<f64> = (0..36)
            .map(|e| c[e / 6] * c[e % 6] + if e / 6 == e % 6 { 1e-4 } else { 0.0 })
            .collect();
        let inv = crate::oracle::inverse(&cov);
        let m: Vec<f64> = (0..36)
            .map(|e| 0.5 * (inv[e] + inv[e % 6 * 6 + e / 6]) / (u[e / 6] * u[e % 6]))
            .collect();
        let x: Vec<f64> = u.iter().map(|u| 5.0 * u * r.normal()).collect();
        FACTORED.set(0);
        let y = set.project_metric(&x, &m).unwrap();
        let taken = FACTORED.get();
        if taken == 0 {
            continue;
        }
        FACTORED.set(0);
        assert_eq!(Some(y), set.project_exact(&x, &m));
        short += 1;
        solves[0] += taken;
        solves[1] += FACTORED.get();
    }
    assert!(short >= 30, "{short}");
    assert!(solves[0] * 5 < solves[1], "{solves:?} in {short}");
}

/// The unfinished sweeps' guess is the limits within `1e-9` of a standard
/// error, whatever the length of a limit's row.
#[test]
fn the_guess_is_the_limits_at_the_point() {
    let set = HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 1e6, 1e-6, 0.0],
        b: vec![0.0, 0.0, 1e-6],
        n: 2,
    };
    assert_eq!(set.met(&[0.9e-9, 1.1e-9]), vec![0, 2]);
    assert_eq!(set.met(&[1.1e-9, 0.9e-9]), vec![1, 2]);
    assert_eq!(set.met(&[2.0, -1.0]), vec![1]);
}
