//! FIGARCH's start likelihood off its set: the curvature's probes step there,
//! and read the weights as they are.

use super::*;
use crate::garch::filter::Filter;
use crate::garch::optim::curvature;

const M: usize = 100;

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// 2,000 rows of a FIGARCH at `theta` after 3,000 discarded.
fn series(theta: [f64; 4], seed: u64) -> Vec<[f64; 2]> {
    let mut s = seed;
    let mut f = Filter::new(GarchVol::Figarch, 4, M, 1.0);
    let mut out = Vec::new();
    for t in 0..5_000 {
        let v = f.variance(GarchVol::Figarch, &theta, &[], 4, 1.0);
        let (a, b) = (uniform(&mut s), uniform(&mut s));
        let e = v.sqrt() * (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
        f.push(GarchVol::Figarch, e, v, &[0.0; 4]);
        if t >= 3_000 {
            out.push([e, 1.0]);
        }
    }
    out
}

/// The log-likelihood from the definition: `λ(L) = 1 − (1 − φL)(1 − L)^d /
/// (1 − βL)`, its coefficients whatever their sign.
fn plain(rows: &[[f64; 2]], bc: f64, th: &[f64]) -> f64 {
    let (phi, d, beta) = (th[1], th[2], th[3]);
    let mut pi = vec![1.0; M + 1];
    for j in 1..=M {
        pi[j] = pi[j - 1] * (j as f64 - 1.0 - d) / j as f64;
    }
    let mut lam = vec![1.0; M + 1];
    for j in 1..=M {
        lam[j] = pi[j] - phi * pi[j - 1] + beta * lam[j - 1];
    }
    (0..rows.len())
        .map(|t| {
            let past = |j: usize| if j <= t { rows[t - j][0].powi(2) } else { bc };
            let h = th[0] / (1.0 - beta) - (1..=M).map(|j| lam[j] * past(j)).sum::<f64>();
            assert!(h > 0.0);
            -0.5 * ((std::f64::consts::TAU * h).ln() + rows[t][0].powi(2) / h)
        })
        .sum()
}

/// Minus the second differences of [`plain`], two steps extrapolated.
fn hessian(rows: &[[f64; 2]], bc: f64, th: [f64; 4]) -> Vec<f64> {
    let at = |i: usize, j: usize, h: f64| {
        let step = |a: f64, b: f64| {
            let mut x = th;
            x[i] += a * h * if i == 0 { th[0] } else { 1.0 };
            x[j] += b * h * if j == 0 { th[0] } else { 1.0 };
            plain(rows, bc, &x)
        };
        let unit = [i, j].iter().filter(|k| **k == 0).count() as i32;
        -(step(1.0, 1.0) - step(1.0, -1.0) - step(-1.0, 1.0) + step(-1.0, -1.0))
            / (4.0 * h * h * th[0].powi(unit))
    };
    (0..16)
        .map(|e| (4.0 * at(e / 4, e % 4, 5e-4) - at(e / 4, e % 4, 1e-3)) / 3.0)
        .collect()
}

/// The curvature is the likelihood's Hessian on each face where a weight is
/// 0, though a probe there leaves the set and takes the weight below 0;
/// inside the set; and at a point off it.
#[test]
fn the_curvature_on_a_face_is_the_likelihoods_hessian() {
    for (name, theta, off) in [
        ("beta = phi + d", [0.1, 0.2, 0.4, 0.2 + 0.4], 0.0),
        ("beta = phi + d, phi = 0", [0.1, 0.0, 0.4, 0.4], 0.0),
        ("2 phi + d = 1", [0.1, 0.3, 0.4, 0.2], 0.0),
        ("inside", [0.1, 0.2, 0.4, 0.55], 0.0),
        ("off", [0.1, 0.2, 0.4, 0.2 + 0.4], 1e-3),
    ] {
        // Samples whose Hessian is positive definite at each point, without
        // which there is no curvature to read.
        for seed in [2, 3, 9] {
            let rows = series(theta, seed);
            let bc = backcast(&rows);
            let mut at = theta;
            at[3] += off;
            let obj = |x: &[f64], g: bool| figarch_likelihood(&rows, bc, M, x, g);
            let got = curvature(&obj, &at, &[1.0; 4]).expect(name);
            let want = hessian(&rows, bc, at);
            let gap = |e: usize| {
                let size = (want[e / 4 * 5] * want[e % 4 * 5]).sqrt();
                (got[e] - want[e]).abs() / size
            };
            let worst = (0..16).map(gap).fold(0.0, f64::max);
            assert!(worst < 1e-5, "{name} {seed}: off by {worst:e}");
        }
    }
}

/// A weight below 0 is the rounding of 0, and read so, within `1e-12` of
/// each side of the set, and is itself further out, where a far return takes
/// a variance below 0 and the point is refused, as any such probe was.
#[test]
fn a_weight_below_0_is_read_as_0_only_where_the_set_holds_the_point() {
    let mut rows: Vec<[f64; 2]> = (0..120)
        .map(|i| [f64::from(i % 5) * 0.5 - 1.0, 1.0])
        .collect();
    rows[60] = [1e10, 1e-20];
    let on = |phi: f64, d: f64, past: f64| {
        let mut beta = phi + d + past;
        while d - beta + phi >= 0.0 {
            beta = beta.next_up();
        }
        [0.1, phi, d, beta]
    };
    for (name, point) in [
        (
            "beta",
            (|out| (0.1, 0.2, out)) as fn(f64) -> (f64, f64, f64),
        ),
        ("phi", |out| (-out, 0.3, 0.0)),
        ("2 phi + d", |out| (0.3 + 0.5 * out, 0.4, 0.0)),
    ] {
        for (out, held) in [(0.0, true), (5e-13, true), (1e-11, false), (1e-5, false)] {
            let (phi, d, past) = point(out);
            let theta = on(phi, d, past);
            let got = figarch_likelihood(&rows, 1.0, M, &theta, false).f;
            assert_eq!(got.is_finite(), held, "{name} out by {out:e}: {got}");
        }
    }
}
