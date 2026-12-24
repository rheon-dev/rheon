//! The expected information of a value binned to a lattice, on a line and on
//! a half line, against the bins summed one by one far past the mass.

use super::*;

/// A location-scale law by its distribution function, `(F, 1 − F)`.
type Law = fn(f64) -> (f64, f64);

fn normal(z: f64) -> (f64, f64) {
    let f = |z: f64| 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
    (f(z), f(-z))
}

/// Student's t with one degree of freedom, whose tails hold mass far out.
fn cauchy(z: f64) -> (f64, f64) {
    let a = z.atan() / std::f64::consts::PI;
    let tail = (1.0 / z.abs()).atan() / std::f64::consts::PI;
    if z > 0.0 {
        (0.5 + a, tail)
    } else if z < 0.0 {
        (tail, 0.5 - a)
    } else {
        (0.5, 0.5)
    }
}

/// `P(a < X <= b)` of `law` at `(loc, s)`.
fn mass(law: Law, a: f64, b: f64, loc: f64, s: f64) -> f64 {
    let (fa, sa) = law((a - loc) / s);
    let (fb, sb) = law((b - loc) / s);
    if fa <= 0.5 { fb - fa } else { sa - sb }
}

/// `ln P` of the bin `(a, b]` and its slopes in `(loc, ln s)`.
fn binned(law: Law, a: f64, b: f64, loc: f64, s: f64) -> Option<(f64, [f64; 2])> {
    let p = mass(law, a, b, loc, s);
    if !(p > 0.0) {
        return None;
    }
    let d = 1e-5 * s;
    let l = |loc: f64, s: f64| libm::log(mass(law, a, b, loc, s));
    let g = [
        (l(loc + d, s) - l(loc - d, s)) / (2.0 * d),
        (l(loc, s * (1e-5f64).exp()) - l(loc, s * (-1e-5_f64).exp())) / 2e-5,
    ];
    Some((libm::log(p), g))
}

fn outer(acc: &mut [f64; 3], p: f64, g: [f64; 2]) {
    acc[0] += p * g[0] * g[0];
    acc[1] += p * g[0] * g[1];
    acc[2] += p * g[1] * g[1];
}

/// The mean over the two half-shifted grids of `Σ_k P_k g_k g_kᵀ`, the walk
/// starting at `center`.
fn line_sum(law: Law, center: f64, h: f64, loc: f64, s: f64, reach: i64) -> [f64; 3] {
    let mut total = [0.0; 3];
    for phase in [0.0, 0.5] {
        for k in -reach..=reach {
            let y = center + (phase + k as f64) * h;
            if let Some((ll, g)) = binned(law, y - 0.5 * h, y + 0.5 * h, loc, s) {
                outer(&mut total, 0.5 * ll.exp(), g);
            }
        }
    }
    total
}

fn line(law: Law, center: f64, h: f64, loc: f64, s: f64) -> Option<[f64; 3]> {
    // The law's density, from its distribution function.
    let density = move |z: f64| mass(law, z - 1e-5, z + 1e-5, 0.0, 1.0) / 2e-5;
    phase_avg_info(
        center,
        s,
        h,
        [1.0 / (s * s), 0.0, 2.0],
        |y| binned(law, y - 0.5 * h, y + 0.5 * h, loc, s),
        |x| law((x - loc) / s),
        |x| {
            let lp = |loc: f64, s: f64| libm::log(density((x - loc) / s) / s);
            Some([
                (lp(loc + 1e-5 * s, s) - lp(loc - 1e-5 * s, s)) / (2e-5 * s),
                (lp(loc, s * 1e-5f64.exp()) - lp(loc, s * (-1e-5_f64).exp())) / 2e-5,
            ])
        },
    )
}

/// The largest difference over the three entries, against the diagonal.
fn apart(got: [f64; 3], want: [f64; 3]) -> f64 {
    (0..3).map(|i| (got[i] - want[i]).abs()).fold(0.0, f64::max) / (want[0] + want[2])
}

/// On a line, over a light tail and a heavy one, centred on the law and off
/// it. The sum is within 2e-6 of the bins' on the normal and 4e-5 on the
/// Cauchy, whose far bins it takes in six wider ones.
#[test]
fn the_line_sum_is_the_bins_sum() {
    for (h, s, off) in [
        (1.0, 1.0, 0.0),
        (0.5, 0.8, 2.3),
        (2.5, 1.0, -1.1),
        (0.2, 1.0, 0.0),
    ] {
        let got = line(normal, 0.3 + off, h, 0.3, s).expect("information");
        let want = line_sum(normal, 0.3 + off, h, 0.3, s, 4000);
        let d = apart(got, want);
        assert!(d <= 1e-5, "normal h {h} s {s} off {off}: {got:?} {want:?}");
    }
    for (h, s) in [(0.5, 1.0), (1.0, 2.0), (4.0, 1.0)] {
        let got = line(cauchy, 0.3, h, 0.3, s).expect("information");
        let want = line_sum(cauchy, 0.3, h, 0.3, s, 200_000);
        let d = apart(got, want);
        assert!(d <= 1e-4, "cauchy h {h} s {s}: {got:?} {want:?}");
    }
}

/// A lattice far finer than the scale carries the continuous information; a
/// step or a scale that is none has none, nor a continuous one that is no
/// number.
#[test]
fn a_fine_lattice_is_continuous_and_a_bad_one_has_no_information() {
    let cont = [2.0, 0.5, 3.0];
    let call = |h: f64, s: f64, cont: [f64; 3]| {
        phase_avg_info::<2, 3>(0.0, s, h, cont, |_| None, |_| (0.5, 0.5), |_| None)
    };
    let pos = |h: f64, s: f64, cont: [f64; 3]| {
        positive_lattice_info::<2, 3>(0.0, s, h, cont, |_| None, |_| (0.0, 0.0), |_| None)
    };
    for f in [
        &call as &dyn Fn(f64, f64, [f64; 3]) -> Option<[f64; 3]>,
        &pos,
    ] {
        assert_eq!(f(0.1, 1.0, cont), Some(cont));
        assert_eq!(f(0.1, 1.0, [2.0, f64::NAN, 3.0]), None);
        for (h, s) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (1.0, 0.0),
            (1.0, -1.0),
            (1.0, f64::INFINITY),
            (1.0, f64::NAN),
        ] {
            assert_eq!(f(h, s, cont), None, "h {h} s {s}");
        }
        // At `h = FINE_RATIO * s` the bins are summed, not the continuous one.
        assert_ne!(f(FINE_RATIO, 1.0, cont), Some(cont));
    }
}

/// The exponential above `floc` with mean `m`, and the Lomax, whose tail
/// holds mass far out.
fn exponential(d: f64, m: f64) -> (f64, f64) {
    let s = (-d.max(0.0) / m).exp();
    (1.0 - s, s)
}

fn lomax(d: f64, m: f64) -> (f64, f64) {
    let s = (1.0 + d.max(0.0) / m).powf(-1.2);
    (1.0 - s, s)
}

/// `ln P` of the half-line bin of `y`, and its slopes in the scale's log
/// and in the shift of `floc` (two, as the sums take them).
fn positive_bin(law: Law2, floc: f64, h: f64, m: f64, y: f64) -> Option<(f64, [f64; 2])> {
    let a = (y - 0.5 * h - floc).max(0.0);
    let b = y + 0.5 * h - floc;
    let p = |m: f64, shift: f64| {
        let (fa, sa) = law((a - shift).max(0.0), m);
        let (fb, sb) = law(b - shift, m);
        if fa <= 0.5 { fb - fa } else { sa - sb }
    };
    let base = p(m, 0.0);
    if !(base > 0.0) {
        return None;
    }
    let d = 1e-5_f64;
    let g = [
        (libm::log(p(m * d.exp(), 0.0)) - libm::log(p(m * (-d).exp(), 0.0))) / (2.0 * d),
        (libm::log(p(m, d * m)) - libm::log(p(m, -d * m))) / (2.0 * d),
    ];
    Some((libm::log(base), g))
}

type Law2 = fn(f64, f64) -> (f64, f64);

/// On a half line, `floc` off 0, the sum is the bins' sum, within the wider
/// far bins' error on the heavy tail.
#[test]
fn the_half_line_sum_is_the_bins_sum() {
    let cases: [(Law2, f64, f64, f64, i64, f64); 5] = [
        (exponential, 1.5, 1.0, 1.0, 400, 1e-5),
        (exponential, 0.0, 0.5, 2.0, 2000, 1e-5),
        (exponential, 2.0, 3.0, 1.0, 400, 1e-5),
        (lomax, 0.5, 1.0, 1.0, 300_000, 2e-4),
        (lomax, 0.0, 0.4, 0.5, 300_000, 2e-4),
    ];
    for (i, (law, floc, h, m, reach, tol)) in cases.into_iter().enumerate() {
        let bin = |y: f64| positive_bin(law, floc, h, m, y);
        let got = positive_lattice_info(
            floc,
            m,
            h,
            [1.0, 0.0, 1.0],
            bin,
            |x| law(x - floc, m),
            |x| {
                let d = x - floc;
                let h = 1e-4 * d;
                let lp = |m: f64, shift: f64| {
                    let (_, sa) = law(d - h - shift, m);
                    let (_, sb) = law(d + h - shift, m);
                    libm::log((sa - sb) / (2.0 * h))
                };
                let e = 1e-5_f64;
                Some([
                    (lp(m * e.exp(), 0.0) - lp(m * (-e).exp(), 0.0)) / (2.0 * e),
                    (lp(m, e * m) - lp(m, -e * m)) / (2.0 * e),
                ])
            },
        )
        .expect("information");
        let mut want = [0.0; 3];
        for k in 0..=reach {
            if let Some((ll, g)) = bin(floc + k as f64 * h) {
                outer(&mut want, ll.exp(), g);
            }
        }
        let d = apart(got, want);
        assert!(d <= tol, "case {i}: {got:?} {want:?}");
    }
}
