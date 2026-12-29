//! The expected information of a value binned to a lattice, on a line and on
//! a half line, against the bins summed one by one far past the mass.

use super::*;
use crate::dist_fit::start::Start;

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
    if p.is_nan() || p <= 0.0 {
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

/// The normal's information is of the step over the scale alone, so it is one
/// at every location: to the bit once the location's last place is over
/// `10⁻⁸` of the shorter of the step and the scale, and nearer in within the
/// rounding of the bins' edges about it. Read about the location throughout,
/// it was 0 for a location `10¹⁷` steps from 0.
#[test]
fn the_normals_information_is_the_same_however_far_the_location_is() {
    let mut apart = 0;
    for (h, s) in [
        (0.5, 1.0),
        (1.0, 1.0),
        (3.0, 1.0),
        (0.01, 0.02),
        (40.0, 9.0),
    ] {
        let m = NormalLattice { h };
        let ln_s = libm::log(s);
        let s = libm::exp(ln_s);
        let want = m.info(&[0.0, ln_s]).expect("information");
        // Where the location's last place is `10⁻⁸` of the shorter length.
        let turn = 1e-8 * h.min(s) / f64::EPSILON;
        for loc in [1.0001, 10.0, 1e4, 1e9, 1e250].map(|by| by * turn) {
            for loc in [loc, -loc] {
                assert_eq!(m.info(&[loc, ln_s]), Some(want), "{h} {s} {loc:e}");
            }
        }
        for loc in [0.9999, 0.77, 0.31, 1e-3, 1e-6].map(|by| by * turn) {
            for loc in [loc, -loc] {
                let got = m.info(&[loc, ln_s]).expect("information");
                for (g, w, size) in [
                    (got[0], want[0], want[0]),
                    (got[1], want[1], libm::sqrt(want[0] * want[2])),
                    (got[2], want[2], want[2]),
                ] {
                    assert!((g - w).abs() <= 1e-6 * size, "{h} {s} {loc:e}: {g} {w}");
                }
                apart += usize::from(got != want);
            }
        }
    }
    // Nearer in the bins stay about the location, as saved fits have them; at
    // a step of a power of 2 their edges are exact there, and the sums one.
    assert!(apart > 0);
}

/// A law of scale 1 whose density falls from `floc`.
const FALLING: Shape = Shape {
    mode: 0.0,
    bulk: 0.0,
    width: 1.0,
    left: 1.0,
};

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
        positive_lattice_info(
            0.0,
            s,
            h,
            cont,
            &FALLING,
            |_| None,
            |_| None,
            |_| (0.0, 0.0),
            |_| None,
        )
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
    if base.is_nan() || base <= 0.0 {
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

/// On a half line, `floc` off 0, the sum is the bins' sum. The exponentials
/// end within the first 81 bins; the Lomax laws are integrated past them.
#[test]
fn the_half_line_sum_is_the_bins_sum() {
    let cases: [(Law2, f64, f64, f64, i64, f64); 5] = [
        (exponential, 1.5, 1.0, 1.0, 400, 1e-5),
        (exponential, 0.0, 0.5, 2.0, 2000, 1e-5),
        (exponential, 2.0, 3.0, 1.0, 400, 1e-5),
        (lomax, 0.5, 1.0, 1.0, 300_000, 1e-6),
        (lomax, 0.0, 0.4, 0.5, 300_000, 1e-6),
    ];
    for (i, (law, floc, h, m, reach, tol)) in cases.into_iter().enumerate() {
        let bin = |y: f64| positive_bin(law, floc, h, m, y);
        let got = positive_lattice_info(
            floc,
            m,
            h,
            [1.0, 0.0, 1.0],
            &Shape {
                bulk: m.ln(),
                ..FALLING
            },
            bin,
            bin,
            |x| law(x - floc, m),
            |d| {
                let h = 1e-4 * d;
                let lp = |m: f64, shift: f64| {
                    let (_, sa) = law(d - h - shift, m);
                    let (_, sb) = law(d + h - shift, m);
                    libm::log((sa - sb) / (2.0 * h))
                };
                let e = 1e-5_f64;
                let g = [
                    (lp(m * e.exp(), 0.0) - lp(m * (-e).exp(), 0.0)) / (2.0 * e),
                    (lp(m, e * m) - lp(m, -e * m)) / (2.0 * e),
                ];
                Some((lp(m, 0.0), g))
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
        assert!(d <= tol, "case {i}: {d:e} {got:?} {want:?}");
    }
}

/// The normal binned to a lattice: every bin's log probability and slopes,
/// a spread that is none refused, and the information the bins' sum, or the
/// continuous `(1/s², 0, 2)` where the lattice is far finer than `s`.
#[test]
fn the_normals_bins_and_information_are_their_definitions() {
    let m = NormalLattice { h: 0.6 };
    for (loc, ln_s) in [(0.0, 0.0), (1.3, -0.4), (-2.0, 0.7)] {
        let s = f64::exp(ln_s);
        for y in [loc, loc + 0.6, loc - 1.8, loc + 3.0] {
            let (ll, g) = m.eval(y, &[loc, ln_s]).expect("a bin");
            let (want, slopes) = binned(normal, y - 0.3, y + 0.3, loc, s).unwrap();
            assert!(
                (ll - want).abs() <= 1e-10 * (1.0 + want.abs()),
                "{ll} {want}"
            );
            for i in 0..2 {
                assert!(
                    (g[i] - slopes[i]).abs() <= 1e-4 * (1.0 + slopes[i].abs()),
                    "loc {loc} ln_s {ln_s} y {y} slope {i}: {} {}",
                    g[i],
                    slopes[i]
                );
            }
        }
        let got = m.info(&[loc, ln_s]).expect("information");
        let want = line_sum(normal, loc, 0.6, loc, s, 4000);
        assert!(apart(got, want) <= 1e-5, "{loc} {ln_s}: {got:?} {want:?}");
    }
    let fine = NormalLattice { h: 0.05 };
    assert_eq!(fine.info(&[1.0, 0.0]), Some([1.0, 0.0, 2.0]));
    let s = 2.0_f64;
    let got = fine.info(&[1.0, s.ln()]).unwrap();
    assert!(
        (got[0] - 0.25).abs() < 1e-12 && got[1] == 0.0 && got[2] == 2.0,
        "{got:?}"
    );
    for ln_s in [f64::NAN, -1000.0, 1000.0] {
        assert!(m.eval(0.0, &[0.0, ln_s]).is_none(), "{ln_s}");
        assert!(m.info(&[0.0, ln_s]).is_none(), "{ln_s}");
    }
}

/// The weighted lower median of `v`.
fn median(mut v: Vec<(f64, f64)>) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = v.iter().map(|r| r.1).sum();
    let mut acc = 0.0;
    for (x, w) in v {
        acc += w;
        if acc >= 0.5 * total {
            return x;
        }
    }
    unreachable!("the weights reach their total")
}

/// The start is the median and the MAD's spread; where half the weight sits
/// on one value and the tail is light, the mean distance's spread, not under
/// a quarter step; and no start where the rows do not differ.
#[test]
fn the_normals_start_is_the_median_and_the_mads_spread() {
    let h = 1.0;
    let m = NormalLattice { h };
    let guess = |rows: &[(f64, f64)], kappa: f64, floc: Option<f64>| {
        let mut start = Start::default();
        for &(y, w) in rows {
            start.push(y, w, 1000);
        }
        let total: f64 = rows.iter().map(|r| r.1).sum();
        m.initial_guess(&start, total, kappa, floc)
    };
    let rows = [(1.0, 1.0), (4.0, 2.0), (9.0, 1.0), (2.0, 0.5), (7.0, 1.5)];
    for floc in [None, Some(3.0)] {
        let loc = floc.unwrap_or_else(|| median(rows.to_vec()));
        let mad = median(rows.iter().map(|r| ((r.0 - loc).abs(), r.1)).collect());
        let got = guess(&rows, 1.0, floc).expect("a start");
        assert_eq!(got[0], loc);
        assert!(
            (got[1] - f64::ln(1.482_602_218_505_602 * mad)).abs() <= 1e-12,
            "{got:?}"
        );
    }
    // Most of the weight on one value: the MAD is 0.
    let held = [(5.0, 8.0), (11.0, 1.0), (1.0, 1.0)];
    let mean_ad = (8.0 * 0.0 + 6.0 + 4.0) / 10.0;
    let got = guess(&held, 0.1, None).expect("a start");
    let want = f64::ln(std::f64::consts::FRAC_PI_2.sqrt() * mean_ad);
    assert_eq!(got[0], 5.0);
    assert!((got[1] - want).abs() <= 1e-12, "{got:?} {want}");
    assert_eq!(guess(&held, 0.25, None), None, "a heavy tail");
    assert_eq!(guess(&held, 3.0, None), None);
    // A mean distance under a quarter step is held there.
    let near = [(5.0, 100.0), (5.5, 1.0)];
    let got = guess(&near, 0.1, None).expect("a start");
    assert!((got[1] - f64::ln(0.25 * h)).abs() <= 1e-12, "{got:?}");
    assert_eq!(guess(&[(5.0, 1.0), (5.0, 1.0)], 0.1, None), None);
    assert_eq!(guess(&[(5.0, 1.0)], 0.1, Some(5.0)), None);
}

/// The normal's box holds the location at `floc` where one is given, and any
/// finite pair is inside it; one direction pins it.
#[test]
fn the_normals_box_is_the_plane_or_the_line_at_floc() {
    let m = NormalLattice { h: 1.0 };
    assert_eq!(
        m.param_box(None),
        (
            [f64::NEG_INFINITY, f64::NEG_INFINITY],
            [f64::INFINITY, f64::INFINITY]
        )
    );
    assert_eq!(
        m.param_box(Some(2.0)),
        ([2.0, f64::NEG_INFINITY], [2.0, f64::INFINITY])
    );
    assert!(m.theta_in_bounds(&[1.0, -3.0], None));
    assert!(!m.theta_in_bounds(&[f64::NAN, 0.0], None));
    assert!(!m.theta_in_bounds(&[0.0, f64::INFINITY], Some(0.0)));
    assert_eq!(m.pinned(&[0.0, 0.0]), vec![[0.0, 1.0]]);
}

/// A walk started off the law's centre still sums its two tails each on its
/// own side, the wider bins scored at their geometric middles out from the
/// start. The Cauchy's scores there differ from the near ones, which they do
/// not at its centre.
#[test]
fn the_line_sum_started_off_centre_is_still_the_bins_sum() {
    for (h, s, off, tol) in [(0.5, 1.0, 2.3, 2e-4), (4.0, 0.5, 0.5, 1e-4)] {
        let got = line(cauchy, 0.3 + off, h, 0.3, s).expect("information");
        let want = line_sum(cauchy, 0.3 + off, h, 0.3, s, 200_000);
        let d = apart(got, want);
        assert!(d <= tol, "cauchy h {h} s {s} off {off}: {d:e}");
    }
    let (h, s, off) = (0.3, 1.0, 5.0);
    let got = line(normal, 0.3 + off, h, 0.3, s).expect("information");
    let want = line_sum(normal, 0.3 + off, h, 0.3, s, 4000);
    let d = apart(got, want);
    assert!(d <= 5e-6, "normal h {h} off {off}: {d:e}");
}

/// Where the tail is too heavy for any bin to end the walk, the information
/// is the sum of the mode's bin and the 80 past it, and the integral of the
/// score's outer product over the law beyond. The score here is `(d / (1 + d),
/// 1 / d)`, not the law's own, so that each entry has its own integrand.
#[test]
fn a_heavy_half_line_is_integrated_past_its_bins() {
    /// `∫ s sᵀ f` of the Lomax law, `f = 1.2 (1 + d)^-2.2`, from the offset
    /// `80.5 * 0.16` up, by mpmath's quadrature in 40 digits.
    #[allow(clippy::excessive_precision)]
    const PAST: [f64; 3] = [
        0.039309664736256779015,
        0.0016730223384367595477,
        0.000092828672490158714915,
    ];
    let (floc, h, m) = (5.0, 0.16, 1.0);
    let bin = |y: f64| positive_bin(lomax, floc, h, m, y);
    let got = positive_lattice_info(
        floc,
        m,
        h,
        [1.0, 0.0, 1.0],
        &FALLING,
        |_| unreachable!("the first 81 bins do not hold the law"),
        bin,
        |x| lomax(x - floc, m),
        |d| {
            let density = 1.2 * (1.0 + d).powf(-2.2);
            Some((density.ln(), [d / (1.0 + d), 1.0 / d]))
        },
    )
    .expect("information");
    let mut want = PAST;
    for k in 0..=80 {
        let (ll, g) = bin(floc + f64::from(k) * h).expect("a bin");
        outer(&mut want, ll.exp(), g);
    }
    let d = apart(got, want);
    assert!(d <= 1e-9, "{d:e}: {got:?} {want:?}");
}

/// The floor under a start's spread is a quarter of the lattice's own step.
#[test]
fn the_floor_under_the_start_is_a_quarter_of_the_step() {
    let h = 0.5;
    let m = NormalLattice { h };
    let mut start = Start::default();
    for (y, w) in [(5.0, 100.0), (5.01, 1.0)] {
        start.push(y, w, 1000);
    }
    let got = m.initial_guess(&start, 101.0, 0.1, None).expect("a start");
    assert!((got[1] - f64::ln(0.25 * h)).abs() <= 1e-12, "{got:?}");
}

/// A spread so small that the slope in the location passes the range refuses
/// the bin, though its probability is a half.
#[test]
fn a_bin_whose_slope_passes_the_range_is_refused() {
    let m = NormalLattice { h: 0.5 };
    assert_eq!(m.eval(0.25, &[0.0, -720.0]), None);
}
