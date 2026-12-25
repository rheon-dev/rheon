//! The projection onto garch's set ends at the nearest point. The check is
//! the variational inequality: `y` is the nearest exactly when `M (y − x) ·
//! (z − y) >= 0` for every `z` in the set, and as the left side is linear in
//! `z` it is enough to hold it at the set's corners and along its one ray.
//! It shares nothing with the sweeps or the solve.

use super::*;

const FLOOR: f64 = 1e-6;
const TOP: f64 = 1.0 - 1e-4;

/// `ω >= 10⁻⁶`, `α >= 0`, `β >= 0`, `α + β <= 1 − 10⁻⁴`.
fn set() -> HalfSpaces {
    HalfSpaces {
        a: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0],
        b: vec![FLOOR, 0.0, 0.0, -TOP],
        n: 3,
    }
}

fn objective(y: &[f64], x: &[f64], m: &[f64]) -> f64 {
    let d: Vec<f64> = y.iter().zip(x).map(|(a, b)| a - b).collect();
    (0..9).map(|e| d[e / 3] * m[e] * d[e % 3]).sum()
}

/// Whether `y` is in the set, each bound to `10⁻⁹` in its own units.
fn inside(y: &[f64]) -> bool {
    let slack = [y[0] - FLOOR, y[1], y[2], TOP - y[1] - y[2]];
    slack.iter().all(|s| *s >= -1e-9)
}

/// How far `y` can be from the nearest point, squared and in the metric: the
/// most the inequality is broken by (`‖y − y*‖² <= −min_z g·(z − y)`), and
/// infinite where the ray `ω → ∞` breaks it.
fn gap(y: &[f64], x: &[f64], m: &[f64]) -> f64 {
    let g: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| m[i * 3 + j] * (y[j] - x[j])).sum())
        .collect();
    let size: f64 = (0..3).map(|j| m[j].abs() * (y[j] - x[j]).abs()).sum();
    if g[0] < -1e-9 * size {
        return f64::INFINITY;
    }
    [[FLOOR, 0.0, 0.0], [FLOOR, TOP, 0.0], [FLOOR, 0.0, TOP]]
        .iter()
        .map(|z| -(0..3).map(|i| g[i] * (z[i] - y[i])).sum::<f64>())
        .fold(0.0, f64::max)
}

/// A point and a metric whose sweeps rest short of the nearest point.
const RESTS: ([f64; 3], [f64; 9]) = (
    [
        -4.762_720_591_601_384,
        22.776_129_888_886_985,
        -8.658_073_429_707_136,
    ],
    [
        0.110_201_258_076_223_02,
        0.053_424_055_338_989_79,
        8.361_043_295_842_492,
        0.053_424_055_338_989_79,
        0.028_320_419_445_100_24,
        3.599_487_635_202_197_4,
        8.361_043_295_842_492,
        3.599_487_635_202_197_4,
        1_635.916_385_720_848_7,
    ],
);

/// The sweeps rested for one sweep while their increments still moved, and
/// the point they had was taken: `β = 0.99944` at an objective of 121,982
/// where the nearest point has `β = 0` at 121,907.
#[test]
fn a_rest_of_the_sweeps_is_not_taken_for_their_end() {
    let (x, m) = RESTS;
    let y = set().project_metric(&x, &m).unwrap();
    let want = [FLOOR, 0.0, 0.0];
    assert!((objective(&want, &x, &m) - 121_907.48).abs() < 0.01);
    for (a, b) in y.iter().zip(&want) {
        assert!((a - b).abs() < 1e-9, "{y:?}");
    }
}

/// Which points are solved exactly after their sweeps: the one whose sweeps
/// rest short, and none whose sweeps end on a face or a corner of the set.
#[test]
fn only_sweeps_that_rest_short_are_solved_again() {
    let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let skew = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
    let again = |f: &dyn Fn() -> Vec<f64>| {
        PROJECTED.with(|c| c.set((0, 0)));
        let y = f();
        assert!(inside(&y), "{y:?}");
        PROJECTED.with(std::cell::Cell::get)
    };
    for x in [
        [1.0, 0.5, 0.6],
        [1.0, -0.3, 0.6],
        [-1.0, -1.0, 0.4],
        [1e8, 0.2, 0.95],
        [0.5, 3.0, -2.0],
    ] {
        assert_eq!(again(&|| set().project(&x)), (1, 0), "{x:?}");
        for m in [&eye, &skew] {
            let y = || set().project_metric(&x, m).unwrap();
            assert_eq!(again(&y), (1, 0), "{x:?}");
        }
    }
    let y = || set().project(&[1.0, 0.5, 0.4]);
    assert_eq!(again(&y), (0, 0), "inside");
    let y = || set().project_metric(&RESTS.0, &RESTS.1).unwrap();
    assert_eq!(again(&y), (1, 1));
}

/// Far points under ill-conditioned metrics, and near ones: every projection
/// is in the set and is the nearest point, in the metric and in the plain
/// one.
#[test]
fn every_projection_is_the_nearest_point() {
    let set = set();
    let mut s = 17u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut off = Vec::new();
    let mut n = 0;
    for i in 0..20_000 {
        let far = if i % 2 == 0 { 30.0 } else { 1.0 };
        let x: Vec<f64> = (0..3).map(|_| far * (2.0 * u() - 1.0)).collect();
        // `M = B Bᵀ` with rows of sizes from e^-4 to e^4.
        let b: Vec<f64> = (0..9)
            .map(|_| (8.0 * u() - 4.0).exp() * (2.0 * u() - 1.0))
            .collect();
        let m: Vec<f64> = (0..9)
            .map(|e| (0..3).map(|k| b[e / 3 * 3 + k] * b[e % 3 * 3 + k]).sum())
            .collect();
        if set.holds(&x, 0.0) || !pivots_clear(&m, 3, 1e-10) {
            continue;
        }
        n += 1;
        for (name, y, m) in [
            ("metric", set.project_metric(&x, &m).unwrap(), &m[..]),
            ("plain", set.project(&x), &eye[..]),
        ] {
            let all = objective(&y, &x, m);
            if !inside(&y) || gap(&y, &x, m) > 1e-8 * all + 1e-15 * (m[0] + m[4] + m[8]) {
                off.push(format!(
                    "{name} x {x:?} m {m:?} y {y:?} gap {:e} of {all:e}",
                    gap(&y, &x, m)
                ));
            }
        }
    }
    println!(
        "OFF {} of {n}, solved again {:?}",
        off.len(),
        PROJECTED.with(std::cell::Cell::get)
    );
    assert!(n > 10_000, "{n}");
    assert!(off.is_empty(), "{} of {n}: {}", off.len(), off[0]);
}

/// How often a stream's sweeps end short of the nearest point, over streams
/// of each process: ordinary ones (persistence 0.98, normal and Student-t
/// shocks), and ones whose parameters lie on the set's faces, where the
/// projections are.
#[test]
#[ignore = "extended: 60 streams of 6,000 rows"]
fn few_projections_of_a_stream_are_solved_twice() {
    use crate::garch::{Garch, GarchCfg, GarchDist, GarchVol};
    use crate::model::OnlineModel;
    for (name, truth, vol, dist) in [
        (
            "ordinary",
            [0.05, 0.08, 0.9],
            GarchVol::Garch,
            GarchDist::Normal,
        ),
        ("ordinary", [0.05, 0.08, 0.9], GarchVol::Garch, GarchDist::T),
        (
            "ordinary",
            [0.05, 0.08, 0.9],
            GarchVol::Gjr,
            GarchDist::Normal,
        ),
        (
            "no effect",
            [1.0, 0.0, 0.0],
            GarchVol::Garch,
            GarchDist::Normal,
        ),
        (
            "beta 0",
            [1.0, 0.4, 0.0],
            GarchVol::Garch,
            GarchDist::Normal,
        ),
        ("beta 0", [1.0, 0.4, 0.0], GarchVol::Gjr, GarchDist::T),
        (
            "near 1",
            [0.001, 0.1, 0.8999],
            GarchVol::Garch,
            GarchDist::Normal,
        ),
        ("near 1", [0.001, 0.1, 0.8999], GarchVol::Gjr, GarchDist::T),
        (
            "ordinary",
            [0.05, 0.08, 0.9],
            GarchVol::Figarch,
            GarchDist::Normal,
        ),
        (
            "no effect",
            [1.0, 0.0, 0.0],
            GarchVol::Figarch,
            GarchDist::Normal,
        ),
    ] {
        PROJECTED.with(|c| c.set((0, 0)));
        for seed in 0..6u64 {
            let mut s = 1000 + seed;
            let mut u = || {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let mut m = Garch::new(GarchCfg {
                n_inputs: 0,
                n_targets: 1,
                vol,
                dist,
                truncation: (vol == GarchVol::Figarch).then_some(100),
                variance_targeting: false,
                warm_rows: 500,
                warm_span: None,
                horizons: Vec::new(),
                max_forecast_work: None,
                min_weight: 0.0,
                max_state_bytes: None,
                adaptive_start: false,
                decay: crate::Decay::Halflife(f64::INFINITY),
            })
            .unwrap();
            let (mut v, mut e) = (1.0, 0.0);
            for i in 0..6_000 {
                v = truth[0] + truth[1] * e * e + truth[2] * v;
                e = f64::sqrt(v) * (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                m.step(&[], &[Some(e)], f64::from(u8::from(i > 0)), 1.0);
            }
        }
        let (all, off) = PROJECTED.with(std::cell::Cell::get);
        println!("SWEEPS {name} {vol:?} {dist:?}: {off} of {all}");
        assert!(
            20 * off <= all.max(20),
            "{name} {vol:?} {dist:?}: {off} of {all}"
        );
    }
}
