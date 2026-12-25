//! Each norm's weight against the table in `norms`' module docs, its default
//! tuning against the efficiency the docs give for it, and the weights of a
//! row with no usable scale.

use super::HuberNorm;

const ALL: [HuberNorm; 5] = [
    HuberNorm::Huber,
    HuberNorm::Tukey,
    HuberNorm::Andrews,
    HuberNorm::Hampel,
    HuberNorm::Ramsay,
];

/// The asymptotic efficiency of the M-estimator with weight `w` on Gaussian
/// errors, `E[ψ']²/E[ψ²]` with `ψ(u) = w(|u|) u`, `E[ψ']` read as `E[uψ]`
/// (Stein's identity, so no derivative is taken), by the midpoint rule over
/// `[0, 12]` against the half-normal density.
fn efficiency(n: HuberNorm, delta: f64) -> f64 {
    let (panels, du) = (120_000, 1e-4);
    let (mut slope, mut square) = (0.0, 0.0);
    for k in 0..panels {
        let u = (f64::from(k) + 0.5) * du;
        let density = (-0.5 * u * u).exp() * (2.0 / std::f64::consts::PI).sqrt() * du;
        let psi = n.weight(u, delta) * u;
        slope += u * psi * density;
        square += psi * psi * density;
    }
    slope * slope / square
}

/// The defaults are `statsmodels.robust.norms`' (`HuberT`, `TukeyBiweight`,
/// `AndrewWave`, `Hampel` and `RamsayE`), and each reaches the Gaussian
/// efficiency the docs give: 0.950 for the first three, 0.990 for Hampel's,
/// 0.964 for Ramsay's.
#[test]
fn each_default_tuning_reaches_its_documented_efficiency() {
    let documented = [
        (1.345, 0.950),
        (4.685, 0.950),
        (1.339, 0.950),
        (2.0, 0.990),
        (0.3, 0.964),
    ];
    for (n, (delta, want)) in ALL.into_iter().zip(documented) {
        assert_eq!(n.default_delta(), delta, "{n:?}");
        let got = efficiency(n, n.default_delta());
        assert!((got - want).abs() < 5e-4, "{n:?}: {got} against {want}");
    }
}

/// The pieces of each weight at a tuning of 2 (`u/δ` exact), inside, at and
/// past each breakpoint.
#[test]
fn each_norms_weight_is_its_pieces() {
    use HuberNorm::{Andrews, Hampel, Huber, Ramsay, Tukey};
    let pi = std::f64::consts::PI;
    let cases = [
        // `1` up to `δ`, `δ/u` past it.
        (Huber, 1.0, 1.0),
        (Huber, 2.0, 1.0),
        (Huber, 4.0, 0.5),
        (Huber, 16.0, 0.125),
        // `(1 - (u/δ)²)²` under `δ`, 0 from it.
        (Tukey, 1.0, 0.5625),
        (Tukey, 1.5, 0.191_406_25),
        (Tukey, 2.0, 0.0),
        (Tukey, 6.0, 0.0),
        // `sin z / z` for `z = u/δ` up to `π`, 0 past it.
        (Andrews, 2.0, 1.0f64.sin()),
        (Andrews, pi, 2.0 / pi),
        (Andrews, 2.0 * pi + 1.0, 0.0),
        // `(a, b, c) = (2, 4, 8)`: `1`, `a/u`, `a (c-u) / (u (c-b))`, 0.
        (Hampel, 2.0, 1.0),
        (Hampel, 3.0, 2.0 / 3.0),
        (Hampel, 4.0, 0.5),
        (Hampel, 5.0, 0.3),
        (Hampel, 7.0, 1.0 / 14.0),
        (Hampel, 8.0, 0.0),
        (Hampel, 9.0, 0.0),
        // `exp(-δu)`.
        (Ramsay, 0.5, (-1.0f64).exp()),
        (Ramsay, 2.0, (-4.0f64).exp()),
    ];
    for (n, u, want) in cases {
        let got = n.weight(u, 2.0);
        assert!(
            (got - want).abs() <= 1e-15,
            "{n:?} at {u}: {got} against {want}"
        );
    }
    // `(a, b, c)` are `(δ, 2δ, 4δ)`: at `δ = 3`, `5.5` is in `(a, b]` and `7`
    // in `(b, c)`.
    for (u, want) in [(5.5, 3.0 / 5.5), (7.0, 3.0 * 5.0 / (7.0 * 6.0))] {
        let got = Hampel.weight(u, 3.0);
        assert!((got - want).abs() <= 1e-15, "at {u}: {got} against {want}");
    }
    // Past `4δ` the weight is 0 at any tuning, one too small for the third
    // piece's products among them.
    assert_eq!(Hampel.weight(4.0 * 1e-200, 1e-200), 0.0);
    // Tukey's piece is `u < δ`, so at a tuning of 0 no residual is inside it.
    assert_eq!(Tukey.weight(0.0, 0.0), 0.0);
}

/// A residual that is not finite: a norm that redescends weighs an infinite
/// one 0, as its limit, and takes `delta = inf` as least squares, weight 1
/// (Ramsay's `exp(-inf)` is 0 all the same); Huber under `delta = inf` is
/// least squares at any residual. A residual that is not a number has no
/// weight, and an infinite one is never fully weighted by a finite cut.
#[test]
fn a_residual_that_is_not_finite_is_weighted_by_the_limit() {
    use HuberNorm::{Andrews, Hampel, Huber, Ramsay, Tukey};
    let inf = f64::INFINITY;
    for n in [Tukey, Andrews, Hampel] {
        assert_eq!(n.weight(inf, n.default_delta()), 0.0, "{n:?}");
        assert_eq!(n.weight(inf, inf), 1.0, "{n:?}");
        assert!(n.weight(f64::NAN, n.default_delta()).is_nan(), "{n:?}");
        assert!(n.weight(f64::NAN, inf).is_nan(), "{n:?}");
    }
    assert_eq!(Ramsay.weight(inf, 0.3), 0.0);
    assert_eq!(Ramsay.weight(inf, inf), 0.0);
    assert!(Ramsay.weight(f64::NAN, 0.3).is_nan());
    assert_eq!(Huber.weight(inf, inf), 1.0);
    assert_eq!(Huber.weight(f64::NAN, inf), 1.0);
    let at_inf = Huber.weight(inf, 1.345);
    assert!(at_inf.is_nan() || at_inf == 0.0, "{at_inf}");
    assert!(Huber.weight(f64::NAN, 1.345).is_nan());
}

/// The weights of raw residuals are each norm's at `u = |r|/s`; with no
/// usable scale, none, zero, negative, infinite or not a number, every row
/// keeps its whole weight.
#[test]
fn weights_are_read_at_the_residual_over_the_scale() {
    let absr = [0.0, 0.5, 3.0, 9.0, 40.0];
    for n in ALL {
        let delta = n.default_delta();
        let mut out = [7.0; 5];
        n.fill_weights(&absr, Some(2.0), delta, &mut out);
        for (&got, &r) in out.iter().zip(&absr) {
            let want = n.weight(r / 2.0, delta);
            assert!((got - want).abs() <= 1e-15, "{n:?} at {r}: {got} {want}");
        }
        assert!(out.iter().any(|&w| w < 0.99), "{n:?}: {out:?}");
        for scale in [
            None,
            Some(0.0),
            Some(-2.0),
            Some(f64::INFINITY),
            Some(f64::NAN),
        ] {
            let mut out = [7.0; 5];
            n.fill_weights(&absr, scale, delta, &mut out);
            assert_eq!(out, [1.0; 5], "{n:?} at scale {scale:?}");
        }
    }
}
