//! The two pieces' masses and the shortfall right of the kink.

use super::*;

/// `(P(Z ≤ z), P(Z > z))` adds to one on both pieces.
#[test]
fn the_pair_of_either_piece_adds_to_one() {
    for (eta, lam) in [(0.2, 0.3), (0.0, -0.7), (0.4, 0.9)] {
        let sh = Shape::new(eta, lam);
        for z in [-6.0, -1.0, -sh.a / sh.b - 0.1, -sh.a / sh.b + 0.1, 2.0, 8.0] {
            let (f, s) = sh.cdf_sf(z);
            assert!((f + s - 1.0).abs() < 1e-14, "{eta} {lam} {z}: {f} {s}");
            assert!(f > 0.0 && s > 0.0, "{eta} {lam} {z}");
        }
    }
}

/// The shortfall is the mean of the quantile below its level, at levels
/// right of the kink (`α` above `(1 − λ)/2`).
#[test]
fn a_shortfall_right_of_the_kink_is_the_mean_of_the_quantile_below() {
    for (eta, lam, alpha) in [(0.1, 0.3, 0.8), (0.2, -0.4, 0.9), (0.0, 0.5, 0.6)] {
        let sh = Shape::new(eta, lam);
        assert!(alpha > 0.5 * (1.0 - lam));
        // `p = α I_t(4, 4)` takes out the quantile's infinity at 0.
        let n = 4_000;
        let h = 1.0 / f64::from(n);
        let mut sum = 0.0;
        for i in 1..n {
            let t = f64::from(i) * h;
            let s = t * t * t * t * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)));
            let ds = 140.0 * (t * (1.0 - t)).powi(3);
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            sum += sh.ppf(alpha * s) * ds * weight;
        }
        let want = sum * h / 3.0;
        let got = sh.lower_es(alpha);
        assert!(
            (got - want).abs() < 1e-6 * want.abs().max(1.0),
            "{eta} {lam} {alpha}: {got} {want}"
        );
    }
}

/// The kink `x = 0` belongs to the right piece: the observed information
/// there is its limit from the right, where the limit from the left differs.
/// Which side the point belongs to is a convention, `−∂² log f` having two
/// values there; this holds the one the code takes, for the information of a
/// row exactly at the location moves if it changes.
#[test]
fn the_kink_belongs_to_the_right_piece() {
    let sh = Shape::new(0.1, 0.2);
    let d = sh.derivs();
    let z = -sh.a / sh.b;
    assert_eq!(sh.b * z + sh.a, 0.0, "the kink itself");
    let info = |z: f64| sh.row(z, &d).1;
    let (at, right, left) = (info(z), info(z + 1e-9), info(z - 1e-9));
    for i in 0..10 {
        assert!(
            (at[i] - right[i]).abs() < 1e-6,
            "{i}: {} {}",
            at[i],
            right[i]
        );
    }
    assert!((at[0] - left[0]).abs() > 1.0, "{} {}", at[0], left[0]);
}
