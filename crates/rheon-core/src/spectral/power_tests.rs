//! The Lomb-Scargle read of a target's sums: the determinant's and the
//! spread's thresholds, and the scaled read where a product overflows.

use super::*;

fn model(detrend: bool) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend,
        ..super::tests::cfg(vec![0.25], Decay::Halflife(f64::INFINITY))
    })
    .unwrap()
}

/// Sums of weight `a`, whose weights' transform `V` is `(vr, vi)`, values'
/// transform `X` is `(yc, ys)` and `S`, with `U = B = 0`: so `CC = (a + vr)
/// / 2`, `SS = (a − vr) / 2`, `CS = vi / 2`, and `YC`, `YS` are `yc`, `ys`.
fn sums(a: f64, [vr, vi]: [f64; 2], [yc, ys]: [f64; 2], s: f64) -> Sums {
    let mut out = Sums::new(1, true);
    out.a = a;
    out.q = 1.0;
    out.s = s;
    out.v[0] = [vr, vi];
    out.x[0] = [yc, ys];
    out
}

/// The determinant is held to `SPREAD` of `(CC + SS)² / 4`: half of it
/// withheld, twice it read. `CC + SS = A = 1000`, so the bound is
/// `2.5e-5`, and `det` is `SS · (A − SS)`.
#[test]
fn the_determinant_is_held_to_its_share_of_the_square_of_cc_plus_ss() {
    let (m, a) = (model(false), 1000.0);
    for (ss, want) in [(1.25e-8, false), (5e-8, true)] {
        let s = sums(a, [a - 2.0 * ss, 0.0], [0.1, 0.1], 1.0);
        assert_eq!(m.ls_power(&s, 0).is_some(), want, "det {}", ss * a);
    }
}

/// A determinant, and a spread, of exactly their bounds are withheld: the
/// bounds are not passed by being met.
#[test]
fn a_determinant_or_a_spread_of_exactly_its_bound_is_withheld() {
    // `CC = SS = a/2`, `CS = c`: `det = a²/4 − c²` is `SPREAD` times
    // `(CC + SS)² / 4 = a²/4` to the bit.
    let (a, c) = (1.703_118_634_463_456_6, 0.851_559_317_189_150_3);
    let (half, scale) = (0.5 * a, 0.25 * a * a);
    assert_eq!(half * half - c * c, Spectral::SPREAD * scale);
    let s = sums(a, [0.0, 2.0 * c], [0.1, 0.1], 1.0);
    assert_eq!(model(false).ls_power(&s, 0), None);
    // `YY = S − B²/A` of exactly `SPREAD · S`.
    let (s0, b) = (0.156_421_542_385_487_56, 0.395_501_633_839_666_2);
    assert_eq!(s0 - b * b, Spectral::SPREAD * s0);
    let mut s = sums(1.0, [0.0, 0.0], [0.1, 0.1], s0);
    s.b = b;
    assert_eq!(model(true).ls_power(&s, 0), None);
}

/// `ls_power_scaled` is the fit's explained sum of squares over the total,
/// `y' G⁻¹ y / yy`, `G = [[cc, cs], [cs, ss]]`: here `det = 5`, `y' G⁻¹ y =
/// (2 − 4 + 12) / 5 = 2`, over `yy = 10`.
#[test]
fn the_scaled_power_is_the_fits_share_of_the_variance() {
    let p = Spectral::ls_power_scaled(3.0, 2.0, 1.0, 1.0, 2.0, 10.0, 4.0).unwrap();
    assert!((p - 0.2).abs() < 1e-15, "{p}");
    // `yc` whose square overflows: `(1e200)² · 2 / yy` at `yy = 1e300`.
    let p = Spectral::ls_power_scaled(3.0, 2.0, 1.0, 1e200, 2e200, 1e300, 4.0).unwrap();
    assert!((p - 2e100).abs() < 1e-12 * 2e100, "{p}");
}

/// The read takes the scaled form where `yc²` overflows: `ss yc² / det` of
/// `cc = 3`, `ss = 1`, `cs = 1` (`det = 2`), `yc = 1e200`, over `yy =
/// 1e300`.
#[test]
fn a_power_whose_products_overflow_is_read_scaled() {
    let s = sums(4.0, [2.0, 2.0], [1e200, 0.0], 1e300);
    let p = model(false).ls_power(&s, 0).unwrap();
    assert!((p - 5e99).abs() < 1e-12 * 5e99, "{p}");
}

/// No weight that is a positive finite number, or a total that is not
/// finite, is no power.
#[test]
fn the_scaled_power_wants_a_weight_and_a_finite_total() {
    let at = |a: f64, yy: f64| Spectral::ls_power_scaled(3.0, 2.0, 1.0, 1.0, 2.0, yy, a);
    assert_eq!(at(-1.0, 10.0), None);
    assert_eq!(at(4.0, f64::INFINITY), None);
}
