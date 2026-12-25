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

/// The scaled read holds the determinant to the same share as the plain
/// one: at `A = 1`, `CC + SS = 1000`, half the bound is withheld and twice
/// it read.
#[test]
fn the_scaled_power_holds_the_determinant_to_its_share() {
    for (ss, want) in [(1.25e-8, false), (5e-8, true)] {
        let got = Spectral::ls_power_scaled(1000.0 - ss, ss, 0.0, 0.1, 0.1, 1.0, 1.0);
        assert_eq!(got.is_some(), want, "det {}", ss * 1000.0);
    }
    // `CC = SS = 500`, `CS` just under it: the square is of their sum, not of
    // their difference, so a determinant of half the bound is withheld.
    let cs = (250_000.0_f64 - 1.25e-5).sqrt();
    let det = 250_000.0 - cs * cs;
    assert!(det > 0.0 && det < 2.5e-5, "{det}");
    let got = Spectral::ls_power_scaled(500.0, 500.0, cs, 0.1, 0.1, 1.0, 1.0);
    assert_eq!(got, None);
}

/// The plain read wants a weight and a squared weight above 0: without
/// either there is no power, under either scaling.
#[test]
fn the_dft_read_wants_a_weight_and_a_squared_weight() {
    for scaling in [SpectralScaling::Density, SpectralScaling::Spectrum] {
        let m = Spectral::new(SpectralCfg {
            scaling,
            detrend: false,
            ..super::tests::cfg(vec![0.25], Decay::Halflife(f64::INFINITY))
        })
        .unwrap();
        let read = |a: f64, q: f64| {
            let mut s = Sums::new(1, false);
            (s.a, s.q) = (a, q);
            s.x[0] = [1.0, 1.0];
            let mut out = [0.0];
            m.power_into(&s, &mut out);
            out[0]
        };
        assert!(read(1.0, 1.0).is_finite(), "{scaling:?}");
        assert!(read(1.0, 0.0).is_nan(), "{scaling:?}: no squared weight");
        assert!(read(0.0, 1.0).is_nan(), "{scaling:?}: no weight");
    }
}

/// Sums of weight `a`, squared weight `q`, weighted sum `b`, whose every
/// frequency has `X = x` and `U = u`, read by a DFT of spacing 4 (Nyquist
/// 0.125) with the frequencies 0, 0.1 and 0.125.
fn dft_read(
    scaling: SpectralScaling,
    detrend: bool,
    [a, b, q]: [f64; 3],
    x: [f64; 2],
    u: [f64; 2],
) -> [f64; 3] {
    let m = Spectral::new(SpectralCfg {
        scaling,
        detrend,
        spacing: 4.0,
        ..super::tests::cfg(vec![0.0, 0.1, 0.125], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    let mut s = Sums::new(3, false);
    (s.a, s.b, s.q) = (a, b, q);
    s.x.fill(x);
    s.u.fill(u);
    let mut out = [0.0; 3];
    m.power_into(&s, &mut out);
    out
}

/// Where `|X − m U|²` overflows a double and the power does not, it is read
/// as the definition all the same: `c |X − m U|² · spacing / Q` as a
/// density and `c |X − m U|² / A²` as a spectrum, `c` 1 at 0 and at the
/// Nyquist frequency and 2 between. Here `m = B/A = 3e159` and `U = (2, 3)`,
/// so `X − m U` is `(4e159, 2e159)` or `(2e159, 4e159)` and `|X − m U|² =
/// 20e318`, the larger part either one.
#[test]
fn a_power_past_the_square_of_a_double_is_the_definition() {
    let u = [2.0, 3.0];
    for x in [[1e160, 1.1e160], [8e159, 1.3e160]] {
        for (scaling, want) in [
            // `20e318 · 4 / 1e100`.
            (SpectralScaling::Density, 80.0e218),
            // `20e318 / (1e10)²`.
            (SpectralScaling::Spectrum, 20.0e298),
        ] {
            let got = dft_read(scaling, true, [1e10, 3e169, 1e100], x, u);
            for (k, c) in [1.0, 2.0, 1.0].into_iter().enumerate() {
                let rel = got[k] / (c * want) - 1.0;
                assert!(rel.abs() < 1e-12, "{scaling:?} {x:?} bin {k}: {}", got[k]);
            }
        }
    }
}

/// A spectrum whose `A²` overflows still divides by it: `|X|² / A²` of
/// `|X| = 1e152` over `A = 1e160` is `1e-16`.
#[test]
fn a_spectrum_of_a_weight_whose_square_overflows_is_the_definition() {
    let got = dft_read(
        SpectralScaling::Spectrum,
        false,
        [1e160, 0.0, 1.0],
        [1e152, 0.0],
        [0.0, 0.0],
    );
    for (k, c) in [1.0, 2.0, 1.0].into_iter().enumerate() {
        assert!(
            (got[k] / (c * 1e-16) - 1.0).abs() < 1e-12,
            "bin {k}: {}",
            got[k]
        );
    }
}

/// Past `Q = 1e150` the read takes the careful path, and it is the same
/// definition: `m = B/A = 3`, so `X − m U = (4, 3)` and `|X − m U|² = 25`,
/// over `Q = 1e200` as a density (spacing 4) and over `A² = 4` as a
/// spectrum.
#[test]
fn a_read_past_a_squared_weight_of_1e150_is_the_definition() {
    let (x, u) = ([10.0, 6.0], [2.0, 1.0]);
    for (scaling, want) in [
        (SpectralScaling::Density, 100.0e-200),
        (SpectralScaling::Spectrum, 6.25),
    ] {
        let got = dft_read(scaling, true, [2.0, 6.0, 1e200], x, u);
        for (k, c) in [1.0, 2.0, 1.0].into_iter().enumerate() {
            let rel = got[k] / (c * want) - 1.0;
            assert!(rel.abs() < 1e-12, "{scaling:?} bin {k}: {}", got[k]);
        }
    }
}

/// Under a window every target's power is read: with a window longer than the
/// stream, a row's prediction is the definition over the rows before it.
#[test]
fn a_windowed_model_reads_every_targets_power() {
    let freqs = [0.1, 0.2, 0.3];
    let mut m = Spectral::new(SpectralCfg {
        n_targets: 2,
        window: Some(1000.0),
        ..super::tests::cfg(freqs.to_vec(), Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    let mut seed = 11u64;
    let (mut xs, mut tau) = ([Vec::new(), Vec::new()], Vec::new());
    for i in 0..40 {
        let y = [
            super::tests::normal(&mut seed),
            super::tests::normal(&mut seed),
        ];
        let got = m
            .step(&[], &y.map(Some), if i == 0 { 0.0 } else { 1.0 }, 1.0)
            .pred;
        if i >= 3 {
            assert_eq!(got.len(), 6);
            let ones = vec![1.0; i];
            for (j, x) in xs.iter().enumerate() {
                for (k, f) in freqs.iter().enumerate() {
                    let want = super::tests::longhand(
                        *f,
                        x,
                        &tau,
                        &ones,
                        f64::INFINITY,
                        1.0,
                        SpectralScaling::Density,
                        super::tests::platform,
                    );
                    let g = got[j * 3 + k];
                    assert!(
                        (g - want).abs() <= 1e-9 * want,
                        "row {i} {j} {f}: {g} {want}"
                    );
                }
            }
        }
        xs[0].push(y[0]);
        xs[1].push(y[1]);
        tau.push(f64::from(i as u32));
    }
}
