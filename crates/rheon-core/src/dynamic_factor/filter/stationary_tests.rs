//! The stationary covariance of one factor's AR(2) against its closed form,
//! `γ0 = (1 − a2) / ((1 + a2) ((1 − a2)² − a1²))` for unit innovations, a lag
//! of 0 among the coefficients included.

use super::*;

#[test]
fn an_ar_2_has_the_variance_of_its_closed_form() {
    let s = Shape::new(2, 1, 2, true);
    for (a1, a2) in [
        (0.0, 0.5),
        (0.0, -0.9),
        (1e-12, 0.5),
        (0.5, 0.0),
        (0.3, 0.4),
        (1.2, -0.5),
        (0.0, 0.0),
    ] {
        let g0: f64 = (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) * (1.0 - a2) - a1 * a1));
        let g1 = a1 * g0 / (1.0 - a2);
        let g2 = a1 * g1 + a2 * g0;
        // The covariance of `[f_t, f_{t−1}, f_{t−2}]`.
        let want = [g0, g1, g2, g1, g0, g1, g2, g1, g0];
        let got = stationary(&s, &[a1, a2]).expect("stationary");
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-12 * g0,
                "a1 {a1} a2 {a2} entry {i}: {got} {want}"
            );
        }
    }
}

/// High-SNR direct block covariance update (`r = 1, p = 1, m = 2`): when
/// `s2 = 1e-16` is tiny beside `P⁻_ff`, setting `P_ff = S⁻¹` and
/// `P_{lag,f} = G_lag S⁻¹` directly preserves full precision and PSD where
/// `P⁻ − G (P⁻_ff − S⁻¹) Gᵀ` cancels every digit of `S⁻¹` to `0.0`.
#[test]
fn high_snr_update_preserves_precision_and_psd_one_factor() {
    let shape = Shape::new(2, 1, 1, false);
    let prm = Params {
        mu: vec![0.0, 0.0],
        lam: vec![1.0, 0.8],
        s2: vec![1e-16, 1e-16],
        tr: vec![0.5],
    };
    let mut w = Work {
        a_pred: vec![0.1, -0.2],
        p_pred: vec![2.0, 0.9, 0.9, 1.5],
        ..Default::default()
    };
    let mut a = Vec::new();
    let mut p = Vec::new();
    let ll = update(&shape, &prm, &[1.2, 0.7], &mut w, &mut a, &mut p, true);
    assert!(ll.is_some_and(f64::is_finite));

    // Exact 100-digit mpmath reference.
    let want_p = [
        6.097_560_975_609_756e-17,
        2.743_902_439_024_39e-17,
        2.743_902_439_024_39e-17,
        1.095,
    ];
    for (idx, (&got, &want)) in p.iter().zip(&want_p).enumerate() {
        assert!(
            (got - want).abs() <= 1e-13 * want.abs(),
            "r=1 high-SNR P[{idx}]: got {got:e}, want {want:e}"
        );
    }
    // Strictly positive definite (Cholesky succeeds).
    let mut chol_l = Vec::new();
    assert!(lin::chol(&p, shape.m, &mut chol_l));
}

/// High-SNR direct block covariance update with multiple asymmetric factors
/// (`r = 2, p = 1, m = 4`) against 100-digit mpmath exact Joseph update.
#[test]
fn high_snr_update_preserves_precision_and_psd_two_factors() {
    let shape = Shape::new(3, 2, 1, false);
    let prm = Params {
        mu: vec![0.0, 0.0, 0.0],
        lam: vec![1.0, 0.6, -0.5, 1.3, 0.7, 0.9],
        s2: vec![1e-16, 2e-16, 5e-16],
        tr: vec![0.4, 0.1, -0.1, 0.5],
    };
    let mut w = Work {
        a_pred: vec![0.2, -0.1, 0.3, -0.4],
        p_pred: vec![
            2.08, 0.68, 0.56, -0.04, //
            0.68, 2.21, 0.23, 0.51, //
            0.56, 0.23, 2.00, -0.24, //
            -0.04, 0.51, -0.24, 2.24,
        ],
        ..Default::default()
    };
    let mut a = Vec::new();
    let mut p = Vec::new();
    let ll = update(
        &shape,
        &prm,
        &[0.6, -0.9, 1.4],
        &mut w,
        &mut a,
        &mut p,
        true,
    );
    assert!(ll.is_some_and(f64::is_finite));

    // Exact 100-digit mpmath reference.
    let want_p = [
        9.046_749_258_788_648e-17,
        -2.653_801_355_357_899e-17,
        2.303_196_179_934_055e-17,
        -1.650_658_173_387_726e-17,
        -2.653_801_355_357_899e-17,
        8.093_763_235_916_984e-17,
        -5.029_360_326_982_059e-18,
        2.409_285_204_752_669e-17,
        2.303_196_179_934_055e-17,
        -5.029_360_326_982_059e-18,
        1.848_123_065_015_479_9,
        -0.241_578_947_368_421_06,
        -1.650_658_173_387_726e-17,
        2.409_285_204_752_669e-17,
        -0.241_578_947_368_421_06,
        2.101_578_947_368_421,
    ];
    for (idx, (&got, &want)) in p.iter().zip(&want_p).enumerate() {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "r=2 high-SNR P[{idx}]: got {got:e}, want {want:e}"
        );
    }
    let mut chol_l = Vec::new();
    assert!(lin::chol(&p, shape.m, &mut chol_l));
}
