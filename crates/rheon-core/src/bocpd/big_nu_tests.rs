//! The predictive at a large `ν`: its gamma terms and its kernel, each on
//! both sides of [`BIG_NU`], and the density on each path. The values are
//! mpmath's, at 420 digits, rounded once.

use super::tests::cfg;
use super::*;

/// The double below [`BIG_NU`].
const BELOW: f64 = 67_108_863.999_999_99;

/// `(ν, a, ln Γ((ν+a)/2) − ln Γ(ν/2))`.
#[rustfmt::skip]
const GAMMAS: &[(f64, f64, f64)] = &[
        (67108864.0, 1.0, 8.664339753274026),
        (67108864.0, 2.0, 17.328679513998633),
        (67108864.0, 5.0, 43.32169884087593),
        (67108864.0, 30.0, 259.9301958392229),
        (67108864.00000001, 1.0, 8.664339753274026),
        (67108864.00000001, 2.0, 17.328679513998633),
        (67108864.00000001, 5.0, 43.32169884087594),
        (67108864.00000001, 30.0, 259.9301958392229),
        (201326592.0, 1.0, 9.213645900091608),
        (201326592.0, 2.0, 18.427291802666744),
        (201326592.0, 5.0, 46.068229525293305),
        (201326592.0, 30.0, 276.40937808308234),
        (100000000.0, 1.0, 8.86376677919621),
        (100000000.0, 2.0, 17.72753356339242),
        (100000000.0, 5.0, 44.31883394598105),
        (100000000.0, 30.0, 265.9130055508861),
        (10000000000.0, 1.0, 11.166351874665256),
        (10000000000.0, 2.0, 22.33270374938051),
        (10000000000.0, 5.0, 55.83175937382628),
        (10000000000.0, 30.0, 334.9905562617077),
        (1000000000000.0, 1.0, 13.468936967684051),
        (1000000000000.0, 2.0, 26.937873935368604),
        (1000000000000.0, 5.0, 67.34468483842525),
        (1000000000000.0, 30.0, 404.06810903073904),
        (100000000000000.0, 1.0, 15.771522060678345),
        (100000000000000.0, 2.0, 31.543044121356694),
        (100000000000000.0, 5.0, 78.85761030339177),
        (100000000000000.0, 30.0, 473.14566182035253),
        (1e+16, 1.0, 18.074107153672394),
        (1e+16, 2.0, 36.14821430734479),
        (1e+16, 5.0, 90.37053576836196),
        (1e+16, 30.0, 542.2232146101718),
        (1e+20, 1.0, 22.679277339660484),
        (1e+20, 2.0, 45.35855467932097),
        (1e+20, 5.0, 113.39638669830242),
        (1e+20, 30.0, 680.3783201898145),
        (1e+100, 1.0, 114.78268105942232),
        (1e+100, 2.0, 229.56536211884463),
        (1e+100, 5.0, 573.9134052971116),
        (1e+100, 30.0, 3443.4804317826693),
        (1e+300, 1.0, 345.0411903588269),
        (1e+300, 2.0, 690.0823807176538),
        (1e+300, 5.0, 1725.2059517941343),
        (1e+300, 30.0, 10351.235710764806),
];

#[test]
fn the_gamma_terms_keep_their_digits_at_a_large_nu() {
    for &(nu, a, want) in GAMMAS {
        let got = gamma_diff(nu, a);
        let ulp = want.next_up() - want;
        assert!(
            (got - want).abs() <= 2.0 * ulp,
            "nu {nu:e} a {a}: {got} vs {want}"
        );
    }
}

/// Below the switch the terms are the two log gammas' difference and the
/// kernel the plain log, to the bit; at it, the other forms. The two sides
/// differ in the noise of the first, `3e-8` nats here.
#[test]
fn the_forms_change_at_the_switch_and_not_below_it() {
    assert_eq!(BELOW, BIG_NU.next_down());
    let plain = |nu: f64, a: f64| ln_gamma((nu + a) / 2.0) - ln_gamma(nu / 2.0);
    for a in [1.0, 2.0, 5.0, 30.0] {
        for nu in [3.0, 1e4, BELOW] {
            assert_eq!(gamma_diff(nu, a).to_bits(), plain(nu, a).to_bits());
        }
        assert_ne!(gamma_diff(BIG_NU, a).to_bits(), plain(BIG_NU, a).to_bits());
    }
    let q = 1.7;
    let kernel = |nu: f64| (1.0 + q / nu).ln();
    for nu in [3.0, 1e4, BELOW] {
        assert_eq!(ln_kernel(q, nu).to_bits(), kernel(nu).to_bits());
    }
    assert_eq!(ln_kernel(q, BIG_NU), (q / BIG_NU).ln_1p());
    assert_ne!(ln_kernel(q, BIG_NU), kernel(BIG_NU));
    assert!(gamma_diff(f64::NAN, 1.0).is_nan() && ln_kernel(q, f64::NAN).is_nan());
}

/// The product grown without its 1 is the sum of the logs, block by block,
/// and past `1e280` each log is taken alone.
#[test]
fn a_block_of_kernels_is_the_sum_of_their_logs() {
    let alone = |t: &[f64]| t.iter().map(|t| t.ln_1p()).sum::<f64>();
    let small: Vec<f64> = (1..=19).map(|i| f64::from(i) * 1e-17).collect();
    let sum: f64 = small.iter().sum();
    let got = ln_sum_prod_1p(&small);
    assert!((got - sum).abs() <= 1e-15 * sum, "{got:e} vs {sum:e}");
    for size in [0.5, 1e3, 1e34, 1e36, 1e200] {
        let t: Vec<f64> = (1..=11).map(|i| f64::from(i) * size).collect();
        let (got, want) = (ln_sum_prod_1p(&t), alone(&t));
        assert!(
            (got - want).abs() <= 1e-14 * want,
            "{size:e}: {got} vs {want}"
        );
    }
    assert!(ln_sum_prod_1p(&[0.1, f64::NAN]).is_nan());
    assert_eq!(ln_sum_prod_1p(&[]), 0.0);
}

const X: [f64; 10] = [0.7, -1.3, 2.1, 0.4, -0.9, 1.6, -2.2, 0.1, 1.1, -0.6];

/// The log predictive of [`X`]'s first `d` under an empty run whose prior
/// has a mean of 0 for one row, `ν` degrees of freedom and `Ψ₀ = ν I`.
fn density(emission: BocpdEmission, d: usize, nu: f64) -> f64 {
    let m = Bocpd::new(BocpdCfg {
        emission,
        prior_kappa: 1.0,
        prior_nu: Some(nu),
        ..cfg(d)
    })
    .unwrap();
    let run = Run::new_for(d, emission, false);
    let mut psi0 = vec![0.0; d * d];
    (0..d).for_each(|i| psi0[i * d + i] = nu);
    let (lp, _) = m
        .log_predictive(
            &run,
            &X[..d],
            &vec![0.0; d],
            &psi0,
            None,
            &mut RunWork::default(),
        )
        .unwrap();
    lp
}

/// One feature, up to 8, and more: `(d, ν, value)`.
#[rustfmt::skip]
const DIAG: &[(usize, f64, f64)] = &[
        (1, 100000000.0, -1.3880121270595829),
        (1, 1000000000000.0, -1.388012123485003),
        (1, 1e+16, -1.3880121234846454),
        (1, 1e+100, -1.3880121234846454),
        (3, 100000000.0, -5.444036380338749),
        (3, 1000000000000.0, -5.444036370454925),
        (3, 1e+16, -5.4440363704539365),
        (3, 1e+100, -5.4440363704539365),
        (10, 100000000.0, -16.79012126694708),
        (10, 1000000000000.0, -16.790121234849664),
        (10, 1e+16, -16.790121234846456),
        (10, 1e+100, -16.790121234846456),
];

/// The full covariance at 2 features: `(ν, value)`.
#[rustfmt::skip]
const FULL: &[(f64, f64)] = &[
        (100000000.0, -3.076024259449041),
        (1000000000000.0, -3.076024246970539),
        (1e+16, -3.076024246969291),
        (1e+100, -3.0760242469692907),
];

#[test]
fn the_density_is_the_students_at_a_large_nu_on_every_path() {
    for &(d, nu, want) in DIAG {
        let got = density(BocpdEmission::Diag, d, nu);
        assert!(
            (got - want).abs() <= 1e-12,
            "diag {d} {nu:e}: {got} vs {want}"
        );
    }
    for &(nu, want) in FULL {
        let got = density(BocpdEmission::Gaussian, 2, nu);
        assert!((got - want).abs() <= 1e-12, "full {nu:e}: {got} vs {want}");
    }
}
