//! The radial kernels against scipy's table of names, forms and least
//! degrees, and the RBF settings' checks and monomials.

use super::*;

/// `(name, φ(r), least degree)` of `scipy.interpolate.RBFInterpolator`.
fn table(k: RbfKernel, r: f64) -> (&'static str, f64, i64) {
    match k {
        RbfKernel::Linear => ("linear", -r, 0),
        RbfKernel::ThinPlateSpline => (
            "thin_plate_spline",
            if r > 0.0 { r.powi(2) * r.ln() } else { 0.0 },
            1,
        ),
        RbfKernel::Cubic => ("cubic", r.powi(3), 1),
        RbfKernel::Quintic => ("quintic", -r.powi(5), 2),
        RbfKernel::Multiquadric => ("multiquadric", -(r.powi(2) + 1.0).sqrt(), 0),
        RbfKernel::InverseMultiquadric => {
            ("inverse_multiquadric", (r.powi(2) + 1.0).powf(-0.5), -1)
        }
        RbfKernel::InverseQuadratic => ("inverse_quadratic", 1.0 / (r.powi(2) + 1.0), -1),
        RbfKernel::Gaussian => ("gaussian", (-r.powi(2)).exp(), -1),
    }
}

#[test]
fn every_kernel_has_scipys_name_form_and_least_degree() {
    for k in RbfKernel::ALL {
        for r in [0.0, 0.5, 1.0, 1.7, 3.0, 12.5] {
            let (name, phi, degree) = table(k, r);
            assert_eq!(k.name(), name);
            assert_eq!(k.min_degree(), degree, "{name}");
            let got = k.phi(r);
            assert!(
                (got - phi).abs() <= 4.0 * f64::EPSILON * phi.abs(),
                "{name} at {r}: {got} {phi}"
            );
        }
        assert_eq!(RbfKernel::parse(Some(k.name())), Ok(k));
    }
    assert_eq!(RbfKernel::parse(None), Ok(RbfKernel::ThinPlateSpline));
    let e = RbfKernel::parse(Some("sinc")).unwrap_err();
    assert!(
        e.contains("\"gaussian\"") && e.contains("\"linear\""),
        "{e}"
    );
}

fn rbf(kernel: RbfKernel) -> RbfCfg {
    RbfCfg {
        kernel,
        epsilon: (!kernel.scale_invariant()).then_some(1.3),
        ..RbfCfg::default()
    }
}

#[test]
fn epsilon_is_the_one_given_or_one() {
    assert_eq!(rbf(RbfKernel::Cubic).epsilon(), 1.0);
    let c = RbfCfg {
        epsilon: Some(2.5),
        ..rbf(RbfKernel::Gaussian)
    };
    assert_eq!(c.epsilon(), 2.5);
}

/// `C(d + p, p)` monomials of degree at most `d` in `p` variables, none for
/// no polynomial, and the largest `usize` past it.
#[test]
fn the_monomial_count_is_the_binomial_coefficient() {
    let at = |d: i64, p| {
        RbfCfg {
            degree: Some(d),
            ..rbf(RbfKernel::Gaussian)
        }
        .n_monomials(p)
    };
    assert_eq!(at(-1, 3), 0);
    assert_eq!(at(0, 3), 1);
    assert_eq!(at(1, 3), 4);
    assert_eq!(at(2, 3), 10);
    assert_eq!(at(3, 4), 35);
    assert_eq!(at(40, 40), usize::MAX);
    assert_eq!(at(i64::MAX, 3), usize::MAX);
}

#[test]
fn a_kernel_that_changes_with_epsilon_needs_one_above_zero() {
    let with = |epsilon| {
        RbfCfg {
            epsilon,
            ..rbf(RbfKernel::Gaussian)
        }
        .validate(1, 5, 1 << 20)
    };
    assert!(with(Some(1.0)).is_ok());
    assert!(with(None).is_err());
    for e in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(with(Some(e)).is_err(), "{e}");
    }
    let invariant = RbfCfg {
        epsilon: Some(-1.0),
        ..rbf(RbfKernel::Cubic)
    };
    assert!(invariant.validate(1, 5, 1 << 20).is_err());
}

/// The degree is at least what the kernel needs (-1 where it needs none).
#[test]
fn the_degree_must_reach_the_kernels_least() {
    let ok = |kernel, degree| {
        RbfCfg {
            degree: Some(degree),
            ..rbf(kernel)
        }
        .validate(1, 5, 1 << 20)
        .is_ok()
    };
    assert!(ok(RbfKernel::Gaussian, -1));
    assert!(!ok(RbfKernel::Gaussian, -2));
    assert!(ok(RbfKernel::Gaussian, 2));
    assert!(!ok(RbfKernel::Cubic, 0));
    assert!(ok(RbfKernel::Cubic, 1));
    assert!(ok(RbfKernel::Cubic, 2));
    assert!(!ok(RbfKernel::Quintic, 1));
    assert!(ok(RbfKernel::Quintic, 2));
}

#[test]
fn smoothing_is_at_least_zero_and_finite() {
    let with = |smoothing| {
        RbfCfg {
            smoothing,
            ..rbf(RbfKernel::Cubic)
        }
        .validate(1, 5, 1 << 20)
        .is_ok()
    };
    assert!(with(0.0) && with(2.0));
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(!with(bad), "{bad}");
    }
}

/// As many monomials as neighbors identify the polynomial; the system of
/// `k + m` unknowns takes `8 (k + m)²` bytes and may take exactly the cap.
#[test]
fn the_system_needs_a_neighbor_per_monomial_and_fits_the_cap() {
    let c = rbf(RbfKernel::Cubic);
    // Two features at degree 1: three monomials.
    assert!(c.validate(2, 3, 1 << 20).is_ok());
    assert!(c.validate(2, 2, 1 << 20).is_err());
    let bytes = 8 * 8 * 8;
    assert!(c.validate(2, 5, bytes).is_ok());
    assert!(c.validate(2, 5, bytes - 1).is_err());
    assert!(c.validate(2, 5, bytes + 1).is_ok());
}

#[test]
fn no_polynomial_has_no_monomials() {
    let c = RbfCfg {
        degree: Some(-1),
        ..rbf(RbfKernel::Gaussian)
    };
    let mut out = vec![7];
    c.powers(2, &mut out);
    assert!(out.is_empty());
}

/// The monomials are taken on each feature centred on the neighbors'
/// midrange and divided by their half range, 1 where they all agree.
#[test]
fn the_monomials_are_taken_about_the_neighbors_midrange() {
    let c = RbfCfg {
        degree: Some(2),
        ..rbf(RbfKernel::Cubic)
    };
    let mut w = Work::new();
    let (p, z) = (2, [1.0, 5.0, 7.0, 5.0, 3.0, 5.0, 2.0, 5.0]);
    w.z = z.to_vec();
    w.y = vec![1.0, 2.0, 0.5, 4.0];
    w.lambda = vec![0.0; 4];
    w.zq = vec![4.0, 5.0];
    c.powers(p, &mut w.powers);
    // The system need not have a solution here: the domain is set either way.
    let _ = w.interpolate(&c, p);
    assert_eq!(w.shift, vec![4.0, 5.0]);
    assert_eq!(w.half, vec![3.0, 1.0]);
    let at = [7.0, 6.0];
    for l in 0..w.powers.len() / p {
        let e = &w.powers[l * p..(l + 1) * p];
        let want = ((at[0] - 4.0) / 3.0_f64).powi(e[0] as i32) * (at[1] - 5.0).powi(e[1] as i32);
        assert!((w.mono(l, p, &at) - want).abs() < 1e-15, "{l}: {want}");
    }
}

/// The solve swaps rows for each pivot, so a matrix with zeros down its
/// diagonal is solved, as faer solves it.
#[test]
fn a_matrix_that_needs_a_swap_at_every_column_is_solved() {
    let cases: [(&[f64], &[f64]); 4] = [
        (&[0.0, 1.0, 1.0, 0.0], &[2.0, 3.0]),
        // Upper triangular, a large entry past the diagonal: no row below the
        // second is a pivot for it.
        (
            &[1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 1.0],
            &[1.0, 2.0, 3.0],
        ),
        (
            &[0.0, 0.0, 3.0, 0.0, 2.0, 1.0, 4.0, 1.0, 0.0],
            &[1.0, 2.0, 3.0],
        ),
        (
            &[
                1.0, 2.0, 3.0, 4.0, 4.0, 1.0, 0.0, 2.0, 9.0, 1.0, 1.0, 0.0, 0.0, 3.0, 5.0, 1.0,
            ],
            &[1.0, -1.0, 2.0, 0.5],
        ),
    ];
    for (a, b) in cases {
        let n = b.len();
        let want = crate::oracle::solve(a, b);
        let (mut a2, mut b2) = (a.to_vec(), b.to_vec());
        assert!(solve(&mut a2, &mut b2, n), "{a:?}");
        for (g, w) in b2.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{a:?}: {g} {w}");
        }
    }
}

/// Singular is judged against the matrix's own size: a well-conditioned
/// matrix of tiny entries solves, and one singular at the rounding of its
/// entries does not.
#[test]
fn a_pivot_at_the_rounding_of_the_matrix_is_refused() {
    let (mut a, mut b) = (vec![2e-12, 1e-12, 1e-12, 3e-12], vec![1e-12, 1e-12]);
    assert!(solve(&mut a, &mut b, 2));
    assert!(
        (b[0] - 0.4).abs() < 1e-12 && (b[1] - 0.2).abs() < 1e-12,
        "{b:?}"
    );
    for scale in [1.0, 1e-10, 1e10] {
        let near = 1.0 + f64::EPSILON;
        let mut a = vec![scale, scale, scale, scale * near];
        let mut b = vec![scale, 2.0 * scale];
        assert!(!solve(&mut a, &mut b, 2), "{scale}");
    }
}

/// PLAN 1056: scale-invariant RBF kernels give the same interpolant across
/// wide (`300`, `1e4`), unit (`1`), tiny (`1e-6`), and subnormal-kernel
/// (`1e-105` for cubic) neighbor spacings, and `k = 1, degree = 0` with an
/// all-zero kernel block (`k_max == 0`) still returns the constant value.
#[test]
fn kernel_block_scaling_handles_wide_tiny_subnormal_and_zero_spacings() {
    let base_z = [0.0, 1.0, 2.0, 3.0, 4.0];
    let base_y = [1.0, 2.5, 1.8, 3.2, 2.9];
    let base_q = 2.4;

    for (kernel, spacings) in [
        // 3e-104 gives max |K| = (4 * 3e-104)^3 ≈ 1.73e-309 < f64::MIN_POSITIVE (subnormal).
        (RbfKernel::Cubic, &[1.0, 300.0, 1e4, 1e-6, 3e-104][..]),
        (RbfKernel::ThinPlateSpline, &[1.0, 300.0, 1e4, 1e-6][..]),
        (RbfKernel::Quintic, &[1.0, 300.0, 1e4, 1e-6][..]),
        (RbfKernel::Linear, &[1.0, 300.0, 1e6, 1e-12][..]),
    ] {
        let c = RbfCfg {
            kernel,
            epsilon: None,
            degree: None,
            smoothing: 0.0,
        };
        let mut w = Work::new();
        c.powers(1, &mut w.powers);
        let mut unit_ref: Option<f64> = None;
        for &s in spacings {
            w.z = base_z.iter().map(|&v| v * s).collect();
            w.zq = vec![base_q * s];
            w.y = base_y.to_vec();
            w.lambda = vec![0.0; base_y.len()];
            let got = w
                .interpolate(&c, 1)
                .unwrap_or_else(|| panic!("{kernel:?} at spacing {s:e} returned None"));
            if let Some(want) = unit_ref {
                assert!(
                    (got - want).abs() < 1e-10,
                    "{kernel:?} at spacing {s:e}: got {got}, want {want}"
                );
            } else {
                unit_ref = Some(got);
            }
        }
    }

    // All-zero kernel block (`k = 1, degree = 0`, `phi(0) = 0`, `smoothing = 0`):
    // `k_max == 0` falls through to `scale = 1.0` and solves `[[0, 1], [1, 0]]`.
    let c = RbfCfg {
        kernel: RbfKernel::Linear,
        epsilon: None,
        degree: Some(0),
        smoothing: 0.0,
    };
    let mut w = Work::new();
    c.powers(1, &mut w.powers);
    w.z = vec![42.0];
    w.zq = vec![43.0];
    w.y = vec![7.25];
    w.lambda = vec![0.0];
    assert_eq!(w.interpolate(&c, 1), Some(7.25));

    // Smoothing-dominated diagonal (`lambda = 1e14` >> off-diagonal `phi ~ 1`):
    // `k_max` must include `lambda` so the scaled diagonal doesn't trip pivoting.
    let c_sm = RbfCfg {
        kernel: RbfKernel::Cubic,
        epsilon: None,
        degree: Some(1),
        smoothing: 1e14,
    };
    let mut w_sm = Work::new();
    c_sm.powers(1, &mut w_sm.powers);
    w_sm.z = base_z.to_vec();
    w_sm.zq = vec![base_q];
    w_sm.y = base_y.to_vec();
    w_sm.lambda = vec![1e14; base_y.len()];
    let got_sm = w_sm.interpolate(&c_sm, 1).expect("large smoothing solves");
    // Heavy smoothing approaches the ordinary least-squares line through (z, y).
    let mean_y: f64 = base_y.iter().sum::<f64>() / base_y.len() as f64;
    let slope: f64 = base_z
        .iter()
        .zip(&base_y)
        .map(|(&z, &y)| (z - 2.0) * (y - mean_y))
        .sum::<f64>()
        / base_z.iter().map(|&z| (z - 2.0).powi(2)).sum::<f64>();
    let ols = mean_y + slope * (base_q - 2.0);
    assert!((got_sm - ols).abs() < 1e-6, "got {got_sm}, ols {ols}");
}

/// The refusal offers -1 for no polynomial only to a kernel that needs none.
#[test]
fn a_degree_refusal_offers_no_polynomial_only_where_it_may() {
    let refusal = |kernel, degree| {
        RbfCfg {
            degree: Some(degree),
            ..rbf(kernel)
        }
        .validate(1, 5, 1 << 20)
        .unwrap_err()
    };
    let offers = "or -1 for no polynomial";
    assert!(refusal(RbfKernel::Gaussian, -2).contains(offers));
    assert!(!refusal(RbfKernel::Cubic, 0).contains(offers));
    assert!(!refusal(RbfKernel::Linear, -1).contains(offers));
}
