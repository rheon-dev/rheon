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
