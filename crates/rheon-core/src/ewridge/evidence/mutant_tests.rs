//! The fixed point's guards, on eigen-inputs built by hand (`V` the identity,
//! so `coef = c`).

use super::*;

/// The fixed point on eigenvalues `e` and `V'X'y = vtx`.
fn run(
    e: &[f64],
    vtx: &[f64],
    yy: f64,
    n: f64,
    level_dof: f64,
    ev: EvidenceCfg,
) -> Option<MacKayResult> {
    let k = e.len();
    let v = Mat::<f64>::from_fn(k, k, |a, b| if a == b { 1.0 } else { 0.0 });
    mackay_fixed_point(e, &v, vtx, yy, yy / n, n, level_dof, ev)
}

/// Where the rows leave the noise no degree of freedom, `n − c − γ + 2α₁ ≤
/// 0`, `α` keeps its start and the iteration goes on for `λ`: at exactly 0
/// (a direction the data settles, `γ = 1`, with `n = 2` and a level) and
/// below it.
#[test]
fn without_a_degree_of_freedom_alpha_stays_and_lambda_still_moves() {
    for (e, n) in [(1e300, 2.0), (1.0, 0.5)] {
        let r = run(&[e], &[0.5 * e.min(1.0)], 4.0, n, 1.0, EvidenceCfg::ml2()).unwrap();
        assert_eq!(r.alpha, 1.0 / (4.0 / n + f64::EPSILON), "e {e} n {n}");
        assert!(r.converged, "e {e} n {n}");
        assert_ne!(r.lambda, 1.0, "e {e} n {n}: λ moved from its start");
        // `λ = γ / |c|²` at the fixed point.
        let want = r.gamma / (r.coef[0] * r.coef[0]);
        assert!(
            (r.lambda - want).abs() <= 1e-9 * want,
            "{} {want}",
            r.lambda
        );
    }
}

/// A fit with no residual under no `α₂` takes `α = (n − c − γ) / (ε (1 +
/// yᵀy))`, held at `1e30`.
#[test]
fn a_fit_without_residual_takes_the_capped_precision() {
    for yy in [3.0, 8.0] {
        let r = run(&[1.0], &[3.0], yy, 10.0, 1.0, EvidenceCfg::ml2()).unwrap();
        let want = (10.0 - 1.0 - r.gamma) / (f64::EPSILON * (1.0 + yy));
        assert!(want < 1e30);
        assert!(
            (r.alpha - want).abs() <= 1e-12 * want,
            "yy {yy}: {} vs {want}",
            r.alpha
        );
    }
    let held = run(&[1.0], &[3.0], 0.0, 1e18, 1.0, EvidenceCfg::ml2()).unwrap();
    assert_eq!(held.alpha, 1e30);
}

/// A next `α` or `λ` that is not a finite number above 0 (for `α`) stops the
/// iteration at the values held, which are read out: a residual so small that
/// `α` overflows, hyperpriors so small that it underflows to 0, and
/// coefficients so small that `λ` overflows.
#[test]
fn a_next_value_outside_the_doubles_keeps_the_ones_held() {
    // `α = (n − c − γ) / SSE` with `SSE = 1e-320`: `e = 0`, so `γ = 0` and
    // `c = vtx / λ α⁻¹`; `vtx = 0` leaves `SSE = yᵀy`.
    let over = run(&[0.0], &[0.0], 1e-320, 1e3, 0.0, EvidenceCfg::ml2()).unwrap();
    assert!(over.alpha.is_finite(), "{}", over.alpha);
    assert_eq!(over.lambda, 1.0);
    // `α = 2α₁ / yᵀy` with `α₁` of the smallest doubles: 0.
    let tiny = EvidenceCfg {
        alpha_1: 1e-320,
        ..EvidenceCfg::ml2()
    };
    let under = run(&[0.0], &[0.0], 1e10, 1.0, 1.0, tiny).unwrap();
    assert!(under.alpha > 0.0, "{}", under.alpha);
    // `λ = γ / |c|²` with `|c|² = 1e-320`.
    let far = run(&[1.0], &[2e-160], 1.0, 10.0, 0.0, EvidenceCfg::ml2()).unwrap();
    assert_eq!(far.lambda, 1.0);
}

/// `λ` of 0 is a value the iteration takes and goes on from: no direction the
/// data settles (`e = 0`, so `γ = 0`) and coefficients that are not 0.
#[test]
fn a_weight_precision_of_zero_is_taken() {
    let r = run(&[0.0], &[1.0], 4.0, 10.0, 0.0, EvidenceCfg::ml2()).unwrap();
    assert_eq!(r.lambda, 0.0);
    // With `λ` and `e` both 0 the direction holds none of the data.
    assert_eq!(r.gamma, 0.0);
}

/// The stop is the coefficients' move against their own size, so the fixed
/// point stops by it in every unit of the target, large ones included.
#[test]
fn the_stop_is_relative_to_the_coefficients_size() {
    for scale in [1.0, 1e10, 1e-10] {
        let r = run(
            &[40.0, 25.0, 10.0],
            &[30.0 * scale, -12.0 * scale, 4.0 * scale],
            60.0 * scale * scale,
            50.0,
            0.0,
            EvidenceCfg::ml2(),
        )
        .unwrap();
        assert!(r.converged, "scale {scale}");
    }
}
