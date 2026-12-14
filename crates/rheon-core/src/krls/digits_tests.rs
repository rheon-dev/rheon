//! `digits`'s arithmetic, each constant and comparison held on both sides:
//! the certificate's range and its guards, the rounding bound's formula, the
//! kernel's rounding count, and the comparison bound against the comparison
//! matrix's two solves by `crate::oracle` (faer's LU).

use super::*;
use crate::oracle;

/// `row_ratio` reads a diagonal only inside `2^±400`, both ends included.
#[test]
fn a_diagonal_is_read_only_inside_the_certificates_range() {
    let (lo, hi) = (2f64.powi(-400), 2f64.powi(400));
    for (a, inside) in [
        (lo, true),
        (lo.next_down(), false),
        (2f64.powi(-401), false),
        (2f64.powi(-1000), false),
        (1.0, true),
        (hi, true),
        (hi.next_up(), false),
        (2f64.powi(401), false),
    ] {
        let reg = 0.25 * a.min(1.0);
        let want = if inside { reg / a } else { 0.0 };
        assert_eq!(row_ratio(reg, a), want, "a = {a:e}");
    }
}

/// `c_k` against its closed forms: `n + 5` for the three kernels with a dot
/// product or a norm, and `d (n + 3) + 2 ⌈log₂(d + 1)⌉ + 4` for the
/// polynomial (the ceiling by `log2`, not by the leading zeros).
#[test]
fn the_kernels_rounding_count_is_its_closed_form() {
    for n in [0usize, 1, 2, 3, 7, 40] {
        for kind in [KernelKind::Rbf, KernelKind::Laplacian, KernelKind::Linear] {
            let kern = KernelEval {
                kind,
                gamma: 1.0,
                degree: 3,
                coef0: 0.0,
                inv_sd: None,
                center: None,
            };
            assert_eq!(kernel_rounding(kern, n), n as f64 + 5.0, "n {n}");
        }
        for degree in 1u32..=20 {
            let kern = KernelEval {
                kind: KernelKind::Poly,
                gamma: 1.0,
                degree,
                coef0: 1.0,
                inv_sd: None,
                center: None,
            };
            let d = f64::from(degree);
            let want = d * (n as f64 + 3.0) + 2.0 * (d + 1.0).log2().ceil() + 4.0;
            assert_eq!(kernel_rounding(kern, n), want, "n {n} degree {degree}");
        }
    }
}

/// The largest `m` with `(3m + 1) u <= 0.01`, where the certificate's guard
/// on the order stops firing.
fn last_order_inside() -> usize {
    let fires = |m: usize| (3.0 * m as f64 + 1.0) * U > 0.01;
    let mut m = ((0.01 / U - 1.0) / 3.0) as usize;
    while fires(m) {
        m -= 1;
    }
    while !fires(m + 1) {
        m += 1;
    }
    m
}

/// The guards in front of the certificate, each either side, with a `ρ` no
/// bound could miss, so only a guard can refuse: the empty window; an order
/// whose `(3m + 1) u` passes 0.01, at the last order inside and the first
/// outside; `c_k u` at 0.01 exactly (kept) and a double above (refused); a
/// `c_k` that is NaN or far past.
#[test]
fn the_certificate_refuses_what_its_argument_does_not_cover() {
    let rho = 1e300;
    assert!(!ridge_certifies(1.0, 0, 0, 6.0));
    assert!(!ridge_certifies(rho, 0, 0, 6.0));
    let m = last_order_inside();
    assert!(ridge_certifies(rho, m, m, 6.0), "{m}");
    assert!(!ridge_certifies(rho, m + 1, m + 1, 6.0), "{}", m + 1);
    assert!(ridge_certifies(rho, m - 1, m - 1, 6.0));
    assert!(!ridge_certifies(rho, 5 * m / 3, 5 * m / 3, 6.0));
    assert!(ridge_certifies(rho, 1, 1, 6.0));
    let edge = 0.01 / U;
    assert!(ridge_certifies(rho, 1, 1, edge));
    assert!(!ridge_certifies(rho, 1, 1, edge.next_up()));
    assert!(!ridge_certifies(rho, 1, 1, 1e15));
    assert!(!ridge_certifies(rho, 1, 1, f64::NAN));
    assert!(!ridge_certifies(rho, 1, 1, f64::INFINITY));
    // Both guards together refuse too.
    assert!(!ridge_certifies(rho, m + 1, m + 1, 1e15));
}

/// The rounding threshold on `ρ`, `2.5 · 1.1 m β` with `β = u (c_k + 2(m +
/// 4) + 2(3m + 1) + 16 M² + 24)`, `M` the most rows: a hair above it
/// certifies and a hair below does not, at orders 1, 3 and 7 (the terms in
/// `m` tell the operators apart), with the window's most rows equal to `m`
/// and well past it, and `c_k` from 0 to 40.
#[test]
fn the_certificate_threshold_is_the_roundings_formula() {
    for (m, rows_max, c_k) in [
        (1usize, 1usize, 6.0f64),
        (1, 1, 0.0),
        (3, 3, 8.0),
        (7, 7, 8.0),
        (7, 50, 30.0),
        (2, 400, 40.0),
        (100, 100, 8.0),
    ] {
        let (o, most) = (m as f64, rows_max.max(m) as f64);
        let beta = U * (c_k + 2.0 * (o + 4.0) + 2.0 * (3.0 * o + 1.0) + 16.0 * most * most + 24.0);
        let thr = 2.5 * 1.1 * o * beta;
        assert!(
            ridge_certifies(thr * (1.0 + 1e-9), m, rows_max, c_k),
            "{m} {rows_max} {c_k}"
        );
        assert!(
            !ridge_certifies(thr * (1.0 - 1e-9), m, rows_max, c_k),
            "{m} {rows_max} {c_k}"
        );
    }
}

/// `max(M(L)⁻¹ d) · max(D M(L)⁻ᵀ 1)`: the comparison matrix `M` (the
/// diagonal of `L`, minus the absolute values below it) solved densely by
/// faer's LU, on a factor with entries of both signs and a nonconstant
/// `d`, at orders 1, 2, 3 and 5.
#[test]
fn the_comparison_bound_is_the_two_solves_of_the_comparison_matrix() {
    let mut s = 12345u64;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        2.0 * (((s >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0
    };
    for m in [1usize, 2, 3, 5] {
        let mut l = vec![0.0; m * (m + 1) / 2];
        for i in 0..m {
            for j in 0..i {
                l[i * (i + 1) / 2 + j] = 2.0 * next();
            }
            l[i * (i + 1) / 2 + i] = 1.5 + next().abs();
        }
        let d: Vec<f64> = (0..m).map(|_| 0.5 + next().abs()).collect();
        // Dense `M`, row-major, and its transpose.
        let mut mm = vec![0.0; m * m];
        let mut mt = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let v = l[i * (i + 1) / 2 + j];
                let e = if i == j { v } else { -v.abs() };
                mm[i * m + j] = e;
                mt[j * m + i] = e;
            }
        }
        let z = oracle::solve(&mm, &d);
        let w = oracle::solve(&mt, &vec![1.0; m]);
        let rows = z.iter().copied().fold(f64::MIN, f64::max);
        let cols = w
            .iter()
            .zip(&d)
            .map(|(w, d)| w * d)
            .fold(f64::MIN, f64::max);
        let (mut zb, mut wb) = (vec![0.0; m], vec![0.0; m]);
        let got = comparison_bound(&l, &d, &mut zb, &mut wb);
        assert!(
            (got - rows * cols).abs() <= 1e-12 * rows * cols,
            "m {m}: {got} {}",
            rows * cols
        );
    }
}
