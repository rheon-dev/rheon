//! The projection from a packed upper factor against the same matrices
//! formed outright, and a direction the constraints fix read as 0 at any
//! scale.

use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// A dense upper factor `R` of `d` columns times `scale`: packed as `Rls`
/// keeps it, and `H = RᵀR` and `Rᵀ` in full, row-major.
fn factor(d: usize, scale: f64, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let mut full = vec![0.0; d * d];
    for i in 0..d {
        for j in i..d {
            let v = if i == j {
                2.0 + lcg(&mut s)
            } else {
                lcg(&mut s)
            };
            full[i * d + j] = scale * v;
        }
    }
    let mut packed = vec![0.0; d * (d + 1) / 2];
    let mut h = vec![0.0; d * d];
    let mut rt = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            if j >= i {
                packed[packed_base(d, i) + j] = full[i * d + j];
            }
            rt[i * d + j] = full[j * d + i];
            h[i * d + j] = (0..d).map(|r| full[r * d + i] * full[r * d + j]).sum();
        }
    }
    (packed, h, rt)
}

fn mul(a: &[f64], b: &[f64], n: usize, m: usize, p: usize) -> Vec<f64> {
    (0..n * p)
        .map(|ij| {
            (0..m)
                .map(|r| a[ij / p * m + r] * b[r * p + ij % p])
                .sum()
        })
        .collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * (1.0 + want.abs()),
        "{what}: {got} for {want}"
    );
}

/// The projected solve, its quadratic form, the diagonal of `H_c⁻¹` and of
/// the oblique projector, against `H⁻¹ − H⁻¹Cᵀ(C H⁻¹Cᵀ)⁻¹C H⁻¹` and
/// `Cᵀ(C H⁻¹Cᵀ)⁻¹C H⁻¹` formed outright.
#[test]
fn a_projection_from_an_upper_factor_is_the_matrices_formed_outright() {
    let (d, q) = (5, 3);
    let (r, h, rt) = factor(d, 1.0, 11);
    let mut s = 29;
    let c: Vec<f64> = (0..q * d).map(|_| lcg(&mut s)).collect();
    let v: Vec<f64> = (0..d).map(|_| lcg(&mut s)).collect();
    let ct: Vec<f64> = (0..d * q).map(|ij| c[ij % q * d + ij / q]).collect();
    let h_inv = oracle::inverse(&h);
    let c_h_inv = mul(&c, &h_inv, q, d, d);
    let m_inv = oracle::inverse(&mul(&c_h_inv, &ct, q, d, q));
    let oblique = mul(&mul(&ct, &m_inv, d, q, q), &c_h_inv, d, q, d);
    let drop = mul(&h_inv, &oblique, d, d, d);
    let h_c: Vec<f64> = (0..d * d).map(|i| h_inv[i] - drop[i]).collect();

    let proj = ConstraintProj::from_upper_packed(&r, d, c, vec![0.0; q], q).unwrap();
    let want_u = mul(&h_c, &v, d, d, 1);
    let want_quad: f64 = v.iter().zip(&want_u).map(|(a, b)| a * b).sum();
    let (mut sc, mut u) = (ProjScratch::default(), Vec::new());
    let quad = proj
        .projected_solve_upper_in(&r, &v, &mut sc, &mut u)
        .expect("a solve");
    close(quad, want_quad, "the form beside the solve");
    for i in 0..d {
        close(u[i], want_u[i], "the solve");
    }
    let a = oracle::solve(&rt, &v);
    close(
        proj.projected_quad_from_whitened(&a),
        want_quad,
        "the form from the whitened vector",
    );
    let diag = proj.projected_inverse_diagonal_upper(&r);
    let shares = proj.oblique_proj_diag();
    assert_eq!((diag.len(), shares.len()), (d, d));
    for i in 0..d {
        close(diag[i], h_c[i * d + i], "the diagonal");
        close(shares[i], oblique[i * d + i], "the oblique projector");
    }
}

/// A coefficient the constraints fix has `(H_c⁻¹)_ii` of exactly 0, and a
/// free one keeps its own, whether `H` is near `1e-20` or near `1e20`.
#[test]
fn a_fixed_coefficient_reads_0_and_a_free_one_its_own_at_any_scale() {
    let (d, fixed) = (20, [3, 7, 12]);
    let q = fixed.len();
    let mut c = vec![0.0; q * d];
    for (a, &i) in fixed.iter().enumerate() {
        c[a * d + i] = 1.0;
    }
    for scale in [1e-10, 1.0, 1e10] {
        let (r, ..) = factor(d, scale, 5);
        let proj =
            ConstraintProj::from_upper_packed(&r, d, c.clone(), vec![0.0; q], q).unwrap();
        let (mut sc, mut out) = (ProjScratch::default(), Vec::new());
        proj.projected_inverse_diagonal_upper_fixed_in(&r, &mut sc, &mut out);
        let raw = proj.projected_inverse_diagonal_upper(&r);
        for (i, (&got, &raw)) in out.iter().zip(&raw).enumerate() {
            if fixed.contains(&i) {
                assert_eq!(got, 0.0, "{scale} {i}: {raw}");
            } else {
                assert!(got > 0.0, "{scale} {i}");
                assert_eq!(got, raw, "{scale} {i}");
            }
        }
    }
}
