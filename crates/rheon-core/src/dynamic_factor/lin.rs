//! Small dense linear algebra for [`super::DynamicFactor`]: row-major
//! square matrices of the factors' few dimensions (`r`, `r p`, `r (p +
//! 1)`), each solved through its own Cholesky factor with the library's
//! relative pivot rule. A file of its own so the model's arithmetic reads
//! as the equations do.
//!
//! The log-determinant takes its logarithms from the pure-Rust `libm`
//! crate: the start's likelihood-ratio test reads it, a comparison at the
//! rounding that decides a discrete outcome.

/// The relative pivot floor every definite solve here reads a system by:
/// a pivot at or under this share of its diagonal entry is no pivot (the
/// library's rule, as `vector_ar`'s identification reads its Gram).
pub const PIVOT_FLOOR: f64 = 1e-10;

/// `a > b`, false where either is NaN: the guards here read a NaN as a
/// failed check, so each is written `!gt(..)`.
pub fn gt(a: f64, b: f64) -> bool {
    a > b
}

/// The lower Cholesky factor of the symmetric `k x k` matrix `a`
/// (row-major, lower triangle read), written over `l`; `false` where a
/// pivot is not a positive number above [`PIVOT_FLOOR`] of its diagonal.
pub fn chol(a: &[f64], k: usize, l: &mut Vec<f64>) -> bool {
    l.clear();
    l.resize(k * k, 0.0);
    for j in 0..k {
        let mut d = a[j * k + j];
        for t in 0..j {
            d -= l[j * k + t] * l[j * k + t];
        }
        let diag = a[j * k + j];
        if !gt(d, PIVOT_FLOOR * diag.abs()) || !d.is_finite() {
            return false;
        }
        let s = d.sqrt();
        l[j * k + j] = s;
        for i in j + 1..k {
            let mut v = a[i * k + j];
            for t in 0..j {
                v -= l[i * k + t] * l[j * k + t];
            }
            l[i * k + j] = v / s;
        }
    }
    true
}

/// `log det` of the matrix whose Cholesky factor is `l`.
pub fn chol_logdet(l: &[f64], k: usize) -> f64 {
    (0..k).map(|j| libm::log(l[j * k + j])).sum::<f64>() * 2.0
}

/// Solve `L Lᵀ x = b` in place.
pub fn chol_solve(l: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        let mut v = b[i];
        for t in 0..i {
            v -= l[i * k + t] * b[t];
        }
        b[i] = v / l[i * k + i];
    }
    for i in (0..k).rev() {
        let mut v = b[i];
        for t in i + 1..k {
            v -= l[t * k + i] * b[t];
        }
        b[i] = v / l[i * k + i];
    }
}

/// The inverse of `L Lᵀ`, written over `out` (symmetric, full).
pub fn chol_inverse(l: &[f64], k: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(k * k, 0.0);
    let mut col = vec![0.0; k];
    for j in 0..k {
        col.iter_mut().for_each(|v| *v = 0.0);
        col[j] = 1.0;
        chol_solve(l, k, &mut col);
        for i in 0..k {
            out[i * k + j] = col[i];
        }
    }
    symmetrize(out, k);
}

/// Average a square matrix with its transpose, in place.
pub fn symmetrize(a: &mut [f64], k: usize) {
    for i in 0..k {
        for j in i + 1..k {
            let v = 0.5 * (a[i * k + j] + a[j * k + i]);
            a[i * k + j] = v;
            a[j * k + i] = v;
        }
    }
}

/// `out = a b` for `a` (`n x k`) and `b` (`k x m`), row-major: a loop of
/// the factors' few dimensions, not faer's product.
pub fn mul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(n * m, 0.0);
    for i in 0..n {
        for t in 0..k {
            let v = a[i * k + t];
            if v == 0.0 {
                continue;
            }
            for j in 0..m {
                out[i * m + j] += v * b[t * m + j];
            }
        }
    }
}

/// `out = a bᵀ` for `a` (`n x k`) and `b` (`m x k`), row-major.
pub fn mul_t(a: &[f64], b: &[f64], n: usize, k: usize, m: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(n * m, 0.0);
    for i in 0..n {
        for j in 0..m {
            let mut v = 0.0;
            for t in 0..k {
                v += a[i * k + t] * b[j * k + t];
            }
            out[i * m + j] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_factor_solves_and_inverts_against_faers_lu() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let mut l = Vec::new();
        assert!(chol(&a, 3, &mut l));
        let mut inv = Vec::new();
        chol_inverse(&l, 3, &mut inv);
        let lu = crate::oracle::inverse(&a);
        for (x, y) in inv.iter().zip(&lu) {
            assert!((x - y).abs() < 1e-14, "{x} vs {y}");
        }
        let det = 4.0 * (3.0 * 2.0 - 0.04) - 1.0 * (2.0 - 0.1) + 0.5 * (0.2 - 1.5);
        assert!((chol_logdet(&l, 3) - f64::ln(det)).abs() < 1e-14);
    }

    #[test]
    fn a_singular_matrix_has_no_factor() {
        let a = [1.0, 1.0, 1.0, 1.0];
        let mut l = Vec::new();
        assert!(!chol(&a, 2, &mut l));
        assert!(!chol(&[f64::NAN], 1, &mut l));
    }
}
