use super::*;

/// The lower-triangular factor's rows as columns: columns `v_a` (each of
/// length `d = q`) whose unit-normalised Gram `M̂` is `L Lᵀ`, so a test picks
/// the pivots `L_jj²` the Cholesky meets.
fn columns_of(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flatten().copied().collect()
}

fn into(v: &[f64], d: usize, q: usize) -> (bool, Vec<f64>, Vec<f64>) {
    let (mut v_hat, mut m_hat) = (Vec::new(), Vec::new());
    let (mut d_scale, mut l_m, mut w) = (Vec::new(), Vec::new(), Vec::new());
    let ok = orthonormalize_whitened_into(
        v,
        d,
        q,
        &mut v_hat,
        &mut m_hat,
        &mut d_scale,
        &mut l_m,
        &mut w,
    );
    (ok, m_hat, l_m)
}

/// `q` unit rows (a lower-triangular `L`, `d = q`) whose `j`-th pivot of
/// the Cholesky of `M̂ = L Lᵀ` is `pivot` for `j ≥ 1`: the first `j` entries
/// of row `j` are a fixed pseudo-random direction scaled to carry the rest
/// of the row's unit norm. The pivots a test reads are the ones the
/// factorisation computes (`1 − Σ l²` carries a rounding of 1e-16, which a
/// pivot of 1e-7 shows as a few percent), so a test reads them back.
fn nested(q: usize, pivot: f64, seed: u64) -> Vec<f64> {
    let mut st = seed;
    let mut rows = Vec::new();
    for j in 0..q {
        let mut r: Vec<f64> = (0..j).map(|_| lcg(&mut st) - 0.5).collect();
        let n: f64 = r.iter().map(|x| x * x).sum();
        let k = if j == 0 {
            1.0
        } else {
            ((1.0 - pivot) / n).sqrt()
        };
        r.iter_mut().for_each(|x| *x *= k);
        r.push(if j == 0 { 1.0 } else { pivot.sqrt() });
        r.resize(q, 0.0);
        rows.push(r);
    }
    columns_of(&rows)
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// The working list `M̂` the build forms is the unit columns' Gram, whole
/// and symmetric: its upper triangle is written as the lower one is, at
/// `b * q + a`, and where the factorisation of its lower triangle alone
/// reads only the one, the other is the list's own content, which the
/// build's caller is told is formed there.
#[test]
fn the_working_gram_is_the_unit_columns_gram_whole() {
    let mut st = 17u64;
    for (d, q) in [(6, 4), (5, 5), (7, 3), (4, 2)] {
        let v: Vec<f64> = (0..d * q).map(|_| 2.0 * lcg(&mut st) - 1.0).collect();
        let (ok, m_hat, _) = into(&v, d, q);
        assert!(ok, "d={d} q={q}");
        assert_eq!(m_hat.len(), q * q);
        let unit = |a: usize| -> Vec<f64> {
            let col = &v[a * d..(a + 1) * d];
            let n = col.iter().map(|x| x * x).sum::<f64>().sqrt();
            col.iter().map(|x| x / n).collect()
        };
        for a in 0..q {
            for b in 0..q {
                let dot: f64 = unit(a).iter().zip(unit(b)).map(|(x, y)| x * y).sum();
                assert!(
                    (m_hat[a * q + b] - dot).abs() <= 4.0 * f64::EPSILON,
                    "d={d} q={q} entry ({a}, {b}): {} vs {dot}",
                    m_hat[a * q + b]
                );
            }
        }
    }
}

/// A column whose Euclidean norm is past the double range has no unit
/// column: the build refuses it, as the checked build does, where the norm's
/// `inf` would scale every entry to 0 and read as an orthonormal column of
/// zeros.
#[test]
fn a_column_whose_norm_overflows_is_refused() {
    let big = f64::MAX / 1.2;
    for (v, d, q) in [
        (vec![big, big], 2, 1),
        (vec![1.0, 2.0, big, big, big, big], 3, 2),
    ] {
        assert!(v.iter().all(|x| x.is_finite()));
        assert!(orthonormalize_whitened(&v, d, q).is_none(), "checked build");
        let (ok, _, _) = into(&v, d, q);
        assert!(!ok, "build into kept lists, q={q}");
    }
}

/// The pivot's floor, at both sides: two columns `θ` apart give the pivot
/// `1 − cos²θ`, and a pivot under 1e-12 is refused, though the system it
/// describes is one the conditioning check alone lets through (its inverse's
/// norm, `2 / pivot`, is far inside the limit where a digit is lost).
#[test]
fn a_pivot_under_the_floor_is_refused_where_the_conditioning_would_pass() {
    // sin θ = 3e-7: pivot 9e-14.
    let near = [1.0, 0.0, 1.0, 3e-7];
    assert!(orthonormalize_whitened(&near, 2, 2).is_none());
    let (ok, m_hat, _) = into(&near, 2, 2);
    assert!(!ok);
    let f = SpdFactor::of(&m_hat, 2).unwrap();
    assert!(
        f.attempts() == 0 && !f.carries_no_digit(&m_hat),
        "the conditioning check alone passes it"
    );
    // sin θ = 3e-5: pivot 9e-10, past the floor, built.
    let apart = [1.0, 0.0, 1.0, 3e-5];
    assert!(orthonormalize_whitened(&apart, 2, 2).is_some());
    assert!(into(&apart, 2, 2).0);
}

/// Pivots that each pass the floor, of a system the factor of `M̂` cannot
/// carry a digit of: `q ≥ 3` columns nested so that each pivot is 1e-7 and
/// the inverse's norm is past the limit (`3 q γ_{3q+1} ‖M̂⁻¹‖₁ ≥ 1`). The
/// factor of `M̂` needed no jitter, so it is the condition that refuses it,
/// and the build refuses it through the factor's own check as the checked
/// build does.
#[test]
fn a_system_whose_pivots_pass_but_whose_inverse_is_too_large_is_refused() {
    for (q, seed) in [(3usize, 1u64), (3, 3), (4, 1)] {
        let v = nested(q, 1e-7, seed);
        let (ok, m_hat, l_m) = into(&v, q, q);
        assert!(
            (0..q).all(|j| l_m[j * q + j] > 1e-6),
            "q={q} seed={seed}: every pivot passed the floor first: {l_m:?}"
        );
        let f = SpdFactor::of(&m_hat, q).unwrap();
        assert_eq!(f.attempts(), 0, "q={q} seed={seed}: no jitter was needed");
        assert!(f.carries_no_digit(&m_hat), "q={q} seed={seed}");
        assert!(!ok, "q={q} seed={seed}");
        assert!(
            orthonormalize_whitened(&v, q, q).is_none(),
            "q={q} seed={seed}"
        );
    }
    // The same nesting at a pivot of 1e-5 is a system that carries its digits.
    let v = nested(3, 1e-5, 1);
    assert!(into(&v, 3, 3).0);
    assert!(orthonormalize_whitened(&v, 3, 3).is_some());
}
