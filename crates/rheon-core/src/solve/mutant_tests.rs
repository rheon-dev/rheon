//! The factorizations over kept matrices, the blocked loop past order 64,
//! the column loops by themselves, and the guards of `SpdFactor`'s updates
//! and certificates.

use super::*;

/// Numbers in `(-1, 1)`, a fixed stream.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / (1u64 << 52) as f64 - 1.0
    }
}

/// A well-conditioned symmetric positive definite matrix, row-major:
/// `G Gᵀ / n + I`.
fn spd(n: usize, seed: u64) -> Vec<f64> {
    let mut d = Draws(seed);
    let g: Vec<f64> = (0..n * n).map(|_| d.next()).collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let s: f64 = (0..n).map(|k| g[i * n + k] * g[j * n + k]).sum();
            a[i * n + j] = s / n as f64 + f64::from(i == j);
        }
    }
    a
}

fn square(a: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| a[i * n + j])
}

/// The largest error of `L Lᵀ` from `a` on and below the diagonal, over
/// the largest entry of `a`: the definition of the lower factor, unique with
/// a positive diagonal.
fn off(l: &Mat<f64>, a: &[f64], n: usize) -> f64 {
    let top = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0f64;
    for i in 0..n {
        assert!(l[(i, i)] > 0.0, "pivot {i}: {}", l[(i, i)]);
        for j in 0..=i {
            let s: f64 = (0..=j).map(|k| l[(i, k)] * l[(j, k)]).sum();
            worst = worst.max((s - a[i * n + j]).abs());
        }
    }
    worst / top
}

/// `f` on a thread of its own, failing where it has not ended in 60 s: a
/// loop that steps by nothing fails here rather than hanging the run.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()).ok());
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .expect("the factorization did not end")
}

/// Past order 64 the matrix is factorized by blocks; the factor is the
/// matrix's, at orders of one block of the sequential call, of several
/// blocks, and of a last block shorter than the rest.
#[test]
fn the_blocked_factor_is_the_matrixs() {
    for n in [65, 130, 200, 300] {
        let a = spd(n, n as u64);
        let l = ends({
            let a = a.clone();
            move || {
                let mut l = square(&a, n);
                cholesky_in_place(l.as_mut(), 1, (LEAF, TILE), None).expect("positive definite");
                l
            }
        });
        let err = off(&l, &a, n);
        assert!(err < 1e-12, "order {n}: {err}");
    }
}

/// A pivot that is not positive is named by its place in the whole matrix,
/// in the first block and in a later one.
#[test]
fn a_refused_pivot_is_named_in_the_whole_matrix() {
    let n = 200;
    for p in [3, 127, 128, 150, 199] {
        let got = ends(move || {
            let mut a = spd(n, 5);
            a[p * n + p] = -1.0;
            let mut l = square(&a, n);
            cholesky_in_place(l.as_mut(), 1, (LEAF, TILE), None)
        });
        let llt::factor::LltError::NonPositivePivot { index } = got.unwrap_err();
        assert_eq!(index, p);
    }
}

/// The column loop and the fixed-order loop, fused and not, are the
/// Cholesky factorization: `L Lᵀ = A` with `L`'s diagonal positive, at
/// orders that leave every remainder after the batches of eight; and each
/// refuses a pivot that is not positive at its own place.
#[test]
fn the_loops_factorize_the_matrix() {
    fn cols<const FUSED: bool>(n: usize) {
        let a = spd(n, n as u64 + 7);
        let mut l = square(&a, n);
        llt_cols::<FUSED>(l.as_mut().try_as_col_major_mut().unwrap()).expect("positive");
        let err = off(&l, &a, n);
        assert!(err < 1e-12, "order {n}: {err}");
        for p in [0, n / 2, n - 1] {
            let mut bad = square(&a, n);
            bad[(p, p)] = -1.0;
            let got = llt_cols::<FUSED>(bad.as_mut().try_as_col_major_mut().unwrap());
            assert_eq!(got, Err(p), "order {n}");
        }
    }
    ends(|| {
        for n in 1..=27 {
            cols::<true>(n);
            cols::<false>(n);
        }
    });
    // A pivot lost to zero is refused, and so is an infinite one, which
    // `> 0` alone would pass.
    for (a00, a11, at) in [(1.0, 0.0, 1), (f64::INFINITY, 1.0, 0)] {
        let mut bad = Mat::zeros(2, 2);
        bad[(0, 0)] = a00;
        bad[(1, 1)] = a11;
        let got = llt_cols::<true>(bad.as_mut().try_as_col_major_mut().unwrap());
        assert_eq!(got, Err(at), "{a00}");
    }
}

/// The vector-lane loop is the factorization in any unit's lanes: here the
/// two-lane unit's, whose passes hold up to sixteen vectors, at column
/// lengths that fill them and leave a remainder.
#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn the_lanes_factorize_the_matrix_two_at_a_time() {
    struct Lanes<'a>(MatMut<'a, f64, usize, usize, faer::ContiguousFwd>);
    impl pulp::WithSimd for Lanes<'_> {
        type Output = Result<(), usize>;
        #[inline(always)]
        fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
            llt_lanes(simd, self.0)
        }
    }
    ends(|| {
        #[cfg(target_arch = "x86_64")]
        let simd = pulp::x86::V2::try_new().expect("an x86-64 test machine has SSE4.2");
        #[cfg(target_arch = "aarch64")]
        let simd = pulp::aarch64::Neon::try_new().expect("an arm64 machine has NEON");
        for n in [1, 2, 3, 5, 31, 32, 33, 34, 35, 47, 63, 64] {
            let a = spd(n, n as u64 + 1);
            let mut l = square(&a, n);
            let before = SHORT_COLUMNS.with(|t| t.get());
            let vectors = VECTORS.with(|t| t.get());
            let r = pulp::Simd::vectorize(simd, Lanes(l.as_mut().try_as_col_major_mut().unwrap()));
            assert_eq!(r, Ok(()), "order {n}");
            // Only a column shorter than a vector goes a row at a time: the one
            // of length 1 here.
            assert_eq!(SHORT_COLUMNS.with(|t| t.get()) - before, 1, "order {n}");
            // Every other column is worked in just the vectors that cover it,
            // none twice.
            let cover: usize = (2..=n).map(|len| len.div_ceil(2)).sum();
            assert_eq!(VECTORS.with(|t| t.get()) - vectors, cover, "order {n}");
            let err = off(&l, &a, n);
            assert!(err < 1e-12, "order {n}: {err}");
        }
    });
}

/// One way of factoring a packed matrix, with what it may add to it.
type Variant = fn(&mut FactorWork, &[f64], &[f64], &[f64], &[f64]) -> Option<SpdFactor>;

/// A factorization into a held matrix of the right order refills it where
/// it is, each rung's matrix made from the packed triangle: the factor is
/// that of the dense matrix, for the ridged, shrunk and shrunk-toward
/// systems, and for a matrix that needs a jitter to factorize at all, `L
/// Lᵀ` is the system plus that jitter.
#[test]
fn a_packed_system_is_factorized_as_the_dense_one() {
    let k = 5;
    let packed = |a: &[f64]| -> Vec<f64> {
        (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * k + j])
            .collect()
    };
    let dense = |c: &[f64], m: f64, add: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let v = m * c[crate::ewcov::row_at(i) + j] + add(i, j);
                a[i * k + j] = v;
                a[j * k + i] = v;
            }
        }
        a
    };
    // A well-conditioned system and a singular one (rank 1).
    let good = spd(k, 11);
    let flat: Vec<f64> = (0..k * k)
        .map(|ij| (1 + ij / k) as f64 * (1 + ij % k) as f64)
        .collect();
    for (a, what) in [(&good, "good"), (&flat, "singular")] {
        let c = packed(a);
        let g = packed(&vec![0.0; k * k]);
        let mut work = FactorWork::default();
        let r = vec![1.0; k];
        let zeros = vec![0.0; k];
        // Each variant with no ridge and no shrinkage, so its system is `a`.
        let variants: [(&str, Variant); 3] = [
            ("ridged", |w, c, _, _, _| w.factor_ridged(c, 0.0, 5)),
            ("shrunk", |w, c, z, _, _| w.factor_shrunk(c, 1.0, z, 5)),
            ("toward", |w, c, _, r, g| {
                w.factor_shrunk_toward(c, 1.0, r, g, 5)
            }),
        ];
        for (name, factor) in variants {
            let first = factor(&mut work, &c, &zeros, &r, &g).expect("factorizes");
            let held = first.l.as_ptr();
            let dense = dense(&c, 1.0, &|_, _| 0.0);
            let err = off(&first.l, &with_jitter(&dense, k, first.jitter()), k);
            assert!(err < 1e-12, "{what} {name} fresh: {err}");
            assert_eq!(first.jitter() > 0.0, what == "singular", "{what} {name}");
            work.give(first);
            let again = factor(&mut work, &c, &zeros, &r, &g).expect("factorizes");
            assert_eq!(
                again.l.as_ptr(),
                held,
                "{what} {name}: refilled where it is"
            );
            let err = off(&again.l, &with_jitter(&dense, k, again.jitter()), k);
            assert!(err < 1e-12, "{what} {name} held: {err}");
            work.give(again);
            work.drop_spares();
        }
    }
}

/// `a` with `jitter` on its diagonal.
fn with_jitter(a: &[f64], k: usize, jitter: f64) -> Vec<f64> {
    let mut a = a.to_vec();
    for i in 0..k {
        a[i * k + i] += jitter;
    }
    a
}

/// A working space shows its type and nothing it holds, and two are equal.
#[test]
fn a_working_space_shows_nothing_and_equals_another() {
    assert_eq!(format!("{:?}", CholWork::default()), "CholWork");
    let mut used = FactorWork::default();
    let f = used.factor(&spd(3, 2), 3).unwrap();
    used.give(f);
    assert!(used == FactorWork::default());
}

/// A system read exactly or not at all: a pivot of the factor scaled to a
/// unit diagonal below `floor` refuses it, the diagonal read from `a`'s own.
#[test]
fn a_pivot_under_the_floor_of_its_own_diagonal_is_not_definite() {
    let a = [1.0, 0.9, 0.9, 1.0];
    let b = [1.0, 0.0];
    let mut solves = Solves::new();
    let mut out = Vec::new();
    // The second pivot is `1 − 0.81 = 0.19`.
    assert!(!solve_definite_in(&mut solves, &a, &b, 2, 1, 0.2, &mut out));
    assert!(out.is_empty());
    assert!(solve_definite_in(&mut solves, &a, &b, 2, 1, 0.18, &mut out));
    assert!((out[0] - 1.0 / 0.19).abs() < 1e-12, "{out:?}");
}

/// A system up to the kept order is solved in the space kept for its shape,
/// one past it in space of its own, keeping nothing; the solution is the
/// matrix's either way, and a shape met again takes its space again.
#[test]
fn a_solve_past_the_kept_order_keeps_no_space() {
    for (k, kept) in [(3, 1), (KEPT_ORDER, 1), (KEPT_ORDER + 1, 0)] {
        let a = spd(k, k as u64);
        let b = vec![1.0; k];
        for definite in [true, false] {
            let mut solves = Solves::new();
            let mut out = Vec::new();
            for _ in 0..2 {
                if definite {
                    assert!(solve_definite_in(&mut solves, &a, &b, k, 1, 0.0, &mut out));
                } else {
                    assert_eq!(solve_in(&mut solves, &a, &b, k, 1, &mut out), Some(0));
                }
                assert_eq!(solves.len(), kept, "order {k}, definite {definite}");
            }
            for i in 0..k {
                let got: f64 = (0..k).map(|j| a[i * k + j] * out[j]).sum();
                assert!((got - 1.0).abs() < 1e-10, "order {k} row {i}: {got}");
            }
        }
    }
}

/// The spaces are kept one a shape, at most sixteen of them: a seventeenth
/// shape drops the others.
#[test]
fn sixteen_shapes_are_kept_at_most() {
    let mut solves = Solves::new();
    for k in 1..=16 {
        kept_work(&mut solves, k, 1);
        kept_work(&mut solves, k, 1);
        assert_eq!(solves.len(), k, "one space a shape");
    }
    kept_work(&mut solves, 1, 2);
    assert_eq!(solves.len(), 1);
}

/// A factor's update is refused, and the factor left as it was, for a
/// vector of another length or holding a number that is not finite.
#[test]
fn an_update_with_a_bad_vector_is_refused() {
    let base = SpdFactor::of(&spd(3, 4), 3).unwrap();
    let cases: [Vec<f64>; 4] = [
        vec![1.0, 1.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![1.0, f64::NAN, 1.0],
        vec![f64::INFINITY, 1.0, 1.0],
    ];
    for mut v in cases {
        let mut f = base.clone();
        assert!(!f.add_outer_in_place_fused(&mut v), "{v:?}");
        assert!(f == base, "{v:?}");
    }
}

/// An update says whether it left a factor: not where a pivot overflows,
/// nor where an entry below one does.
#[test]
fn an_update_that_overflows_leaves_no_factor() {
    // The second update's pivot is `√(MAX² + MAX²)`, past the doubles.
    let mut f = SpdFactor::diagonal(&[1.0]).unwrap();
    assert!(f.add_outer_in_place_fused(&mut [f64::MAX]));
    assert!(!f.add_outer_in_place_fused(&mut [f64::MAX]));

    // Pivots that stay numbers, an entry below that does not.
    let mut f = SpdFactor::diagonal(&[1.0, 1.0]).unwrap();
    f.l[(1, 0)] = f64::MAX;
    let mut v = [1.0, f64::MAX];
    assert!(!f.add_outer_in_place_fused(&mut v));
}

/// The factor of `r·I` is made only for a positive finite `r`.
#[test]
fn a_scaled_identity_needs_a_positive_finite_scale() {
    for r in [0.0, -0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(SpdFactor::scaled_identity(2, r).is_none(), "{r}");
    }
    assert!(SpdFactor::scaled_identity(2, 4.0).is_some());
}

/// Whether the inverse's diagonal is sure to be numbers, by the bound its
/// docs give: `z = M(L)⁻¹ 1`, `b = max z`, `l = max(1, max |L|)`, held to
/// `k² l b² ≤ 1e300`. Here `M(L)` is the comparison matrix, `|l_jj|` on the
/// diagonal and `−|l_ij|` off it, so `z_i = (1 + Σ_{j<i} |l_ij| z_j) / l_ii`.
fn certified(l: &[[f64; 3]; 3]) -> bool {
    let mut z = [0.0f64; 3];
    let mut top = 1.0f64;
    for i in 0..3 {
        let s: f64 = (0..i).map(|j| l[i][j].abs() * z[j]).sum();
        if l[i][i] <= 0.0 {
            return false;
        }
        z[i] = (1.0 + s) / l[i][i];
        for &v in l[i].iter().take(i + 1) {
            top = top.max(v.abs());
        }
    }
    let b = z.iter().fold(1.0f64, |m, &v| m.max(v));
    9.0 * top * b * b <= 1e300
}

/// The certificate is the bound of its docs, read on both sides of it, with
/// the off-diagonal entries carrying `z` (the first below the diagonal or a
/// later one).
#[test]
fn the_inverses_certificate_is_its_bound() {
    let mut f = SpdFactor::diagonal(&[1.0; 3]).unwrap();
    let mut told = [0, 0];
    for shape in [[1.0, 0.5, 0.25], [0.25, 0.5, 1.0], [0.001, 1.0, 0.001]] {
        for e in 0..1200 {
            let a = 10f64.powf(f64::from(e) / 8.0);
            let l = [
                [1.0, 0.0, 0.0],
                [-a * shape[0], 2.0, 0.0],
                [a * shape[1], -a * shape[2], 0.5],
            ];
            for (i, row) in l.iter().enumerate() {
                for (j, &v) in row.iter().enumerate().take(i + 1) {
                    f.l[(i, j)] = v;
                }
            }
            let want = certified(&l);
            assert_eq!(f.inverse_is_finite(), want, "{shape:?} {a:e}");
            told[usize::from(want)] += 1;
        }
    }
    assert!(told[0] > 100 && told[1] > 100, "{told:?}");
    // At `z = 1e150` exactly the bound is `1e300`, inside.
    let edge = SpdFactor::scaled_identity(1, 1e-300).unwrap();
    assert_eq!(1.0 / edge.l[(0, 0)], 1e150);
    assert!(edge.inverse_is_finite());
}

/// The quadratic form's kept column has the order of the factor it last
/// read, `None` before any.
#[test]
fn a_quadratic_forms_space_has_the_factors_order() {
    let mut w = QuadWork::default();
    assert_eq!(w.order(), None);
    for k in [3, 5] {
        let f = SpdFactor::of(&spd(k, 9), k).unwrap();
        f.quad_form(&vec![1.0; k], &mut w);
        assert_eq!(w.order(), Some(k));
    }
}

/// Fewer than `2 · TILE` right-hand sides are solved in one band, more in
/// bands, and either way the solution is the system's.
#[test]
fn a_narrow_right_hand_side_is_one_band() {
    let n = 6;
    let a = spd(n, 21);
    let f = SpdFactor::of(&a, n).unwrap();
    for (ncols, narrow) in [(1, 1), (2 * TILE - 1, 1), (2 * TILE, 0), (3 * TILE, 0)] {
        let mut x = Mat::from_fn(n, ncols, |i, j| ((i + j) % 7) as f64);
        let before = NARROW_TAKEN.with(|t| t.get());
        solve_in_place(&f.l, x.as_mut());
        assert_eq!(NARROW_TAKEN.with(|t| t.get()) - before, narrow, "{ncols}");
        for j in [0, ncols - 1] {
            for i in 0..n {
                let got: f64 = (0..n).map(|c| a[i * n + c] * x[(c, j)]).sum();
                assert!(
                    (got - ((i + j) % 7) as f64).abs() < 1e-10,
                    "{ncols} {i} {j}"
                );
            }
        }
    }
}

/// The vectors a pass holds fit the unit's registers beside the broadcast
/// and the loads on AVX2 (16 of four lanes), and are enough independent sums
/// for four fused multiply-add units of four cycles each on NEON (two
/// lanes).
#[test]
fn a_pass_holds_as_many_vectors_as_the_unit_takes() {
    assert!(lanes_group(4) + 2 <= 16, "{}", lanes_group(4));
    assert!(lanes_group(4) >= 8 && lanes_group(2) >= 16);
}

/// `clone_from` writes a factor of the same order into the matrix the target
/// holds, and one of another order into a new one; either way the copy is
/// the factor.
#[test]
fn a_factor_copied_into_one_of_its_order_reuses_its_matrix() {
    let (a, b) = (spd(4, 1), spd(4, 2));
    let (fa, fb) = (SpdFactor::of(&a, 4).unwrap(), SpdFactor::of(&b, 4).unwrap());
    let mut kept = fa.clone();
    let at = kept.l.as_ptr();
    kept.clone_from(&fb);
    assert_eq!(kept.l.as_ptr(), at);
    assert_eq!(kept.l, fb.l);
    let other = SpdFactor::of(&spd(3, 3), 3).unwrap();
    kept.clone_from(&other);
    assert_eq!(kept.l, other.l);
}

/// The working column says its order: none before a form is taken, then the
/// factor's, which is what a keeper of several picks one by.
#[test]
fn the_working_column_says_its_order() {
    let mut work = QuadWork::default();
    assert_eq!(work.order(), None);
    for n in [3usize, 5] {
        let f = SpdFactor::of(&spd(n, 7), n).unwrap();
        f.quad_form(&vec![1.0; n], &mut work);
        assert_eq!(work.order(), Some(n));
    }
}

/// A rung adds its share of each entry, and of the mean of the entries it can
/// use where an entry is not one: 0, below 0, infinite or no number. That mean
/// is a double where the entries' sum is past the largest, and 1 where no
/// entry is usable.
#[test]
fn a_rung_raises_an_unusable_entry_by_the_mean_of_the_others() {
    let by = |diag: &[f64], eps: f64| raises(diag.len(), |i| diag[i], eps).collect::<Vec<_>>();
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    // Of 4, 2 and 9 the mean is 5.
    assert_eq!(
        by(&[4.0, 0.0, 2.0, nan, 9.0, -8.0, inf], 0.5),
        [2.0, 2.5, 1.0, 2.5, 4.5, 2.5, 2.5]
    );
    assert_eq!(by(&[3.0, 0.0], 0.5), [1.5, 1.5]);
    assert_eq!(by(&[f64::MAX, 0.0, f64::MAX], 0.25), [f64::MAX / 4.0; 3]);
    assert_eq!(by(&[0.0, nan, -1.0], 0.25), [0.25; 3]);
}
